"""The travel network: a small 1-D convolutional U-Net.

One window of features in, front and rear travel with an uncertainty for each
out. Only convolution, ReLU, average pooling, nearest upsampling, clamp and
concatenation, at a fixed window length, because those are what phone and
laptop NPUs run natively.

Slow travel hides in the pods' acceleration at a hundredth of the size of the
vibration on top of it (20 mm at 0.3 Hz is 0.07 m/s^2). So the features are
also averaged down to every level's rate, normalised there on their own scale,
and fed in again: the coarse levels see slow signals at full size instead of
having to dig them out through the fine ones.
"""
import torch
from torch import nn

from .features import FORK_FAST, N_FEATURES

WINDOW = 2048  # samples at NET_RATE: 10.24 s
WIDTHS = (32, 48, 64, 96, 128, 128, 128)  # 200, 100, 50, 25, 12.5, 6.25, 3.1 Hz
TRAVEL_SCALE = 0.05  # m
LIMIT = 12.0  # standard deviations a normalised feature may reach


def _block(i, o, k=5):
    return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU(),
                         nn.Conv1d(o, o, k, padding=k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU())


class TravelNet(nn.Module):
    def __init__(self, widths=WIDTHS, features=N_FEATURES):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(widths), features, 1))
        self.register_buffer("std", torch.ones(len(widths), features, 1))
        self.down = nn.ModuleList(_block(features + (widths[i - 1] if i else 0), w) for i, w in enumerate(widths))
        self.up = nn.ModuleList(_block(widths[i] + widths[i + 1], widths[i]) for i in range(len(widths) - 1))
        self.head = nn.Conv1d(widths[0], 4, 1)
        self.pool = nn.AvgPool1d(2)

    @torch.no_grad()
    def fit_normaliser(self, x):
        """Per-level feature mean and spread from a sample of windows [B, F, N]."""
        for i in range(len(self.mean)):
            self.mean[i] = x.mean((0, 2))[:, None]
            self.std[i] = x.std((0, 2))[:, None].clamp(min=1e-6)
            x = self.pool(x)

    def forward(self, x):
        """[B, F, N] -> [B, 4, N]: front, rear travel (m), then log of their 1-sigma (m)."""
        fast = x[:, FORK_FAST:FORK_FAST + 2]
        skips, h = [], None
        for i, block in enumerate(self.down):
            f = ((x - self.mean[i]) / self.std[i]).clamp(-LIMIT, LIMIT)
            h = block(f if h is None else torch.cat([f, self.pool(h)], 1))
            skips.append(h)
            x = self.pool(x)
        for i in range(len(self.up) - 1, -1, -1):
            h = self.up[i](torch.cat([skips[i], nn.functional.interpolate(h, scale_factor=2.0, mode="nearest")], 1))
        y = self.head(h)
        # the integral already holds most of the fast part; the network corrects it and supplies the rest
        travel = fast.clamp(-0.2, 0.2) + TRAVEL_SCALE * (y[:, :2] + 1.0)
        return torch.cat([travel, y[:, 2:].clamp(-4.0, 3.0) + LOG_SCALE], 1)


LOG_SCALE = float(torch.log(torch.tensor(0.01)))  # the network's log-sigma is relative to 10 mm


def loss_fn(out, truth, rate):
    """Gaussian negative log-likelihood of travel, plus wheel speed so damping
    speeds are learnt and not just position. truth [B, 2, N], m."""
    err, log_s = out[:, :2] - truth, out[:, 2:]
    nll = (0.5 * (err / log_s.exp()) ** 2 + log_s - LOG_SCALE).mean()
    slope = (err[..., 1:] - err[..., :-1]) * rate
    return nll + 2.0 * slope.abs().mean() + 40.0 * err.abs().mean()


def run(net, features, batch=16):
    """A whole recording [T, F] through overlapping windows; the middle half of
    each window is kept. Returns travel [T, 2] and 1-sigma [T, 2], m."""
    x = torch.as_tensor(features).T
    n, hop = x.shape[1], WINDOW // 2
    pad = hop // 2
    right = (-n) % hop + pad
    x = torch.cat([x[:, :1].expand(-1, pad), x, x[:, -1:].expand(-1, right)], 1)
    w = x.unfold(1, WINDOW, hop).permute(1, 0, 2)
    with torch.no_grad():
        y = torch.cat([net(w[i:i + batch]) for i in range(0, len(w), batch)])
    y = y[:, :, pad:pad + hop].permute(1, 0, 2).reshape(4, -1)[:, :n]
    return y[:2].T.numpy(), y[2:].exp().T.numpy()
