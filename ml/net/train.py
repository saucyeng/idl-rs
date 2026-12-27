"""Trains the travel network on simulated rides. Run from `ml/`:

    python -m net.train --out runs/net/load.pt                 # travel follows the bike's load, as on a real bike
    python -m net.train --out runs/net/blind.pt --load 0       # travel independent of the frame: pods only

The second is the control: it cannot have learnt "free fall means full
extension", so its airborne travel on a real ride is a fair check, where the
first one's is partly taught.
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from idlml.data.cache import load
from idlml.data.real import STILL, apply_fit, gt_force, load_fit, still_biases

from . import features, rides
from .model import WINDOW, TravelNet, loss_fn

SESSION = "173461a2"
HELD_OUT = (5480.0, 5860.0)  # s of the session never used in training: its last two laps
SEGMENT = 16384  # samples at 400 Hz

_shared = {}


def bike():
    return apply_fit(gt_force(), load_fit()["values"])


def frame_motion(session=SESSION):
    """The recorded frame rate and specific force of a ride, gyro bias removed; and its cache."""
    d = load(session)
    return d["gyr0"] - still_biases(STILL["gt-force"])["frame_bias"].numpy(), d["acc0"], d


def segment_starts(w, held_out=HELD_OUT):
    """Where training segments may start: moving, and clear of the held-out span."""
    s = np.arange(0, len(w) - 2 * SEGMENT, SEGMENT // 8)
    moving = np.array([np.sqrt((w[i:i + SEGMENT:20] ** 2).sum(1).mean()) for i in s]) > 0.2
    t0, t1 = s / rides.RATE, (s + 1.125 * SEGMENT) / rides.RATE
    return s[moving & ((t1 < held_out[0]) | (t0 > held_out[1]))]


def _init(load_share):
    torch.set_num_threads(1)
    b = bike()
    w, f, _ = frame_motion()
    _shared.update(bike=b, geo=features.geometry(b), w=w, f=f, starts=segment_starts(w), load=load_share)


def _make(seed):
    rng = np.random.default_rng(seed)
    s, b = _shared, _shared["bike"]
    i = rng.choice(s["starts"]) + rng.integers(0, SEGMENT // 8)
    w0 = np.asarray(s["w"][i:i + SEGMENT], float) * rng.uniform(0.7, 1.4)
    f0 = np.asarray(s["f"][i:i + SEGMENT], float)
    load_share = 0.0 if rng.random() > s["load"] else rng.uniform(0.3, 1.0)
    q = rides.invent_latents(rng, w0, f0, b.up.numpy(), b.fwd.numpy(), load_share)
    r = rides.simulate(b, w0, f0, q, rng)
    x = features.compute(s["geo"], r["gyro"], r["accel"], r["clipped"])
    y = r["q"][::2, [0, 4]].astype(np.float32)
    return x[100:-92], y[100:-92]  # filter edges


def dataset(n, load_share, workers, first_seed=0):
    with mp.get_context("spawn").Pool(workers, _init, (load_share,)) as pool:
        out = pool.map(_make, range(first_seed, first_seed + n), chunksize=8)
    return torch.tensor(np.stack([o[0] for o in out])).transpose(1, 2), torch.tensor(np.stack([o[1] for o in out])).transpose(1, 2)


def batches(x, y, size, rng):
    seg, at = rng.integers(0, len(x), size), rng.integers(0, x.shape[2] - WINDOW, size)
    cut = lambda v: torch.stack([v[s, :, a:a + WINDOW] for s, a in zip(seg, at)])
    return cut(x), cut(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--load", type=float, default=0.7, help="share of rides whose travel follows the bike's load")
    ap.add_argument("--segments", type=int, default=1600, help="41 s each")
    ap.add_argument("--minutes", type=float, default=30, help="training time")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    frame_motion()  # builds the cache once, before the workers all try to
    x, y = dataset(a.segments, a.load, a.workers)
    vx, vy = dataset(48, a.load, a.workers, first_seed=10_000_000)
    print(f"{len(x) * SEGMENT / rides.RATE / 3600:.1f} h of simulated riding in {time.time() - t0:.0f} s", flush=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = TravelNet()
    net.fit_normaliser(x[:200])
    print(f"{sum(p.numel() for p in net.parameters()) / 1e3:.0f} k parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    t0, step, mean = time.time(), 0, 0.0
    report = 60.0
    while (done := (time.time() - t0) / (60 * a.minutes)) < 1:
        for g in opt.param_groups:  # warm up, then a cosine to zero over the time allowed
            g["lr"] = a.lr * min(1.0, step / 200) * (0.5 + 0.5 * np.cos(np.pi * done))
        loss = loss_fn(net((b := batches(x, y, a.batch, rng))[0]), b[1], features.NET_RATE)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        mean += (float(loss) - mean) / min(step, 200)
        if time.time() - t0 > report:
            report += 120
            net.eval()
            with torch.no_grad():
                out = torch.cat([net(vx[i:i + 8, :, 3000:3000 + WINDOW]) for i in range(0, len(vx), 8)])
            e = (out[:, :2] - vy[:, :, 3000:3000 + WINDOW])[..., 512:-512]
            net.train()
            print(f"{(time.time() - t0) / 60:5.1f} min  step {step}  loss {mean:.3f}  unseen rides rms front {1e3 * e[:, 0].pow(2).mean().sqrt():.1f}"
                  f" rear {1e3 * e[:, 1].pow(2).mean().sqrt():.1f} mm", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"state": net.state_dict(), "args": vars(a), "steps": step}, a.out)
    print(a.out)


if __name__ == "__main__":
    main()
