"""Training rides with known travel.

A ride here is a real frame motion (one recorded ride) with invented suspension
motion, pushed through the estimator's forward model (`idlml.bike`) to get what
the fork and rear pods would have read, then through a sensor model that makes
the mistakes real pods make. Training on the physics solver's output for real
rides would copy its errors; here the travel is known because we chose it.

`idlml.sim.synth` stays untouched and unused in training, so it can serve as a
test the network has never seen. The differences that matter here: every
segment draws its own suspension habits, bike geometry error and sensor error,
and the wheels shake as hard as the real pods show (see WHEEL_SHAKE).
"""
import copy
from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import butter, sosfilt, sosfiltfilt

from idlml.bike.model import B_FA, B_LAT, D, FRAME_ROT, FRAME_TRANS, NL, PSI, R_ROLL, R_YAW, S, pod_readings
from idlml.geometry import so3
from idlml.sensors.imu import G
from idlml.traj.spline import evaluate

RATE = 400.0
TRAVEL_MAX = (0.170, 0.160)  # m, GT Force
CLIP = 0.98 * 16 * G
KNOTS = {D: 2, S: 2, PSI: 4, B_FA: 1, B_LAT: 1, R_ROLL: 1, R_YAW: 1, **{i: 2 for i in FRAME_ROT + FRAME_TRANS}}
# unsprung over sprung acceleration by band (Hz), from the pods' spectra on a rough descent, less the frame's share
WHEEL_SHAKE = ((3, 8, 1.3), (8, 20, 1.8), (20, 50, 1.9), (50, 90, 1.4))


@dataclass
class Errors:
    """1-sigma sizes of what the network is not told. Zeroed for ideal rides."""
    accel_scale: float = 0.012
    accel_misalign: float = 0.004  # rad
    mount: float = 0.012  # rad per axis: two calibrations of the real pods disagree by 1.2-1.5 deg
    accel_bias: float = 0.15  # m/s^2
    gyro_bias: float = 0.002  # rad/s, left after the still recording
    clock: float = 0.0003  # s
    accel_noise: tuple = (0.1, 0.6)  # m/s^2 rms, range drawn from
    gyro_noise: tuple = (0.005, 0.03)
    vibration: float = 1.0  # 60-190 Hz content no model explains
    lever: float = 0.004  # m per axis
    steer_point: float = 0.010
    bend_len: float = 0.05
    link_scale: float = 0.03


IDEAL = Errors(0, 0, 0, 0, 0, 0, (0.3, 0.3), (0.01, 0.01), 0, 0, 0, 0, 0)


def _band(x, lo, hi):
    if lo is None:
        sos = butter(2, hi, fs=RATE, output="sos")
    else:
        sos = butter(2, [lo, hi], btype="band", fs=RATE, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def _noise(rng, n, lo, hi):
    x = _band(rng.standard_normal(n), lo, hi)
    return x / x.std()


def _hits(rng, n, per_s):
    """Impacts: a fast compression and a slower, damped return, peak 1."""
    x = np.zeros(n)
    for i in np.flatnonzero(rng.random(n) < per_s / RATE):
        rise, fall = rng.uniform(0.02, 0.07) * RATE, rng.uniform(0.08, 0.35) * RATE
        t = np.arange(min(n - i, int(rise + 5 * fall)))
        pulse = np.where(t < rise, 0.5 - 0.5 * np.cos(np.pi * t / rise), np.exp(-((np.maximum(t - rise, 0) / fall) ** 1.5)))
        x[i:i + len(t)] += pulse * rng.uniform(0.2, 1.0)
    return x


def _softclip(x, lo, hi, k=0.004):
    wall = lambda v: k * np.logaddexp(0, v / k)
    return lo + wall(x - lo) - wall(x - hi)


def invent_travel(rng, w0, f0, up, fwd, load):
    """Front and rear travel, m, [T] each. `load` 0..1 is how far travel follows
    the load the frame felt (a spring's law) and so empties in the air; at 0 it
    is independent of the frame's motion and only the pods can reveal it."""
    n = len(f0)
    fz, fx = f0 @ up, f0 @ fwd
    shake = {b: np.sqrt(np.maximum(_band((_band(f0, b[0], b[1]) ** 2).sum(1), None, 1.0), 0)) for b in WHEEL_SHAKE}
    rough = np.clip(shake[WHEEL_SHAKE[1]] / 8.0, 0.05, 2.0)  # 1 on a rough descent
    sos = butter(2, rng.uniform(1.2, 3.5), fs=RATE, output="sos")  # above this the damper carries the load, not the spring
    common = {"slow": _noise(rng, n, 0.05, 0.5), "mid": _noise(rng, n, 0.5, 5.0), "hits": _hits(rng, n, rng.uniform(0.2, 2.0))}
    lag = int(rng.uniform(0.08, 0.4) * RATE)  # wheelbase over speed
    pitch, share = rng.uniform(0, 0.8), rng.uniform(0, 0.9)
    out = []
    for k, top in enumerate(TRAVEL_MAX):
        own = {"slow": _noise(rng, n, 0.05, 0.5), "mid": _noise(rng, n, 0.5, 5.0), "hits": _hits(rng, n, rng.uniform(0.1, 1.0))}
        mix = {c: share * (np.roll(common[c], lag) if k else common[c]) + (1 - share) * own[c] for c in own}
        sag = rng.uniform(0.01, 0.075)
        felt = sosfilt(sos, fz + (pitch if k else -pitch) * fx)
        spring = sag * np.clip(felt / G, 0, 8) ** rng.uniform(0.5, 1.0)
        base = (1 - load) * sag + load * spring
        x = base + rng.uniform(0, 0.015) * mix["slow"] + (0.004 + rng.uniform(0, 0.02) * np.sqrt(rough)) * mix["mid"] \
            + rng.uniform(0.02, 0.13) * np.sqrt(rough) * mix["hits"]
        if load > 0:  # nothing holds the wheel up in free fall, so everything but the spring's own law fades too
            off = _band((_band(np.linalg.norm(f0, axis=1), None, 8.0) < 0.45 * G).astype(float), None, 8.0).clip(0, 1)
            x = x * (1 - load * off)
        level = rng.uniform(0.3, 1.3)
        for b in WHEEL_SHAKE:
            lo, hi, ratio = b
            # part of the wheels' shake is the frame's own, through the damper
            own = rng.uniform(-0.6, 0.6)
            a = level * ratio * (shake[b] * _noise(rng, n, lo, hi) * np.sqrt(1 - own**2) + own * _band(fz, lo, hi))
            x = x - _double(a, lo)
        out.append(_softclip(x, 0.0005, top - 0.0005))
    return out


def _double(a, lo):
    """Double integral of band-limited acceleration (content only above `lo` Hz)."""
    f = np.fft.rfftfreq(len(a), 1 / RATE)
    g = np.where(f > 0.5 * lo, 1 / (2 * np.pi * np.maximum(f, 1e-3)) ** 2, 0)
    return np.fft.irfft(np.fft.rfft(a) * g, len(a))


def _springy(a, hz, damping):
    """How far a mass on a spring of natural frequency `hz` lags behind when its
    base accelerates at `a` [T] (m/s^2 -> m, or rad/s^2 -> rad)."""
    n = 2 * len(a)
    f = np.fft.rfftfreq(n, 1 / RATE)
    h = -1.0 / ((2 * np.pi) ** 2 * (hz**2 - f**2 + 2j * damping * hz * f))
    h[0] = 0.0  # the still pose is part of the calibration
    return np.fft.irfft(np.fft.rfft(a, n) * h, n)[: len(a)]


def invent_latents(rng, w0, f0, bike, load):
    """[T, NL] latents in idlml's order. Bending and flex mostly follow the load,
    because they are springs: that matters, since a part that yields in step with
    the frame's motion looks to the pods like extra travel."""
    n = len(w0)
    num = lambda v: v.detach().numpy().astype(float)
    up, fwd, axis = num(bike.up), num(bike.fwd), num(bike.steer_axis)
    q = np.zeros((n, NL))
    q[:, D], q[:, S] = invent_travel(rng, w0, f0, up, fwd, load)
    q[:, PSI] = np.radians(rng.uniform(1, 9)) * _noise(rng, n, 0.05, 2.0) + np.radians(rng.uniform(0, 1.5)) * _noise(rng, n, 2.0, 10.0)
    rough = np.sqrt(np.maximum(_band((_band(f0, 8, 45) ** 2).sum(1), None, 1.0), 0)) / 15.0
    vib = lambda lo, hi, amp: rng.uniform(0.2, 1.0) * amp * rough * _noise(rng, n, lo, hi)
    alpha = _band(np.gradient(w0, 1 / RATE, axis=0), None, 60.0)
    at = lambda r: f0 + np.cross(alpha, r) + np.cross(w0, np.cross(w0, r))
    fore = fwd - axis * (axis @ fwd)
    fore /= np.linalg.norm(fore)
    lat = np.cross(axis, fore)
    # each part's share of what a free mass on its spring would do, its natural frequency and damping
    spring = lambda a, lo, hi: rng.uniform(0.2, 1.1) * _springy(a, rng.uniform(lo, hi), rng.uniform(0.1, 0.35))
    axle, arm = at(num(bike.fork_lever)), float(bike.bend_k * bike.bend_len)
    q[:, B_FA] = -spring(axle @ fore, 17, 32) / arm + vib(12, 40, 0.0008)
    q[:, B_LAT] = spring(axle @ lat, 24, 45) / arm + vib(12, 45, 0.0006)
    rear = at(num(bike.rear_lever))
    left = np.cross(up, fwd)
    q[:, R_ROLL], q[:, R_YAW] = (rng.choice([-1, 1]) * spring(rear @ left, 25, 45) / 0.4 + vib(10, 45, 0.0008) for _ in range(2))
    for k, i in enumerate(FRAME_ROT):
        q[:, i] = spring(alpha[:, k], 28, 60) + vib(8, 40, 0.0003)
    for k, i in enumerate(FRAME_TRANS):
        q[:, i] = spring(f0[:, k], 28, 60) + vib(8, 40, 0.0001)
    return q


def spline(values, m):
    """The cubic B-spline with coefficients `values[::m]`: (q, q', q''), so derivatives are exact."""
    n = len(values)
    c = torch.tensor(values[::m].copy(), dtype=torch.float32)
    k = int(np.ceil(n / m)) + 3
    c = torch.cat([c[:1], c, c[-1:].expand(k - 1 - len(c))])[None]
    return [x[:, 0] for x in evaluate(c, m, n, 1 / RATE)]


def _perturbed(bike, rng, e):
    b = copy.deepcopy(bike)
    with torch.no_grad():
        for p, sig in ((b.fork_lever, e.lever), (b.rear_lever, e.lever), (b.steer_point, e.steer_point), (b.bend_len, e.bend_len),
                       (b.link_scale, e.link_scale)):
            p.add_(torch.tensor(rng.normal(0, 1, tuple(p.shape)) * sig, dtype=torch.float32))
    return b


def _record(rng, g, a, e, pod, rough):
    """What a sensor writes down for true readings g, a [T,3]. Returns gyro, accel, clipped."""
    n = len(g)
    mis = np.eye(3) + np.diag(rng.normal(0, e.accel_scale, 3)) + so3.skew(torch.tensor(rng.normal(0, 1, 3) * e.accel_misalign)).numpy()
    if pod:
        turn = so3.exp(torch.tensor(rng.normal(0, 1, 3) * e.mount)).numpy()
        g, a = g @ turn.T, a @ turn.T
    a = a @ mis.T + rng.normal(0, e.accel_bias, 3) * (1.0 if pod else 0.3)
    g = g + rng.normal(0, e.gyro_bias, 3)
    if pod and e.clock:
        dt = rng.normal(0, e.clock) * RATE
        t = np.arange(n)
        g, a = (np.stack([np.interp(t - dt, t, x[:, i]) for i in range(3)], 1) for x in (g, a))
    if pod and e.vibration:
        v = _band(rng.standard_normal((n, 6)), 60, 190)
        v *= (e.vibration * rng.uniform(0.2, 1.5) * rough / v.std())[:, None]
        a, g = a + 2.0 * v[:, :3], g + 0.06 * v[:, 3:]
    a = a + rng.normal(0, rng.uniform(*e.accel_noise), (n, 3))
    g = g + rng.normal(0, rng.uniform(*e.gyro_noise), (n, 3))
    if not pod:
        return g, a, np.zeros(n, bool)
    hit = (np.abs(a) > CLIP).any(1)
    near = np.convolve(hit, np.ones(9), mode="same") > 0  # +-10 ms, as the cache does
    return g, a.clip(-CLIP, CLIP), near


def simulate(bike, w0, f0, q, rng, errors=Errors()):
    """Sensor recordings of the motion (w0, f0, q). w0, f0 [T,3]: frame rate and
    specific force, taken as true. q [T,NL]: latent values, one per sample.
    Returns dict(gyro, accel, clipped, q) with q the exact latents."""
    b = _perturbed(bike, rng, errors)
    parts = [spline(q[:, i], KNOTS[i]) for i in range(NL)]
    q, qd, qdd = (torch.stack([p[j] for p in parts], 1) for j in range(3))
    rate = [spline(w0[:, i], 1) for i in range(3)]
    w, alpha = (torch.stack([p[j] for p in rate], 1) for j in range(2))
    with torch.no_grad():
        true = pod_readings(b, q, qd, qdd, w, alpha, torch.tensor(f0, dtype=torch.float32))
    rough = np.sqrt(np.maximum(_band((_band(f0, 8, 45) ** 2).sum(1), None, 1.0), 0)) / 15.0
    rec = [_record(rng, true["frame"][0].numpy(), f0, errors, False, rough)]
    rec += [_record(rng, true[p][0].numpy(), true[p][1].numpy(), errors, True, rough) for p in ("fork", "rear")]
    return {"gyro": [r[0] for r in rec], "accel": [r[1] for r in rec], "clipped": [rec[1][2], rec[2][2]], "q": q.numpy()}
