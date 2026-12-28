"""What the travel network sees: the three IMUs with the mechanics already done.

The estimator's insight is that travel shows up in a pod's reading as a position:
the frame's rotation accelerates a point further out more. So the reading is
taken apart here with the bike's geometry, and the network is left with fusing
the clues, not with learning rigid-body mechanics:

1. Each pod turns against the frame about one known axis (the fork steers, the
   seatstay tilts). That angle comes from the gyros, their drift from
   the specific force both pods feel, and is taken out.
2. What a pod rigidly fixed to the frame there would read is subtracted.
3. The rest is the suspension: `travel'' + travel * lever`, where `lever` is the
   frame rotation's acceleration per metre. Its double integral gives fast
   travel; dividing it by `lever`, across the travel axis where `travel''` does
   not reach, gives slow travel ("evidence").

The bike's mounts and lever arms enter here and not in the network's weights.
Computed at the 400 Hz grid of the estimator's cache, handed over at NET_RATE,
in SI units.
"""
from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import butter, fftconvolve, sosfiltfilt

from idlml.bike.model import NL, S

NET_RATE = 200.0  # Hz; travel above ~60 Hz is under 0.2 mm
SLOW_HZ, FAST_HZ = 0.3, 1.5  # Hz, below which the two double-integral channels fade out: the first reaches
# slower travel, the second is hardly touched by calibration error
ANGLE_S = 8.0
EVIDENCE_BANDS = ((1.5, 4.0), (4.0, 8.0), (8.0, 14.0))  # Hz. Anything springy that follows load reads as extra travel,
# growing with frequency squared; travel itself reads the same in every band, so the bands tell them apart
EVIDENCE_S = (0.3, 1.0)  # s, how long the evidence is averaged: short and long

_XYZ, _FORK, _REAR = "xyz", ("axis", "fore", "lat"), ("path", "normal", "lat")
NAMES = ([f"frame_gyro_{a}" for a in _XYZ] + [f"frame_accel_{a}" for a in _XYZ]
         + [f"fork_gyro_{a}" for a in _FORK] + [f"fork_accel_{a}" for a in _FORK] + [f"fork_lever_{a}" for a in _FORK] + ["fork_angle"]
         + [f"rear_gyro_{a}" for a in _REAR] + [f"rear_accel_{a}" for a in _REAR] + [f"rear_lever_{a}" for a in _REAR] + ["rear_angle"]
         + [f"{p}_{k}_{b}_{h}" for p in ("fork", "rear") for b in ("low", "mid", "high") for h in ("short", "long") for k in ("evidence", "weight")]
         + ["fork_slow", "rear_slow", "fork_fast", "rear_fast", "fork_clipped", "rear_clipped"])
N_FEATURES = len(NAMES)
FORK_FAST = NAMES.index("fork_fast")  # and rear_fast after it


@dataclass
class Joint:
    """One pod's place on the bike, in the frame pod's axes, at travel 0."""
    mount: np.ndarray  # [3,3] pod -> frame
    lever: np.ndarray  # m
    axes: np.ndarray  # [3,3] rows: the way travel moves it, then two directions across that
    hinge: np.ndarray  # unit axis it turns about against the frame
    hinge_point: np.ndarray  # m, a point on that axis; None if the turning is part of travel
    bend_arm: float = 0.0  # m the pod moves sideways per radian it bends, at 50 mm of travel


@dataclass
class Geometry:
    body: np.ndarray  # [3,3] rows: forward, left, up
    fork: Joint
    rear: Joint


def geometry(bike):
    """Geometry from an `idlml` Bike; the rear pod's path is taken at 50 mm."""
    unit = lambda v: v / np.linalg.norm(v)
    num = lambda v: v.detach().numpy().astype(float)
    with torch.no_grad():
        up, fwd, axis = num(bike.up), num(bike.fwd), unit(num(bike.steer_axis))
        q = torch.zeros(3, NL)
        q[1:, S] = torch.tensor([0.049, 0.051])
        r, p = bike.rear_pose(q)
        rf, pf = bike.front_pose(torch.zeros(1, NL))
        steer_point = num(bike.steer_point)
    left = unit(np.cross(up, fwd))
    up = np.cross(fwd, left)
    path = unit(num(p[2] - p[1]))
    fore = unit(fwd - axis * (axis @ fwd))
    return Geometry(np.stack([fwd, left, up]),
                    Joint(num(rf[0]), num(pf[0]), np.stack([axis, fore, np.cross(axis, fore)]), axis, steer_point,
                          float(bike.bend_k * (bike.bend_len - 0.05))),
                    Joint(num(r[0]), num(p[0]), np.stack([path, np.cross(left, path), left]), left, None))


def _spectrum(x, rate, gain):
    """`x` [T] through a zero-phase filter with response `gain(f)`; zero at 0 Hz."""
    n = 2 * len(x)
    f = np.fft.rfftfreq(n, 1 / rate)
    f[0] = 1.0
    g = gain(f).astype(complex)
    g[0] = 0.0
    return np.fft.irfft(np.fft.rfft(np.concatenate([x, x[::-1]])) * g, n)[: len(x)]


def double_integral(a, rate, fc):
    """Displacement from acceleration `a`, without anything slower than `fc` Hz: that is what keeps it stable."""
    return _spectrum(a, rate, lambda f: -1.0 / (2 * np.pi * f) ** 2 / (1 + (fc / f) ** 4) ** 2)


def _average(x, seconds, rate, weight):
    """Weighted running average of `x` [T, ...]: a Gaussian of 1-sigma `seconds`,
    correct up to the ends of the recording."""
    t = np.arange(-int(3 * seconds * rate), int(3 * seconds * rate) + 1) / (seconds * rate)
    kernel = np.exp(-0.5 * t**2) / np.exp(-0.5 * t**2).sum()
    # the kernel can be longer than the recording, so cut the middle out by hand
    blur = lambda v: fftconvolve(v, kernel.reshape(-1, *[1] * (v.ndim - 1)), axes=0)[len(t) // 2:][: len(v)]
    return blur((weight * x.T).T) / np.maximum(blur(weight), 1e-9).reshape(-1, *[1] * (x.ndim - 1))


def _turn(v, axis, angle):
    """`v` [T,3] turned by `angle` [T] about a unit axis."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return v * c + np.cross(axis, v) * s + axis * (v @ axis)[:, None] * (1 - c)


def _pod(j, w, alpha, f0, gyro, accel, good, rate):
    """One pod's readings taken apart: turning rate left over [T,3], acceleration
    left over [T,3], lever term per metre of travel [T,3] (all in the joint's
    axes) and the joint's angle [T]. good [T]: 0 where the pod clipped."""
    w_pod, f_pod = gyro @ j.mount.T, accel @ j.mount.T
    carried = lambda p: np.cross(alpha, p) + np.cross(w, np.cross(w, p))
    # the joint's angle: turning about its own axis does not change the rate along it
    angle = np.cumsum((w_pod - w) @ j.hinge) / rate
    calm = sosfiltfilt(butter(2, 3.0, fs=rate, output="sos"), np.concatenate([_turn(f_pod, j.hinge, angle), f0 + carried(np.broadcast_to(j.lever, w.shape))], 1), axis=0)
    a, b = (v - np.outer(v @ j.hinge, j.hinge) for v in (calm[:, :3], calm[:, 3:]))
    # a level, steady bike says most: there the frame's rotation and the travel hardly touch the comparison
    shaken = np.linalg.norm(carried(np.broadcast_to(j.lever, w.shape)), axis=1)
    steady = good / (1 + _average(shaken**2 + (np.linalg.norm(f0, axis=1) - 9.81) ** 2, 0.2, rate, good) / 4.0) ** 2
    drift = _average(np.stack([np.cross(a, b) @ j.hinge, (a * b).sum(1)], 1), ANGLE_S, rate, steady)
    angle = angle + np.arctan2(drift[:, 0], np.maximum(drift[:, 1], 1.0))
    w_pod, f_pod = _turn(w_pod, j.hinge, angle), _turn(f_pod, j.hinge, angle)
    if j.hinge_point is None:
        p, moving = np.broadcast_to(j.lever, w.shape), 0.0
    else:  # the pod swings round the hinge
        p = j.hinge_point + _turn(np.broadcast_to(j.lever - j.hinge_point, w.shape), j.hinge, angle)
        v = np.gradient(p, 1 / rate, axis=0)
        moving = np.gradient(v, 1 / rate, axis=0) + 2 * np.cross(w, v)
    lever = carried(np.broadcast_to(j.axes[0], w.shape))
    left = f_pod - f0 - carried(p) - moving
    turn, left = (w_pod - w) @ j.axes.T, left @ j.axes.T
    # a bending fork turns the pod as it moves it, so the gyro gives the bending's share away
    bending = np.gradient(turn, 1 / rate, axis=0) * j.bend_arm
    left[:, 1] += bending[:, 2]
    left[:, 2] -= bending[:, 1]
    return turn, left, lever @ j.axes.T, angle


def _evidence(left, lever, w, axes, fast, good, rate):
    """Slow travel read off the lever term across the travel axis, m, and how
    strongly the frame's motion lit it up (log of the lever term's mean square),
    for each band and averaging time."""
    speed = np.gradient(fast, 1 / rate)[:, None]
    rest = left - fast[:, None] * lever - (2 * np.cross(w, axes[0]) * speed) @ axes.T
    out = []
    for lo, hi in EVIDENCE_BANDS:
        sos = butter(2, [lo, hi], btype="band", fs=rate, output="sos")
        r, g = sosfiltfilt(sos, rest[:, 1:], axis=0), sosfiltfilt(sos, lever[:, 1:], axis=0)
        for seconds in EVIDENCE_S:
            num, den = _average(np.stack([(r * g).sum(1), (g * g).sum(1)], 1), seconds, rate, good).T
            out += [(num / (den + 1.0)).clip(-0.3, 0.3), np.log(den + 1.0)]
    return out


def compute(geo, gyro, accel, clipped, rate=400.0):
    """gyro, accel: [frame, fork, rear], each [T,3] in its own sensor's axes
    (rad/s, m/s^2), gyro biases removed. clipped: [fork, rear] bool [T].
    Returns [T * NET_RATE / rate, N_FEATURES] float32."""
    step = int(round(rate / NET_RATE))
    w, f0 = gyro[0], accel[0]
    alpha = np.gradient(w, 1 / rate, axis=0)
    cols, evidence, integrals = [w @ geo.body.T, f0 @ geo.body.T], [], []
    for k, j in ((1, geo.fork), (2, geo.rear)):
        good = 1.0 - np.asarray(clipped[k - 1], float)
        turn, left, lever, angle = _pod(j, w, alpha, f0, gyro[k], accel[k], good, rate)
        slow, fast = (double_integral(left[:, 0], rate, fc) for fc in (SLOW_HZ, FAST_HZ))
        cols += [turn, left, lever, angle[:, None]]
        evidence += _evidence(left, lever, w, j.axes, fast, good, rate)
        integrals.append((slow, fast))
    cols += [np.stack(evidence + [integrals[0][0], integrals[1][0], integrals[0][1], integrals[1][1]], 1)]
    x = sosfiltfilt(butter(4, 0.4 * NET_RATE, fs=rate, output="sos"), np.concatenate(cols, 1), axis=0)[::step]
    n = len(x)
    flag = lambda c: np.pad(c, (0, n * step - len(c))).reshape(n, step).any(1)[:, None]
    return np.concatenate([x, flag(clipped[0]), flag(clipped[1])], 1).astype(np.float32)
