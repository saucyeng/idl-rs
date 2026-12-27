"""The network against the physics solver, on rides neither has seen.

    python -m net.evaluate solve                       # the solver on every test ride (slow, kept in runs/net/)
    python -m net.evaluate score runs/net/load.pt ...  # networks and the plain integral against it

Test rides, all on the two laps held out of training:
  ideal    training's kind of ride, sensors and geometry exact (only noise and bias)
  errors   the same with calibration, geometry and clock errors neither method is told about
  synth    `idlml.sim.synth`: another generator, never used in training
  replay   what the solver found on the real ride, played back through the
           forward model, so the truth is known and shaped like real riding
           (less the fast motion it made up while a pod was clipped)
  replay+  replay with the unknown errors of `errors`
  air      the real ride in free fall, where travel should be near 0. No truth
           beyond that, and a network taught rides that follow load has been told it.
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from idlml.data.cache import load
from idlml.data.real import STILL, still_biases, window_objective, airborne
from idlml.factors.objective import LatentSpec, Objective, Weights
from idlml.sensors.imu import PodSensor
from idlml.sim.synth import synth
from idlml.solve.batch import INIT, LEVELS, SCALE
from idlml.solve.gn import gauss_newton

from . import features, model, rides
from .train import HELD_OUT, SESSION, bike, frame_motion

OUT = os.path.join("runs", "net")
SEGMENT = 16384  # samples at 400 Hz: 41 s, what a network is shown
SOLVED = slice(4192, 12192)  # the middle 20 s of it, what the solver is given (the engine solves 12 s at a time)
SCORED = slice(4592, 11792)  # the middle 18 s, what counts
KINDS = ("ideal", "errors", "synth", "replay", "replay+")
EXACT = Weights()  # what the simulator's noise is
REAL = Weights(gyro_sigma=0.05, accel_sigma=1.0, frame_accel_sigma=1.0)  # what ride_fit.py uses on real rides


def test_rides(kind, count, zero=()):
    """`count` recordings of SEGMENT samples with known latents. zero: latents
    of a replay to hold at 0."""
    b = bike()
    w, f, d = frame_motion()
    n = SEGMENT
    replay = np.load(os.path.join("runs", "real", "ride_fit_v2_air.npz"), allow_pickle=True)
    low = sosfiltfilt(butter(2, 10.0, fs=400, output="sos"), replay["q"], axis=0)
    seen = gaussian_filter1d((replay["mask_fork"] & replay["mask_rear"]).astype(float), 8)[:, None]
    replayed = low + (replay["q"] - low) * seen**2
    busy = [i for i in range(int(HELD_OUT[0] * 400), int(HELD_OUT[1] * 400) - n, n // 2) if np.sqrt((w[i:i + n] ** 2).sum(1).mean()) > 0.4]
    out = []
    for k in range(count):
        rng = np.random.default_rng([20_000_000, KINDS.index(kind), k])
        if kind.startswith("replay"):
            at = (len(replayed) - n) * k // max(count - 1, 1)
            i, q = int(round(replay["t"][at] * 400)), np.array(replayed[at:at + n], float)
            q[:, list(zero)] = 0.0
        else:
            i = busy[(k * 7) % len(busy)]
        w0, f0 = np.asarray(w[i:i + n], float), np.asarray(f[i:i + n], float)
        if kind == "synth":
            s = synth(b, w0, f0, 400.0, seed=100 + k)
            pods = [s["pods"][p] for p in ("fork", "rear")]
            out.append({"gyro": [s["frame"]["gyro"].numpy()] + [p["gyro"].numpy() for p in pods],
                        "accel": [s["frame"]["accel"].numpy()] + [p["accel"].numpy() for p in pods],
                        "clipped": [~p["mask"].numpy() for p in pods], "q": s["q"].numpy()})
            continue
        if not kind.startswith("replay"):
            q = rides.invent_latents(rng, w0, f0, b, [0.0, 0.8][k % 2])
        errors = rides.Errors() if kind in ("errors", "replay+") else rides.IDEAL
        out.append(rides.simulate(b, w0, f0, q, rng, errors))
    return out


def solve(r, b, weights, part=SOLVED):
    """The physics solver's travel over `part` of a recording [T, 2], m, and its seconds."""
    r = {"q": r["q"][part], **{k: [v[part] for v in r[k]] for k in ("gyro", "accel", "clipped")}}
    t = lambda x: torch.tensor(x, dtype=torch.float32)
    n = len(r["q"])
    pods = {p: {"gyro": t(r["gyro"][k]), "accel": t(r["accel"][k]), "mask": torch.tensor(~r["clipped"][k - 1])} for k, p in ((1, "fork"), (2, "rear"))}
    sensors = {p: PodSensor() for p in pods}
    for s in sensors.values():
        s.clock.requires_grad_(False)
    obj = Objective(b, sensors, {"gyro": t(r["gyro"][0]), "accel": t(r["accel"][0])}, pods, 400.0,
                    LatentSpec(n, 1 / 400.0, LEVELS, INIT, SCALE), weights)
    v, info = gauss_newton(obj, verbose=False)
    with torch.no_grad():
        return obj.latents(v)[0].numpy()[:, [0, 4]], info["seconds"]


def solve_all(count, kinds):
    os.makedirs(OUT, exist_ok=True)
    for kind in kinds:
        path, b = os.path.join(OUT, f"solver_{kind}.npz"), bike()
        if os.path.exists(path):
            continue
        for p in b.parameters():
            p.requires_grad_(False)
        res = [solve(r, b, EXACT if kind in ("ideal", "synth", "replay") else REAL) for r in test_rides(kind, count)]
        np.savez(path, travel=np.stack([x[0] for x in res]), seconds=[x[1] for x in res])
        print(f"{kind}: {np.mean([x[1] for x in res]):.0f} s per 20 s of ride", flush=True)


def air_events(d):
    """[(first, last)] samples of every free-fall stretch in the ride that may be scored."""
    n, step, pad = len(d["t"]), 60 * 400, 2 * 400
    out = []
    for i in range(0, n, step):
        s = slice(max(0, i - pad), min(n, i + step + pad))
        m, ev = airborne(d, s)
        for a, z in ev:
            idx = np.flatnonzero(m[a:z]) + a + s.start
            if i <= a + s.start < i + step and len(idx):
                out.append((int(idx[0]), int(idx[-1]) + 1))
    return out


def solve_air():
    """The solver on the real ride round each free fall, without its airtime anchor."""
    path = os.path.join(OUT, "solver_air.npz")
    if os.path.exists(path):
        return
    b, d, half = bike(), load(SESSION), 4000
    ev = air_events(d)
    part = path + ".part.npy"  # an hour's work: kept as it goes
    med, done = np.load(part) if os.path.exists(part) else np.full((len(ev), 2), np.nan), None
    for k, (a, z) in enumerate(ev):
        if np.isfinite(med[k]).all():
            continue
        if done is None or z > done[0].stop - 800:  # one window serves neighbouring events
            s = slice(max(0, a - half // 2), a - half // 2 + 2 * half)
            obj = window_objective(d, s, b, REAL, dev="cpu", air=False)
            v, _ = gauss_newton(obj, verbose=False)
            with torch.no_grad():
                done = s, obj.latents(v)[0].numpy()[:, [0, 4]]
        med[k] = np.median(done[1][a - done[0].start:z - done[0].start], 0)
        np.save(part, med)
        print(f"air {k + 1}/{len(ev)} at {a / 400:.0f} s: {np.round(1e3 * med[k])} mm", flush=True)
    np.savez(path, events=np.array(ev), travel=med)
    os.remove(part)


def bands(err):
    """RMS error in mm of [SEGMENT / 2, 2] travel at 200 Hz over SCORED: everything, below 1 Hz, above it;
    then of wheel speed, mm/s (below 40 Hz)."""
    inner = slice(SOLVED.start // 2, SOLVED.stop // 2)  # filter only what every method has
    err, cut = err[inner], slice((SCORED.start - SOLVED.start) // 2, (SCORED.stop - SOLVED.start) // 2)
    e = err[cut]
    slow = sosfiltfilt(butter(2, 1.0, fs=200, output="sos"), err, axis=0)[cut]
    speed = np.gradient(sosfiltfilt(butter(2, 40.0, fs=200, output="sos"), err, axis=0), 1 / 200, axis=0)[cut]
    return 1e3 * np.sqrt(np.stack([(x**2).mean(0) for x in (e, slow, e - slow, speed)]))


def load_net(path):
    net = model.TravelNet()
    net.load_state_dict(torch.load(path, weights_only=True)["state"])
    return net.eval()


def integral(x):
    """The plain way: double-integrated relative acceleration above 1.5 Hz, on a constant sag."""
    return x[:, features.FORK_FAST:features.FORK_FAST + 2] + 0.045


def real_features(d, geo, s):
    bias = still_biases(STILL["gt-force"])
    gyro = [np.asarray(d[f"gyr{k}"][s], float) - bias[n].numpy() for k, n in enumerate(("frame_bias", "fork.gyro_bias", "rear.gyro_bias"))]
    return features.compute(geo, gyro, [np.asarray(d[f"acc{k}"][s], float) for k in range(3)], [np.asarray(d[f"clip{k}"][s]) for k in (1, 2)])


def score(paths, count):
    b = bike()
    geo = features.geometry(b)
    nets = {os.path.basename(p)[:-3]: load_net(p) for p in paths}
    result = {}
    print(f"{'':9s}{'':10s}" + "".join(f"{h:>18s}" for h in ("travel mm", "below 1 Hz", "above 1 Hz", "speed mm/s")) + "     (front / rear rms)")
    for kind in KINDS:
        path = os.path.join(OUT, f"solver_{kind}.npz")
        solver = np.load(path)["travel"] if os.path.exists(path) else None
        rows, inside = {}, {}
        for k, r in enumerate(test_rides(kind, count)):
            x = features.compute(geo, r["gyro"], r["accel"], r["clipped"])
            truth = r["q"][::2, [0, 4]]
            est = {"constant": np.broadcast_to(truth.mean(0), truth.shape), "integral": integral(x)}
            if solver is not None:
                est["solver"] = np.zeros_like(truth)
                est["solver"][SOLVED.start // 2:SOLVED.stop // 2] = solver[k][::2]
            for name, net in nets.items():
                y, sig = model.run(net, x)
                est[name] = y
                inside.setdefault(name, []).append((np.abs(y - truth) < sig)[SCORED.start // 2:SCORED.stop // 2].mean(0))
            for name, y in est.items():
                rows.setdefault(name, []).append(bands(y - truth))
        for name, e in rows.items():
            m = np.sqrt((np.stack(e) ** 2).mean(0))
            cover = np.mean(inside[name], 0) if name in inside else None
            result[f"{kind}/{name}"] = {"rms": m.tolist(), "per_ride": np.stack(e)[:, 0].tolist(), "within_1_sigma": None if cover is None else cover.tolist()}
            print(f"{kind:9s}{name:10s}" + "".join(f"{x[0]:9.1f} /{x[1]:6.1f} " for x in m)
                  + ("" if cover is None else f"   within 1 sigma {100 * cover[0]:.0f} / {100 * cover[1]:.0f} %"))
    d = load(SESSION)
    ev = air_events(d)
    held = np.array([HELD_OUT[0] * 400 <= a < HELD_OUT[1] * 400 for a, _ in ev])
    est = {name: [] for name in ["integral", *nets]}
    for a, z in ev:
        s = slice(a - a % 2 - 4096, a - a % 2 + 4096)
        x = real_features(d, geo, s)
        cut = slice((a - s.start) // 2, max((z - s.start) // 2, (a - s.start) // 2 + 1))
        est["integral"].append(np.median(integral(x)[cut], 0))
        for name, net in nets.items():
            est[name].append(np.median(model.run(net, x)[0][cut], 0))
    path = os.path.join(OUT, "solver_air.npz")
    if os.path.exists(path):
        est["solver"] = np.load(path)["travel"]
    for name, v in est.items():
        v = 1e3 * np.abs(np.array(v))
        result[f"air/{name}"] = {"median": np.median(v, 0).tolist(), "p90": np.percentile(v, 90, 0).tolist(), "held_out_median": np.median(v[held], 0).tolist(), "events": len(v)}
        print(f"air      {name:10s} median {np.median(v, 0).round(1)}  90 % {np.percentile(v, 90, 0).round(1)}  held-out laps {np.median(v[held], 0).round(1)} mm"
              f"  ({len(v)} events, {held.sum()} held out)")
    with open(os.path.join(OUT, "score.json"), "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("solve", "solve-air", "score"))
    ap.add_argument("nets", nargs="*")
    ap.add_argument("--count", type=int, default=6, help="rides of each kind")
    ap.add_argument("--kinds", nargs="*", default=KINDS, choices=KINDS, help="for solve")
    a = ap.parse_args()
    {"solve": lambda: solve_all(a.count, a.kinds), "solve-air": solve_air, "score": lambda: score(a.nets, a.count)}[a.what]()
