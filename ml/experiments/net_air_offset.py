"""How much of the network's airborne front reading could a wrong fork lever explain?

Simulates the real ride's jumps with the true fork pod further along the steer
axis than the features believe, and prints what each network reads in the air.
The first row (no error) is the network's own pull toward average travel.
Run from ml/: python experiments/net_air_offset.py runs/net/load.pt runs/net/blind.pt
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from net import evaluate, features, model, rides  # noqa: E402
from net.train import SEGMENT, bike, frame_motion  # noqa: E402


def main():
    geo = features.geometry(bike())
    w, f, d = frame_motion()
    events = evaluate.air_events(d)
    nets = {os.path.basename(p)[:-3]: evaluate.load_net(p) for p in sys.argv[1:]}
    for shift in (0.0, 0.02, 0.04):
        true = bike()
        with torch.no_grad():
            true.fork_lever.add_(true.steer_axis * shift)
        read, truth = {k: [] for k in nets}, []
        for n, (a, z) in enumerate(events):
            i = a - a % 2 - SEGMENT // 2
            w0, f0 = (np.asarray(v[i:i + SEGMENT], float) for v in (w, f))
            rng = np.random.default_rng([5, n])
            r = rides.simulate(true, w0, f0, rides.invent_latents(rng, w0, f0, true, 1.0), rng)
            x = features.compute(geo, r["gyro"], r["accel"], r["clipped"])
            air = slice((a - i) // 2, (z - i) // 2 + 1)
            truth.append(np.median(r["q"][::2, 0][air]))
            for k, net in nets.items():
                read[k].append(np.median(model.run(net, x)[0][air, 0]))
        print(f"fork pod {1e3 * shift:2.0f} mm off along the axis: true travel {1e3 * np.median(truth):.0f} mm, read "
              + ", ".join(f"{k} {1e3 * np.median(v):.0f}" for k, v in read.items()))


if __name__ == "__main__":
    main()
