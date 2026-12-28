"""Which part of the bike's motion misleads the travel network's front estimate?

Plays the solver's Beacon latents back through the forward model (so travel is
known), with one group of latents zeroed at a time, and prints the error that is
left. "evidence" is slow travel read straight off the lever term, before any
network. Run from ml/: python experiments/net_flex_trace.py runs/net/load.pt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from idlml.bike.model import B_FA, B_LAT, FRAME_ROT, FRAME_TRANS, R_ROLL, R_YAW  # noqa: E402
from net import evaluate, features, model, rides  # noqa: E402

GROUPS = {"as solved": [], "no fork bending": [B_FA, B_LAT], "  no fore-aft bending": [B_FA], "  no lateral bending": [B_LAT],
          "no frame-pod flex": FRAME_ROT + FRAME_TRANS, "  no frame-pod rotation": FRAME_ROT, "  no frame-pod translation": FRAME_TRANS,
          "no rear flex": [R_ROLL, R_YAW], "none of them": [B_FA, B_LAT, R_ROLL, R_YAW] + FRAME_ROT + FRAME_TRANS}


def main():
    b = evaluate.bike()
    geo, net = features.geometry(b), evaluate.load_net(sys.argv[1])
    inner = slice(evaluate.SCORED.start // 2, evaluate.SCORED.stop // 2)
    print(f"{'front, mm':26s}{'net rms':>9s}{'net bias':>10s}   evidence bias at " + ", ".join(f"{lo:g}-{hi:g} Hz" for lo, hi in features.EVIDENCE_BANDS))
    bands = [features.NAMES.index(f"fork_evidence_{k}_long") for k in ("low", "mid", "high")]
    for name, zero in GROUPS.items():
        rows = []
        for r in evaluate.test_rides("replay", 3, zero):
            x, truth = features.compute(geo, r["gyro"], r["accel"], r["clipped"]), r["q"][::2, 0]
            err = (model.run(net, x)[0][:, 0] - truth)[inner]
            rows.append([(err**2).mean(), err.mean(), *((x[:, i] - truth)[inner].mean() for i in bands)])
        m = np.mean(rows, 0)
        print(f"{name:26s}{1e3 * m[0]**0.5:9.1f}{1e3 * m[1]:10.1f}   " + "".join(f"{1e3 * v:10.1f}" for v in m[2:]))


if __name__ == "__main__":
    main()
