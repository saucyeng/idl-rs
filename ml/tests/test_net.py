import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from idlml.bike.model import D, NL, S, Bike  # noqa: E402
from net import features, model, rides  # noqa: E402
from test_gn import CAL  # noqa: E402

EXACT = rides.Errors(0, 0, 0, 0, 0, 0, (0.0, 0.0), (0.0, 0.0), 0, 0, 0, 0, 0)


def riding(n=4096, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / rides.RATE
    w = np.stack([0.5 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (1.1, 0.7, 1.7)], 1)
    f = np.array([2.0, 0.0, 9.6]) + np.stack([np.sin(2 * np.pi * f * t) for f in (3.0, 5.0, 2.0)], 1)
    return w, f


def test_features_rigid_bike_leaves_no_pod_residual():
    bike = Bike(CAL, rear_rot_per_m=0.05)
    w, f = riding()
    r = rides.simulate(bike, w, f, np.zeros((len(w), NL)), np.random.default_rng(0), EXACT)

    x = features.compute(features.geometry(bike), r["gyro"], r["accel"], r["clipped"])

    pods = [i for i, n in enumerate(features.NAMES) if n.startswith(("fork_gyro", "fork_accel", "rear_gyro", "rear_accel"))]
    assert np.abs(x[50:-50, pods]).max() < 0.05  # m/s^2 and rad/s, against 0.5 rad/s and 10 m/s^2 of motion


def test_features_fast_travel_on_a_still_bike_is_read_by_the_integral():
    bike = Bike(CAL, rear_rot_per_m=0.05)
    n = 4096
    q = np.zeros((n, NL))
    q[:, D] = 0.05 + 0.01 * np.sin(2 * np.pi * 6 * np.arange(n) / rides.RATE)
    r = rides.simulate(bike, np.zeros((n, 3)), np.tile([2.0, 0.0, 9.6], (n, 1)), q, np.random.default_rng(0), EXACT)

    x = features.compute(features.geometry(bike), r["gyro"], r["accel"], r["clipped"])

    moving = r["q"][::2, D] - r["q"][:, D].mean()
    assert np.abs(x[400:-400, features.FORK_FAST] - moving[400:-400]).max() < 3e-4


def test_invent_travel_stays_between_the_stops():
    w, f = riding(16384)
    up, fwd = np.array([0.2, 0, 0.98]), np.array([-0.98, 0, 0.2])

    travel = [rides.invent_travel(np.random.default_rng(s), w, 3 * f, up, fwd, load) for s in range(4) for load in (0.0, 1.0)]

    for front, rear in travel:
        assert front.min() > -0.02 and front.max() < rides.TRAVEL_MAX[0] + 0.02
        assert rear.min() > -0.02 and rear.max() < rides.TRAVEL_MAX[1] + 0.02


def test_run_overlapping_windows_return_one_estimate_per_sample():
    net = model.TravelNet().eval()
    x = np.random.default_rng(0).standard_normal((5001, features.N_FEATURES)).astype(np.float32)

    travel, sigma = model.run(net, x)

    assert travel.shape == sigma.shape == (5001, 2)
    assert (sigma > 0).all()


def test_loss_is_lower_for_the_true_travel():
    truth = 0.05 + 0.02 * torch.sin(torch.arange(512) / 20.0).expand(2, 2, 512)
    right = torch.cat([truth, torch.full_like(truth, model.LOG_SCALE)], 1)
    wrong = torch.cat([truth + 0.02, torch.full_like(truth, model.LOG_SCALE)], 1)

    assert model.loss_fn(right, truth, 200.0) < model.loss_fn(wrong, truth, 200.0)
