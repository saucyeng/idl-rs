"""Writes core/tests/fixtures/scipy_goldens.json: fixed inputs, workbook
expressions, and what numpy or scipy returns for each one.

The Rust test `math::tests_scipy_goldens` evaluates every expression with the
engine and compares the result with the stored output, within the case's
tolerance. Run this script again only when a case is added or changed, and
commit the JSON with it. Method: docs/superpowers/specs/
2026-12-20-idl1-engine-benchmarks-DRAFT.md §3 (in the idl1-app repo).

Usage: python make_goldens.py
"""

import json
import os
import platform

import numpy as np
import scipy
from scipy import integrate, signal

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "core", "tests", "fixtures", "scipy_goldens.json")

FS = 400.0  # Hz, the logger's IMU rate
TOL = 1e-9  # default tolerance, relative to the largest |expected| value

# Differences found on 2026-12-20 that wait for a decision. A case that carries
# one is expected to differ, and the Rust test fails when it starts to match,
# so the mark is removed together with the fix.
HANN = "the engine's Hann window is symmetric; scipy's spectral functions use the periodic form"
HANN_MEDIAN = HANN + "; and the engine's median average leaves out scipy's bias correction"


def t_us(n, rate):
    """The engine's synthetic sample times for a fixed-rate test channel, in
    microseconds: int(i * 1e6 / rate), truncated as Rust's `as i64` does."""
    return np.array([int(i * 1_000_000.0 / rate) for i in range(n)], dtype=np.int64)


def make_inputs():
    """Fixed test signals, from one seeded generator.

    Short channels (256 samples) serve the element-wise, aggregate and
    time-domain cases; long channels (2048 samples) serve filters and spectra,
    which need more than a few cycles of their lowest frequency."""
    rng = np.random.default_rng(20261220)
    n_short, n_long = 256, 2048

    def tones(n):
        t = np.arange(n) / FS
        return (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 37 * t)
                + 0.2 * np.sin(2 * np.pi * 120 * t) + 0.1 * rng.standard_normal(n))

    a = tones(n_short)
    b = 0.8 * np.roll(a, 3) + 0.3 * rng.standard_normal(n_short) + 0.05  # never 0
    # an offset plus a ramp plus noise, for detrend
    s = 1000.0 + 0.02 * np.arange(n_short) + 0.1 * rng.standard_normal(n_short)
    # a 150 Hz channel spanning a's time range, for resample
    z = rng.standard_normal(96)
    x = tones(n_long)
    # y is x through a delay and a low-pass, plus noise: a system to identify
    sos = signal.butter(2, 60, "low", fs=FS, output="sos")
    y = signal.sosfilt(sos, np.roll(x, 2)) + 0.05 * rng.standard_normal(n_long)
    return {
        "a": (a, FS),
        "b": (b, FS),
        "s": (s, FS),
        "z": (z, 150.0),
        "x": (x, FS),
        "y": (y, FS),
    }


def rolling(v, w, fn):
    """A causal window of w samples, shortened at the left edge, as the
    engine's rolling mean, rms and std define it."""
    return np.array([fn(v[max(0, i - w + 1):i + 1]) for i in range(len(v))])


def round_half_away(v):
    """The engine's `round`: half away from zero, not numpy's half to even."""
    return np.copysign(np.floor(np.abs(v) + 0.5), v)


def cases(ch):
    """(expression, reference description, expected, tolerance, note, known difference)."""
    a, b, s, x, y = (ch[k][0] for k in ("a", "b", "s", "x", "y"))
    z = ch["z"][0]
    au = np.clip(a, -1.0, 1.0)  # inside asin/acos's domain
    out = []

    def add(expr, ref, expected, tol=TOL, note="", known=""):
        out.append((expr, ref, expected, tol, note, known))

    # element-wise maths
    add("abs([a])", "np.abs(a)", np.abs(a))
    add("sqrt(abs([a]))", "np.sqrt(np.abs(a))", np.sqrt(np.abs(a)))
    add("sign([a])", "np.sign(a)", np.sign(a))
    add("floor([a] * 3)", "np.floor(a * 3)", np.floor(a * 3))
    add("ceil([a] * 3)", "np.ceil(a * 3)", np.ceil(a * 3))
    add("round([a] * 3)", "np.copysign(np.floor(np.abs(a*3) + 0.5), a*3)", round_half_away(a * 3),
        note="half away from zero by design, not numpy.round's half to even")
    add("pow([a], 3)", "np.power(a, 3)", np.power(a, 3))
    add("min([a], [b])", "np.minimum(a, b)", np.minimum(a, b))
    add("max([a], [b])", "np.maximum(a, b)", np.maximum(a, b))
    add("clip([a], -0.5, 0.5)", "np.clip(a, -0.5, 0.5)", np.clip(a, -0.5, 0.5))
    add("sin([a])", "np.sin(a)", np.sin(a))
    add("cos([a])", "np.cos(a)", np.cos(a))
    add("tan([a])", "np.tan(a)", np.tan(a))
    add("asin(clip([a], -1, 1))", "np.arcsin(np.clip(a, -1, 1))", np.arcsin(au))
    add("acos(clip([a], -1, 1))", "np.arccos(np.clip(a, -1, 1))", np.arccos(au))
    add("atan([a])", "np.arctan(a)", np.arctan(a))
    add("atan2([a], [b])", "np.arctan2(a, b)", np.arctan2(a, b))
    add("sinh([a])", "np.sinh(a)", np.sinh(a))
    add("cosh([a])", "np.cosh(a)", np.cosh(a))
    add("tanh([a])", "np.tanh(a)", np.tanh(a))
    add("deg2rad([a] * 90)", "np.deg2rad(a * 90)", np.deg2rad(a * 90))
    add("rad2deg([a])", "np.rad2deg(a)", np.rad2deg(a))
    add("[a] + [b]", "a + b", a + b)
    add("[a] - [b]", "a - b", a - b)
    add("[a] * [b]", "a * b", a * b)
    add("[a] / [b]", "a / b", a / b)
    add("[a] > [b]", "(a > b).astype(float)", (a > b).astype(float))
    add("where([a] > 0, [a], 0)", "np.where(a > 0, a, 0)", np.where(a > 0, a, 0.0))
    add("sqrt([a]*[a] + [b]*[b] + [s]*[s])", "np.sqrt(a*a + b*b + s*s)", np.sqrt(a * a + b * b + s * s))

    # aggregates (scalars)
    add("sum([a])", "np.sum(a)", np.sum(a))
    add("mean([a])", "np.mean(a)", np.mean(a))
    add("rms([a])", "np.sqrt(np.mean(a**2))", np.sqrt(np.mean(a ** 2)))
    add("std([a])", "np.std(a)  # ddof=0", np.std(a))
    add("median([a])", "np.median(a)", np.median(a))
    add("percentile([a], 90)", "np.percentile(a, 90)  # linear", np.percentile(a, 90))
    add("min([a])", "np.min(a)", np.min(a))
    add("max([a])", "np.max(a)", np.max(a))
    add("count([a])", "len(a)", float(len(a)))

    # rolling windows (causal, shortened at the left edge)
    add("mean([a], 32)", "causal 32-sample window mean", rolling(a, 32, np.mean),
        note="O(N) running sum; equal to the window definition to a few ulp")
    add("rms([a], 32)", "causal 32-sample window rms", rolling(a, 32, lambda w: np.sqrt(np.mean(w ** 2))),
        tol=1e-9)
    add("std([a], 32)", "causal 32-sample window np.std", rolling(a, 32, np.std), tol=1e-9)

    # time-domain operators
    add("cumulative_trapezoid([a])", "integrate.cumulative_trapezoid(a, dx=1/fs, initial=0)",
        integrate.cumulative_trapezoid(a, dx=1 / FS, initial=0))
    add("gradient([a])", "np.gradient(a, 1/fs)", np.gradient(a, 1 / FS))
    add("detrend([s])", "signal.detrend(s, type='linear')", signal.detrend(s, type="linear"), tol=1e-9)
    add("detrend([s], \"constant\")", "signal.detrend(s, type='constant')", signal.detrend(s, type="constant"))
    ta, tz = t_us(len(a), FS), t_us(len(z), 150.0)
    zi = np.interp(ta.astype(float), tz.astype(float), z, left=np.nan, right=np.nan)
    add("resample([z], [a])", "np.interp(t_a, t_z, z), NaN outside z's span", zi,
        note="z is 96 samples at 150 Hz; a's times past z's last sample are NaN")

    # zero-phase Butterworth filters
    for order, cut, kind in ((2, 10.0, "low"), (4, 50.0, "low"), (2, 0.3, "high")):
        sos = signal.butter(order, cut, kind, fs=FS, output="sos")
        add(f'butter({order}, {cut}, "{kind}", [x])',
            f"signal.sosfiltfilt(signal.butter({order}, {cut}, '{kind}', fs=fs, output='sos'), x)",
            signal.sosfiltfilt(sos, x))

    # spectra
    add("periodogram([x])", "signal.periodogram(x, fs)[1]", signal.periodogram(x, FS)[1])
    add('periodogram([x], window="hann", scaling="spectrum")',
        "signal.periodogram(x, fs, window='hann', scaling='spectrum')[1]",
        signal.periodogram(x, FS, window="hann", scaling="spectrum")[1], known=HANN)
    add("welch([x])", "signal.welch(x, fs)[1]  # hann, nperseg=256", signal.welch(x, FS)[1], known=HANN)
    add('welch([x], nperseg=512, noverlap=128, detrend="linear")',
        "signal.welch(x, fs, nperseg=512, noverlap=128, detrend='linear')[1]",
        signal.welch(x, FS, nperseg=512, noverlap=128, detrend="linear")[1], known=HANN)
    add('welch([x], average="median")', "signal.welch(x, fs, average='median')[1]",
        signal.welch(x, FS, average="median")[1], known=HANN_MEDIAN)
    _, pxy = signal.csd(x, y, FS)
    _, pxx = signal.welch(x, FS)
    add("transfer([x], [y])", "abs(signal.csd(x, y, fs)[1]) / signal.welch(x, fs)[1]", np.abs(pxy) / pxx,
        known=HANN)
    add("transfer_phase([x], [y])", "np.angle(signal.csd(x, y, fs)[1], deg=True)", np.angle(pxy, deg=True),
        known=HANN)
    add("coherence([x], [y])", "signal.coherence(x, y, fs)[1]", signal.coherence(x, y, FS)[1], known=HANN)
    return out


def as_json(v):
    """A float, or a list of floats, with NaN written as null (JSON has no NaN)."""
    if np.ndim(v) == 0:
        f = float(v)
        return None if np.isnan(f) else f
    return [None if np.isnan(f) else float(f) for f in np.asarray(v, dtype=float)]


def main():
    ch = make_inputs()
    doc = {
        "about": "Workbook expressions and numpy/scipy outputs on the same inputs. "
                 "Written by rust/bench/make_goldens.py; do not edit by hand.",
        "generator": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "default_tolerance": "relative to the largest |expected| value of the case",
        "channels": {k: {"rate_hz": r, "samples": as_json(v)} for k, (v, r) in ch.items()},
        "cases": [
            {"expr": e, "reference": r, "tolerance": t, "note": n, "known_difference": k, "expected": as_json(x)}
            for e, r, x, t, n, k in cases(ch)
        ],
    }
    # one channel or case per line, so a diff shows which case moved
    with open(OUT, "w", newline="\n") as f:
        f.write("{\n")
        for key in ("about", "generator", "default_tolerance"):
            f.write(f" {json.dumps(key)}: {json.dumps(doc[key])},\n")
        f.write(' "channels": {\n')
        names = list(doc["channels"])
        for i, k in enumerate(names):
            f.write(f"  {json.dumps(k)}: {json.dumps(doc['channels'][k])}{',' if i < len(names) - 1 else ''}\n")
        f.write(" },\n \"cases\": [\n")
        for i, c in enumerate(doc["cases"]):
            f.write(f"  {json.dumps(c)}{',' if i < len(doc['cases']) - 1 else ''}\n")
        f.write(" ]\n}\n")
    print(f"wrote {len(doc['cases'])} cases to {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
