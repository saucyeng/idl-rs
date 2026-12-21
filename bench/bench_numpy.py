"""Times the numpy or scipy statement of every case in cases.json, at every
size, on one thread, and writes the medians to a JSON file.

The inputs are built by the same formula as core/benches/math.rs, so both
sides see the same values. report.py reads the output beside Criterion's.

Usage: python bench_numpy.py [--quick] [--out FILE] [CASE_ID ...]
  --quick   only the two smaller sizes
  --out     where to write the results (default: bench_numpy.json beside this script)
"""

import os

# one thread, as the Rust side runs; must be set before numpy loads
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import timeit  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import integrate, signal  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RATE_HZ = 400.0


def noise(i):
    """Deterministic noise in -0.5..0.5, Knuth's multiplicative hash, as the
    Rust bench computes it."""
    return ((i.astype(np.uint64) * np.uint64(2_654_435_761)) & np.uint64(0xFFFF_FFFF)).astype(np.float64) / 4_294_967_296.0 - 0.5


def inputs(n):
    """Channels a, b and c, as core/benches/math.rs builds them."""
    i = np.arange(n)
    t = i / RATE_HZ
    a = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 37 * t) + 0.3 * noise(i)
    b = 0.8 * np.cos(2 * np.pi * 3 * t) + 0.3 * noise(i + 7) + 1.5
    c = 0.5 * np.sin(2 * np.pi * 11 * t) + 0.3 * noise(i + 13)
    return a, b, c


def rolling_mean(v, w):
    """Causal mean over w samples, shortened at the left edge: the usual
    numpy idiom (cumulative sum), which is O(N) like the engine's."""
    cs = np.cumsum(v)
    out = np.empty_like(v)
    out[:w] = cs[:w] / np.arange(1, min(w, len(v)) + 1)
    out[w:] = (cs[w:] - cs[:-w]) / w
    return out


def rolling_std(v, w):
    """Causal population std over w samples, shortened at the left edge, from
    cumulative sums of v and v squared. This is the fast numpy idiom; it loses
    precision on large offsets, which the engine's shifted sums do not."""
    m = rolling_mean(v, w)
    m2 = rolling_mean(v * v, w)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


SOS_LOW4 = signal.butter(4, 50, "low", fs=RATE_HZ, output="sos")


def time_case(stmt, env, n):
    """Median seconds per call, over repeats of about 0.05 s each (one call per
    repeat when a call takes longer than that)."""
    timer = timeit.Timer(stmt, globals=env)
    timer.timeit(1)  # warm caches and any lazy import
    number = 1
    while (took := timer.timeit(number)) < 0.01:
        number *= 4
    number = max(1, round(number * 0.05 / took))
    repeats = 9 if n >= 1_000_000 else 15
    times = timer.repeat(repeat=repeats, number=number)
    return statistics.median(times) / number


def simd_summary():
    """numpy's SIMD extensions: the baseline it was built for and the ones it
    found on this CPU at runtime."""
    try:
        cfg = np.show_config(mode="dicts")
        simd = cfg.get("SIMD Extensions", {})
        return {"baseline": simd.get("baseline", []), "found": simd.get("found", []), "not_found": simd.get("not found", [])}
    except Exception as e:  # numpy's config layout is not a stable API
        return {"error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "bench_numpy.json"))
    ap.add_argument("ids", nargs="*")
    args = ap.parse_args()

    with open(os.path.join(HERE, "cases.json")) as f:
        doc = json.load(f)
    sizes = doc["sizes"][:2] if args.quick else doc["sizes"]
    cases = [c for c in doc["cases"] if not args.ids or c["id"] in args.ids]

    results = []
    for n in sizes:
        a, b, c = inputs(n)
        env = {"np": np, "signal": signal, "integrate": integrate, "a": a, "b": b, "c": c,
               "rolling_mean": rolling_mean, "rolling_std": rolling_std, "SOS_LOW4": SOS_LOW4}
        for case in cases:
            secs = time_case(case["numpy"], env, n)
            results.append({"id": case["id"], "n": n, "seconds": secs})
            print(f"{case['id']:>14} n={n:>9}: {secs * 1e6:12.2f} us")

    out = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cpu": platform.processor(),
        "simd": simd_summary(),
        "results": results,
    }
    with open(args.out, "w", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
