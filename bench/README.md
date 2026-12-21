# Benchmarks against numpy and scipy

These tools answer three questions about the maths engine. The Python here is
for development only: neither the engine nor its tests need Python.

## Do our numbers match?

`make_goldens.py` runs numpy and scipy on fixed inputs and writes
`core/tests/fixtures/scipy_goldens.json`. The tests in
`core/src/math/tests_scipy_goldens.rs` evaluate the same expressions with the
engine and compare. They run in the normal engine suite. Run the script again
only after adding or changing a case, and commit the JSON with it.

    python bench/make_goldens.py
    cargo test -p idl-rs --lib tests_scipy_goldens

A case with a `known` reason differs from scipy today and waits for a decision.
Its test fails once the case matches, so that the mark is removed.

## How fast are we?

`cases.json` pairs each workbook expression with a numpy or scipy statement.
Both sides build the same inputs, run on one thread and report the median time
of a call. Run these by hand on a quiet machine, one after the other, never in
CI. Each side takes under two minutes. Scores move by tens of per cent between
runs, so read large differences only.

    cargo bench -p idl-rs --bench math -- --save-baseline v3
    python bench/bench_numpy.py
    python bench/report.py --numpy bench/bench_numpy.json --baseline "AVX2=v3" --out <path without extension>

`--previous <earlier report>.json` lists the scores that fell by more than 20 %.
Add a case id to time one case: `cargo bench -p idl-rs --bench math -- '^welch/'`
and `python bench/bench_numpy.py welch`.

The CPU level is a build setting. A standalone checkout of this repo builds for
baseline x86-64 (128-bit SSE2). To time it with AVX2, set
`RUSTFLAGS="-C target-cpu=x86-64-v3"`; the idl1 app's repo sets that itself.

## Do the loops vectorise?

`vec_check.py` reads the assembly of the engine's hot functions for x86-64-v3
and Android arm64, and flags a kernel whose floating-point loops are all scalar.
It needs `rustup target add aarch64-linux-android` once, and no Android NDK.

    python bench/vec_check.py
