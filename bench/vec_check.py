"""Checks whether the engine's hot loops compile to vector instructions, on
x86-64-v3 (AVX2) and on Android arm64 (NEON).

It emits the assembly of the idl-rs library for each target, finds every
innermost loop in the functions listed in KERNELS, and classifies the loop by
the floating-point instructions inside it:

  full     packed, full width (ymm on x86-64-v3, two f64 lanes on NEON)
  partial  packed, but only 128 bits wide on x86-64-v3
  scalar   floating-point work, one value at a time
  (a loop with no floating-point arithmetic is not counted)

A function is vectorised when it has a full-width loop, and scalar when it has
floating-point loops but no packed one. The compiler keeps a scalar loop for
the leftover elements of a vectorised one, so scalar loops beside a packed one
are normal. A kernel may cover several functions; it is flagged MIXED or SCALAR
when some or all of those with floating-point loops are scalar. The check says
that vector code exists, not that it runs often; the speed benches say that.

The arm64 build needs no Android NDK. Nothing is linked, so the one C
dependency (zstd, through parquet) is replaced by an empty archive.

Usage: python vec_check.py [--target x86|arm]... [--json FILE]
Method: idl1-app docs/superpowers/specs/2026-12-20-idl1-engine-benchmarks-DRAFT.md §5.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
RUST = os.path.dirname(HERE)

if os.name == "nt":
    X86 = "x86_64-pc-windows-msvc"
else:
    X86 = "x86_64-unknown-linux-gnu"
TARGETS = {
    "x86": (X86, ["-C", "target-cpu=x86-64-v3"]),
    "arm": ("aarch64-linux-android", []),
}

# label -> path segments that must all appear in the symbol, in this order.
# Generic code is compiled once per closure, so one label may cover several
# functions; their loops are added up.
KERNELS = {
    "elemwise (+ - * / compare)": ["math", "eval", "elemwise"],
    "abs, sqrt, floor, ...": ["math", "builtins", "unary"],
    "where": ["builtins", "where_", "to_arc_slice"],
    "sum": ["math", "aggregate", "sum"],
    "mean": ["math", "aggregate", "mean"],
    "std": ["math", "aggregate", "std_pop"],
    "rms": ["math", "aggregate", "rms"],
    "rolling windows": ["statistics", "rolling"],
    "cumulative_trapezoid": ["integration", "integrate"],
    "gradient / differentiate": ["statistics", "gradient"],
    "detrend": ["statistics", "detrend"],
    "filters (sosfiltfilt)": ["filters"],
    "welch / stft": ["fft"],
}

X86_ARITH = re.compile(r"^v?(add|sub|mul|div|sqrt|min|max|round|cmp\w*|u?comi|fn?m(?:add|sub)\d+)(pd|sd)$")
# on xmm these also serve scalar code (zeroing, abs, select), so only ymm counts
X86_LOGIC = re.compile(r"^v(and|andn|or|xor|blendv|blend)p[ds]$")
ARM_ARITH = re.compile(r"^(fadd|fsub|fmul|fdiv|fsqrt|fabs|fneg|fmla|fmls|fmadd|fmsub|fmin\w*|fmax\w*|fcm\w+|frint\w)$")
LABEL = re.compile(r"^([\w.$@?\"]+):")
JUMP = re.compile(r"^\s+(j\w+|b|b\.\w+|cbn?z|tbn?z)\s+(?:.*,\s*)?([\w.$]+)\s*$")


def stub_c_toolchain(directory):
    """A C compiler and archiver that produce empty files, for builds where
    nothing is linked. Returns the environment variables that select them."""
    os.makedirs(directory, exist_ok=True)
    stub = os.path.join(directory, "stub.py")
    with open(stub, "w", newline="\n") as f:
        f.write(
            "import sys\n"
            "a = sys.argv[2:]\n"
            "if sys.argv[1] == 'cc' and '-o' in a:\n"
            "    open(a[a.index('-o') + 1], 'wb').close()\n"
            "if sys.argv[1] == 'ar':\n"
            "    for p in a:\n"
            "        if p.endswith('.a'):\n"
            "            open(p, 'wb').write(b'!<arch>\\n')\n"
        )
    env = {}
    for tool, var in (("cc", "CC"), ("ar", "AR")):
        if os.name == "nt":
            path = os.path.join(directory, tool + ".cmd")
            body = f'@"{sys.executable}" "{stub}" {tool} %*\n'
        else:
            path = os.path.join(directory, tool)
            body = f'#!/bin/sh\nexec "{sys.executable}" "{stub}" {tool} "$@"\n'
        with open(path, "w", newline="\n") as f:
            f.write(body)
        os.chmod(path, 0o755)
        env[f"{var}_aarch64_linux_android"] = path
    return env


def emit_asm(key):
    """Builds the library for one target and returns its assembly text."""
    triple, flags = TARGETS[key]
    meta = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=RUST))
    # its own target directory: these builds must not disturb the shared cache
    target_dir = os.path.join(meta["target_directory"], "vec-check", key)
    out = os.path.join(target_dir, f"idl_rs-{key}.s")
    env = dict(os.environ, CARGO_TARGET_DIR=target_dir)
    env.pop("RUSTFLAGS", None)
    if key == "arm":
        env.update(stub_c_toolchain(os.path.join(target_dir, "stub")))
    cmd = ["cargo", "rustc", "-p", "idl-rs", "--lib", "--release", "--target", triple, "--",
           "-C", "codegen-units=1", "-C", "debuginfo=0", *flags, f"--emit=asm={out}"]
    if os.path.exists(out):
        os.remove(out)
        # cargo skips rustc when nothing changed; touching the root makes it run
        os.utime(os.path.join(RUST, "core", "src", "lib.rs"))
    subprocess.run(cmd, cwd=RUST, env=env, check=True)
    with open(out, encoding="utf-8", errors="replace") as f:
        return f.read()


def functions(asm):
    """Yields (symbol, lines) for each function: from its label to the next
    label that is not local to a function."""
    name, body = None, []
    for line in asm.splitlines():
        m = LABEL.match(line)
        if m and not m.group(1).startswith((".L", "$", "Lfunc")):
            if name:
                yield name, body
            name, body = m.group(1).strip('"'), []
        elif name:
            body.append(line)
    if name:
        yield name, body


def classify(line, key):
    """'full', 'partial' or 'scalar' for a floating-point instruction, else None."""
    parts = line.split(None, 1)
    if len(parts) < 2 or parts[0].startswith((".", "#", "//")):
        return None
    op, args = parts
    if key == "x86":
        if X86_LOGIC.match(op):
            return "full" if "ymm" in args else None
        m = X86_ARITH.match(op)
        if not m:
            return None
        if m.group(2) == "sd":
            return "scalar"
        return "full" if "ymm" in args else "partial"
    if not ARM_ARITH.match(op.split(".")[0]):
        return None
    if ".2d" in op or ".2d" in args:
        return "full"
    return "scalar" if re.match(r"d\d+", args) or re.search(r"\bd\d+\b", args) else None


def innermost_loops(body):
    """Line ranges (start, end) from a label to a later jump back to it, that
    contain no other such range."""
    at = {}
    spans = []
    for i, line in enumerate(body):
        m = LABEL.match(line)
        if m:
            at[m.group(1)] = i
            continue
        m = JUMP.match(line)
        if m and m.group(2) in at:
            spans.append((at[m.group(2)], i))
    # several jumps back to one label are one loop
    merged = {}
    for s, e in spans:
        merged[s] = max(e, merged.get(s, e))
    spans = list(merged.items())
    return [(s, e) for s, e in spans if not any((s2, e2) != (s, e) and s <= s2 and e2 <= e for s2, e2 in spans)]


def check(key):
    """For one target and each kernel: how many functions match, how many of
    them are vectorised, half width or scalar, and the names of the scalar ones."""
    result = {k: {"functions": 0, "full": 0, "partial": 0, "scalar": 0, "scalar_names": []} for k in KERNELS}
    for name, body in functions(emit_asm(key)):
        if "idl_rs" not in name:
            continue
        for label, segments in KERNELS.items():
            pos = 0
            for seg in segments:
                pos = name.find(seg, pos)
                if pos < 0:
                    break
                pos += len(seg)
            if pos < 0:
                continue
            row = result[label]
            row["functions"] += 1
            kinds = {classify(line, key) for s, e in innermost_loops(body) for line in body[s:e + 1]}
            for kind in ("full", "partial", "scalar"):
                if kind in kinds:
                    row[kind] += 1
                    if kind == "scalar":
                        row["scalar_names"].append(name)
                    break
    return result


def verdict(row):
    if row["functions"] == 0:
        return "not found (inlined into its caller)"
    if row["full"]:
        return "MIXED" if row["scalar"] or row["partial"] else "vectorised"
    if row["partial"]:
        return "HALF WIDTH"
    return "SCALAR" if row["scalar"] else "no float loops"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", action="append", choices=list(TARGETS))
    ap.add_argument("--json")
    args = ap.parse_args()
    keys = args.target or list(TARGETS)
    # each target has its own build directory, so the builds can run side by side
    with ThreadPoolExecutor() as pool:
        doc = dict(zip(keys, pool.map(check, keys)))
    for key in keys:
        print(f"\n{TARGETS[key][0]}")
        for label, row in doc[key].items():
            print(f"  {label:28} {verdict(row):36} functions with float loops: {row['full']} full width, "
                  f"{row['partial']} half width, {row['scalar']} scalar")
    if args.json:
        with open(args.json, "w", newline="\n") as f:
            json.dump(doc, f, indent=1)


if __name__ == "__main__":
    main()
