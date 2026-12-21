"""Puts the Rust and numpy/scipy timings side by side.

Reads Criterion's medians for one or more saved baselines, and the output of
bench_numpy.py, and writes OUT.md and OUT.json. The score is numpy's time
divided by ours, as a percentage: 100 % is equal speed, more is faster than
numpy. With --previous, a score of the last baseline that fell by more than
20 % from that earlier report is listed.

Usage: python report.py --numpy bench_numpy.json --out OUT --baseline LABEL=NAME [--baseline ...]
                        [--previous EARLIER.json] [--note TEXT]
  LABEL is how the column is headed; NAME is what `cargo bench -- --save-baseline NAME` saved.
"""

import argparse
import datetime
import json
import os
import platform
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RUST = os.path.dirname(HERE)
DROP = 0.8  # a score below this share of the previous one is flagged


def run(*cmd, cwd=RUST):
    try:
        return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def commit(cwd):
    """The short commit of the repo at cwd, marked when the tree has changes."""
    dirty = run("git", "status", "--porcelain", "--untracked-files=no", cwd=cwd)
    return run("git", "rev-parse", "--short", "HEAD", cwd=cwd) + (" + uncommitted changes" if dirty else "")


def cpu():
    if os.name == "nt":
        name = run("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name")
        if name != "unknown":
            return name
    return platform.processor() or platform.machine()


def seconds(us):
    """A time in microseconds as text, in a unit that suits its size."""
    if us < 1000:
        return f"{us:.3g} µs"
    return f"{us / 1000:.3g} ms" if us < 1e6 else f"{us / 1e6:.3g} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numpy", required=True)
    ap.add_argument("--out", required=True, help="path without an extension")
    ap.add_argument("--baseline", action="append", required=True, metavar="LABEL=NAME")
    ap.add_argument("--previous")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    meta = json.loads(run("cargo", "metadata", "--format-version", "1", "--no-deps"))
    criterion = os.path.join(meta["target_directory"], "criterion")
    with open(os.path.join(HERE, "cases.json")) as f:
        cases = json.load(f)
    with open(args.numpy) as f:
        ref = json.load(f)
    numpy_s = {(r["id"], r["n"]): r["seconds"] for r in ref["results"]}
    baselines = [b.split("=", 1) for b in args.baseline]

    rows = []
    for case in cases["cases"]:
        for n in cases["sizes"]:
            if (case["id"], n) not in numpy_s:
                continue
            row = {"id": case["id"], "expr": case["expr"], "numpy_stmt": case["numpy"], "n": n,
                   "numpy_us": numpy_s[case["id"], n] * 1e6, "ours_us": {}, "score_pct": {}}
            for label, name in baselines:
                path = os.path.join(criterion, case["id"], str(n), name, "estimates.json")
                if os.path.exists(path):
                    with open(path) as f:
                        us = json.load(f)["median"]["point_estimate"] / 1000.0
                    row["ours_us"][label] = us
                    row["score_pct"][label] = 100.0 * row["numpy_us"] / us
            rows.append(row)

    doc = {
        "date": datetime.date.today().isoformat(),
        "cpu": cpu(),
        "idl_rs": commit(RUST),
        "app": commit(os.path.dirname(RUST)),
        "rustc": run("rustc", "--version"),
        "python": ref["python"], "numpy": ref["numpy"], "scipy": ref["scipy"], "numpy_simd": ref["simd"],
        "baselines": dict(baselines), "note": args.note, "rows": rows,
    }

    labels = [label for label, _ in baselines]
    md = [f"# Engine speed against numpy and scipy, {doc['date']}", "",
          f"- CPU: {doc['cpu']}, one thread.",
          f"- idl-rs {doc['idl_rs']}, idl1-app {doc['app']}, {doc['rustc']}.",
          f"- numpy {doc['numpy']}, scipy {doc['scipy']}, Python {doc['python']}; "
          f"numpy SIMD: {json.dumps(doc['numpy_simd'])}.",
          "- The score is numpy's time divided by ours. 100 % is equal speed, and more is faster than numpy.",
          "- At 1 000 samples the score includes Python's call overhead, which favours us."]
    if args.note:
        md.append(f"- {args.note}")
    md += ["", "| Case | Samples | numpy | " + " | ".join(f"{x} | {x} score" for x in labels) + " |",
           "|---|---:|---:|" + "---:|---:|" * len(labels)]
    for r in rows:
        cells = []
        for label in labels:
            if label in r["ours_us"]:
                cells += [seconds(r["ours_us"][label]), f"{r['score_pct'][label]:.0f} %"]
            else:
                cells += ["-", "-"]
        md.append(f"| {r['id']} | {r['n']:,} | {seconds(r['numpy_us'])} | " + " | ".join(cells) + " |")

    if args.previous:
        with open(args.previous) as f:
            prev = json.load(f)
        # the last baseline listed is the one that ships
        before = {(r["id"], r["n"]): list(r["score_pct"].values())[-1] for r in prev["rows"] if r["score_pct"]}
        md += ["", f"## Scores down more than 20 % since {prev['date']}", ""]
        fell = [f"- {r['id']} at {r['n']:,}: {before[r['id'], r['n']]:.0f} % to {r['score_pct'][labels[-1]]:.0f} %"
                for r in rows if (r["id"], r["n"]) in before and labels[-1] in r["score_pct"]
                and r["score_pct"][labels[-1]] < DROP * before[r["id"], r["n"]]]
        md += fell or ["None."]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", newline="\n", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    with open(args.out + ".md", "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {args.out}.md and .json ({len(rows)} rows)")


if __name__ == "__main__":
    main()
