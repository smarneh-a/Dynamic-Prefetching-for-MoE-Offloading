"""Collect every run summary (<name>.json) under the given folders into one table.

    python scripts/summarize_runs.py results/check_123 [more folders] [--csv results/summary.csv]

Prints one line per run and, with --csv, writes one row per run with its config and
summary fields flattened (the input to the analysis and plotting scripts).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()

    runs = []
    for d in args.dirs:
        for p in sorted(d.rglob("*.json")):
            r = json.loads(p.read_text())
            if "summary" in r and "config" in r:
                runs.append(r)
    if not runs:
        raise SystemExit("no run summaries found")

    print(f"{'run':58s} {'exact':>5s} {'miss':>6s} {'pf_acc':>6s} {'p50 ms':>8s} {'p95 ms':>8s} {'cacheGB':>7s} {'peakGB':>6s}")
    for r in runs:
        s = r["summary"]
        exact = {True: "YES", False: "NO", None: "-"}[s.get("exact_match")]
        miss = f"{s['miss_rate']:.3f}" if "miss_rate" in s else "-"
        acc = f"{s['prefetch_accuracy']:.3f}" if s.get("prefetch_accuracy") is not None else "-"
        cache = f"{r['gpu_cache_gb']:.2f}" if "gpu_cache_gb" in r else "all"
        peak = f"{r['gpu_peak_mem_gb']:.1f}" if "gpu_peak_mem_gb" in r else "-"
        print(f"{r['name']:58s} {exact:>5s} {miss:>6s} {acc:>6s} {s['latency_ms_p50']:8.2f} "
              f"{s['latency_ms_p95']:8.2f} {cache:>7s} {peak:>6s}")
    bad = [r["name"] for r in runs if r["summary"].get("exact_match") is False]
    print(f"\n{len(runs)} runs; exact-match failures: {len(bad)}" + (f" -> {bad}" if bad else ""))

    if args.csv:
        rows = [flatten({k: v for k, v in r.items() if k != "env"}) | {"gpu": r.get("env", {}).get("gpu")} for r in runs]
        fields = sorted({k for row in rows for k in row})
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
