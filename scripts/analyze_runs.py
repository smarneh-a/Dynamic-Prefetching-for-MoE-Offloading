"""Per-run analysis of sweep results: confidence intervals, PCIe overlap, tail latency and
domain switches. Reads the <name>.json and <name>.csv (one row per decode step) files of
run_offload.py.

    python scripts/analyze_runs.py results/sweep_<id>/b1_interleave results/sweep_<id>/b4_interleave ... \
        --pcie results/check_11074610/pcie.json --out results/analysis/sweep_<id>.csv

Per run (one CSV row):
- latency mean/p50/p95 per decode step and miss rate, each with a 95% block-bootstrap CI.
  Steps of one prompt are correlated, so blocks of --block consecutive steps of the same
  batch are resampled (not single steps; not whole batches, as b8 has only 2).
- PCIe overlap against the folder's preload (no-copy) run of the same workload:
      copy_ms  = mean (demand + prefetch bytes per step) / pinned H2D bandwidth
      exposed  = mean latency - preload mean latency
      overlap  = 1 - exposed / copy_ms
  1 means every copy was hidden; below 0 means the run lost more time than its copies take
  (for example prediction work). Bandwidth: expert-size pinned H2D from bench_pcie.py.
- tail latency split by steps with and without a demand miss, and the slope of latency
  against misses per step (ms per missed expert).
- miss rate by position in the prompt (positions 0-7, 8-31, 32+), separately for prompts
  that follow a domain switch and prompts that follow the same domain.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BUCKETS = ((0, 8), (8, 32), (32, 10**9))
DEFAULT_GBPS = 12.3  # pinned H2D, expert-sized copies, V100 (check job 11074610)


def load_steps(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        if k == "domain":
            cols[k] = np.array(vals)
        elif k != "max_abs_diff":
            cols[k] = np.array([float(v) if v != "" else np.nan for v in vals])
    return cols


def bandwidth_gbps(pcie: Path | None, dtype: str) -> float:
    if pcie is None:
        return DEFAULT_GBPS
    size = "expert_fp32" if dtype == "float32" else "expert_fp16"
    rows = json.loads(pcie.read_text())["bandwidth"]
    return next(r["h2d_gbps"] for r in rows if r["size"] == size and r["pinned"])


def step_blocks(batch: np.ndarray, block: int) -> list[np.ndarray]:
    """Consecutive steps of the same batch, cut into blocks of at most `block` steps."""
    out = []
    for b in np.unique(batch):
        idx = np.flatnonzero(batch == b)
        out += [idx[i:i + block] for i in range(0, len(idx), block)]
    return out


def bootstrap_ci(blocks: list[np.ndarray], stat, n: int, rng) -> tuple[float, float]:
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(blocks), len(blocks))
        vals.append(stat(np.concatenate([blocks[i] for i in pick])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def analyze(task: Path, run: dict, steps: dict, baseline: dict | None, gbps: float, args, rng) -> dict:
    s, cfg = run["summary"], run["config"]
    lat = steps["latency_ms"]
    blocks = step_blocks(steps["batch"], args.block)
    off = cfg.get("offload") or {}
    row = {"task": task.name, "name": run["name"], "mode": cfg["mode"], "dtype": cfg["dtype"],
           "batch_size": cfg["workload"]["batch_size"], "order": cfg["workload"]["order"],
           "deterministic": cfg.get("deterministic", True), "policy": off.get("policy"),
           "slots": off.get("slots_per_layer"), "prefetch_budget": off.get("prefetch_budget"),
           "prefetch_min_score": off.get("prefetch_min_score"), "prefetch_oracle": off.get("prefetch_oracle"),
           "preload": off.get("preload"), "exact_match": s.get("exact_match"), "steps": len(lat),
           "trace_predictions": run.get("trace_predictions", False)}
    for name, fn in (("mean", np.mean), ("p50", lambda x: np.percentile(x, 50)), ("p95", lambda x: np.percentile(x, 95))):
        row[f"latency_{name}_ms"] = float(fn(lat))
        row[f"latency_{name}_lo"], row[f"latency_{name}_hi"] = bootstrap_ci(blocks, lambda i: fn(lat[i]), args.n_boot, rng)
    if "accesses" not in steps:
        return row

    acc, miss = steps["accesses"], steps["misses"]
    row["miss_rate"] = float(miss.sum() / max(acc.sum(), 1))
    row["miss_rate_lo"], row["miss_rate_hi"] = bootstrap_ci(
        blocks, lambda i: miss[i].sum() / max(acc[i].sum(), 1), args.n_boot, rng)
    for d in ("wikitext", "fineweb"):
        row[f"miss_rate_{d}"] = s.get(f"miss_rate_{d}")
    for k in ("prefetch_accuracy", "prefetch_issued", "prefetch_used", "prefetch_wasted", "prefetch_induced_misses",
              "prefetch_abstained", "prefetch_budget_cut"):
        row[k] = s.get(k)
    row["transfer_fraction"] = off.get("prefetch_transfer_fraction")
    row["transfer_demand"] = off.get("prefetch_transfer_demand", False)  # absent before 27 Nov
    for k, v in (run.get("link") or {}).items():  # measured link: bandwidth per copy, window, decisions
        row[f"link_{k}"] = v
    moved = steps["demand_bytes"] + steps["prefetch_bytes"]
    row["mb_per_step"] = float(moved.mean() / 2**20)
    row["wasted_mb_per_step"] = float(steps["prefetch_wasted_bytes"].mean() / 2**20)

    # PCIe overlap against the preload baseline
    row["copy_ms_per_step"] = float(moved.mean() / (gbps * 1e9) * 1e3)
    measured = (run.get("link") or {}).get("bw_gbps_p50")
    if measured:  # copy time at the bandwidth this run actually got (lower under competing traffic)
        row["copy_ms_per_step_measured_bw"] = float(moved.mean() / (measured * 1e9) * 1e3)
    if baseline is not None and not off.get("preload"):
        exposed = float(lat.mean() - baseline["latency_ms"].mean())
        row["baseline"] = baseline["name"]
        row["exposed_ms_per_step"] = exposed
        row["exposed_p95_ms"] = float(np.percentile(lat, 95) - np.percentile(baseline["latency_ms"], 95))
        row["overlap"] = 1 - exposed / row["copy_ms_per_step"] if row["copy_ms_per_step"] > 0 else None

    # tail latency with and without demand misses; cost per missed expert
    has = miss > 0
    row["share_steps_with_miss"] = float(has.mean())
    for tag, sel in (("with_miss", has), ("no_miss", ~has)):
        row[f"latency_p50_{tag}"] = float(np.percentile(lat[sel], 50)) if sel.any() else None
        row[f"latency_p95_{tag}"] = float(np.percentile(lat[sel], 95)) if sel.any() else None
    row["ms_per_missed_expert"] = float(np.polyfit(miss, lat, 1)[0]) if miss.std() > 0 else None

    # miss rate by position after a domain switch vs after the same domain
    batch, pos, dom = steps["batch"], steps["pos"], steps["domain"]
    order = list(dict.fromkeys(batch.tolist()))  # batches in run order
    prev = {}
    for j, b in enumerate(order):
        d = dom[batch == b][0]
        prev[b] = "start" if j == 0 else ("switch" if dom[batch == order[j - 1]][0] != d else "same")
    kind = np.array([prev[b] for b in batch])
    for k in ("switch", "same"):
        row[f"n_prompts_after_{k}"] = sum(1 for b in order if prev[b] == k)
        for lo, hi in BUCKETS:
            sel = (kind == k) & (pos >= lo) & (pos < hi)
            tag = f"pos{lo}_{hi}" if hi < 10**9 else f"pos{lo}_end"
            row[f"miss_rate_after_{k}_{tag}"] = float(miss[sel].sum() / acc[sel].sum()) if acc[sel].sum() else None
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="+", type=Path, help="folders with run_offload.py results (one workload each)")
    ap.add_argument("--pcie", type=Path, help="bench_pcie.py output for the H2D bandwidth (default 12.3 GB/s)")
    ap.add_argument("--block", type=int, default=16, help="bootstrap block length in steps")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="CSV with one row per run")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows = []
    for task in args.tasks:
        runs = []
        for p in sorted(task.glob("*.json")):
            r = json.loads(p.read_text())
            if "summary" in r and "config" in r and p.with_suffix(".csv").exists():
                runs.append((r, load_steps(p.with_suffix(".csv"))))
        if not runs:
            print(f"{task}: no runs")
            continue
        bases = {}  # (workload, deterministic) -> preload run
        for r, st in runs:
            if (r["config"].get("offload") or {}).get("preload"):
                key = (json.dumps(r["config"]["workload"], sort_keys=True), r["config"].get("deterministic", True))
                bases[key] = {"name": r["name"], **st}
        print(f"\n== {task} ({len(runs)} runs, preload baseline: {'yes' if bases else 'none'})")
        print(f"{'run':58s} {'p50':>7s} {'p95 [95% CI]':>21s} {'miss':>6s} {'overlap':>7s} {'ms/miss':>7s}")
        for r, st in runs:
            key = (json.dumps(r["config"]["workload"], sort_keys=True), r["config"].get("deterministic", True))
            row = analyze(task, r, st, bases.get(key), bandwidth_gbps(args.pcie, r["config"]["dtype"]), args, rng)
            rows.append(row)
            ov = f"{row['overlap']:.2f}" if row.get("overlap") is not None else "-"
            mpm = f"{row['ms_per_missed_expert']:.2f}" if row.get("ms_per_missed_expert") is not None else "-"
            miss = f"{row['miss_rate']:.3f}" if "miss_rate" in row else "-"
            ci = f"{row['latency_p95_ms']:.1f} [{row['latency_p95_lo']:.1f}, {row['latency_p95_hi']:.1f}]"
            print(f"{row['name']:58s} {row['latency_p50_ms']:7.1f} {ci:>21s} {miss:>6s} {ov:>7s} {mpm:>7s}")
    if args.out and rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with args.out.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nwrote {args.out} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
