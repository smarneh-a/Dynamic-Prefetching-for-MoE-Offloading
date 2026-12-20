"""When does prefetch help or harm? Paired comparisons of prefetch policies, per run folder.

A run folder holds run_offload.py results of one workload on one node at one traffic level
(for example results/contention_11227352/b1_interleave/neighbor, or a job D task folder,
which had no traffic). In each folder, for every slot count, every prefetch run is compared
with the no-prefetch run and with "always prefetch" of the same slots:

- latency p50/p95 and their differences, with 95% CIs from a paired block bootstrap: the
  same resampled blocks of steps for both runs (blocks of --block consecutive steps of one
  batch; both runs execute the same steps, so the pairing removes the prompt-to-prompt
  variation that both share);
- cache and link costs: miss rate, MB copied per step, wasted prefetch MB per step,
  prefetch-induced misses per step, share of idle decisions, prefetch accuracy, exactness.

A policy "harms" at a point if its p95 is higher than without prefetch and the CI excludes
0, "helps" if lower with the CI excluding 0, and is "neutral" otherwise. These CIs cover
variation within a run, not between runs; run-to-run spread comes from repeated runs.

    python scripts/compare_policies.py results/contention_11227352/*/* results/timing_11153668/* \\
        --out results/analysis/harm_map.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

TRAFFIC = ("none", "neighbor", "same", "burst")


def label(off: dict) -> str:
    """Short policy name from an OffloadConfig dict (missing keys: options added later)."""
    if not off or off.get("preload"):
        return "preload"
    k = off.get("prefetch_budget", 0)
    if not k:
        return "none"
    if off.get("prefetch_oracle"):
        return "oracle" + ("+CB" if off.get("prefetch_cache_guard") else "")
    g = off.get("prefetch_min_score", 0.0)
    parts = [("always" if k == 8 else f"top{k}") if not g else (f"gate{g:g}" if g != 0.03 else "gate")]
    if g and off.get("prefetch_gate_max"):
        parts[0] += "(max)"
    if off.get("prefetch_transfer_fraction"):
        parts.append("TBd" if off.get("prefetch_transfer_demand") else "TB")
    if off.get("prefetch_cache_guard"):
        parts.append("CB")
    return "+".join(parts)


def load_runs(folder: Path) -> list[dict]:
    runs = []
    for p in sorted(folder.glob("offload_*.json")):
        r = json.loads(p.read_text())
        c = p.with_suffix(".csv")
        if "summary" not in r or not c.exists():
            continue
        with c.open() as f:
            rows = list(csv.DictReader(f))
        st = {k: np.array([float(x[k]) if x[k] not in ("", None) else np.nan for x in rows])
              for k in rows[0] if k not in ("domain",)}
        runs.append({"name": r["name"], "cfg": r["config"], "summary": r["summary"], "link": r.get("link") or {},
                     "steps": st, "env": r.get("env", {})})
    return runs


def blocks_of(batch: np.ndarray, block: int) -> list[np.ndarray]:
    out = []
    for b in np.unique(batch):
        idx = np.flatnonzero(batch == b)
        out += [idx[i:i + block] for i in range(0, len(idx), block)]
    return out


def paired(a: np.ndarray, b: np.ndarray, samples: list[np.ndarray], q: float) -> tuple[float, float, float]:
    """Observed difference of the q-th percentiles (a - b) and its 95% bootstrap CI."""
    obs = float(np.percentile(a, q) - np.percentile(b, q))
    bs = np.array([np.percentile(a[s], q) - np.percentile(b[s], q) for s in samples])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def folder_meta(folder: Path) -> dict:
    level = folder.name if folder.name in TRAFFIC else "none"
    piece = folder.parent.name if folder.name in TRAFFIC else folder.name
    job = (folder.parent.parent if folder.name in TRAFFIC else folder.parent).name
    return {"job": job, "piece": piece, "traffic": level}


def per_step(run: dict, key: str) -> float | None:
    v = run["steps"].get(key)
    return float(np.nanmean(v)) if v is not None else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="CSV with one row per prefetch run")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows = []
    for folder in args.folders:
        if not folder.is_dir():
            continue
        runs = [r for r in load_runs(folder) if r["cfg"].get("offload") and not r["cfg"]["offload"].get("preload")]
        if not runs:
            continue
        meta = folder_meta(folder)
        for slots in sorted({r["cfg"]["offload"]["slots_per_layer"] for r in runs}):
            group = [r for r in runs if r["cfg"]["offload"]["slots_per_layer"] == slots
                     and r["cfg"]["offload"].get("policy", "lru") == "lru"]
            base = next((r for r in group if label(r["cfg"]["offload"]) == "none"), None)
            if base is None:
                continue
            always = next((r for r in group if label(r["cfg"]["offload"]) == "always"), None)
            lat0 = base["steps"]["latency_ms"]
            blocks = blocks_of(base["steps"]["batch"], args.block)
            samples = [np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
                       for _ in range(args.n_boot)]
            w = base["cfg"]["workload"]
            print(f"\n== {folder}  (b{w['batch_size']}, {slots} slots, traffic {meta['traffic']}; "
                  f"p50/p95 differences in ms, 95% paired CI)")
            print(f"  {'policy':22s} {'p50':>7s} {'p95':>7s} {'miss':>6s} {'MB/st':>7s} {'idle':>5s} "
                  f"{'vs none p95':>24s} {'vs always p95':>24s}  verdict")
            for r in group:
                lab = label(r["cfg"]["offload"])
                lat = r["steps"]["latency_ms"]
                if len(lat) != len(lat0):
                    print(f"  skip {r['name']}: {len(lat)} steps vs {len(lat0)}")
                    continue
                s = r["summary"]
                moved = r["steps"]["demand_bytes"] + r["steps"]["prefetch_bytes"]
                row = {**meta, "folder": str(folder), "batch_size": w["batch_size"], "order": w["order"],
                       "domains": ",".join(w.get("domains", ["wikitext", "fineweb"])), "slots": slots,
                       "policy": lab, "name": r["name"], "exact_match": s.get("exact_match"), "steps": len(lat),
                       "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                       "mean_ms": float(lat.mean()), "miss_rate": s["miss_rate"],
                       "mb_per_step": float(moved.mean() / 2**20),
                       "wasted_mb_per_step": float(r["steps"]["prefetch_wasted_bytes"].mean() / 2**20),
                       "induced_per_step": per_step(r, "prefetch_induced_misses"),
                       "prefetch_accuracy": s.get("prefetch_accuracy"), "idle_share": s.get("prefetch_idle_share"),
                       "link_bw_gbps_p50": r["link"].get("bw_gbps_p50"),
                       "allowed_mean": r["link"].get("allowed_mean"), "abstain_share": r["link"].get("abstain_share"),
                       "code": (r["env"].get("code") or {}).get("hash")}
                for ref_name, ref in (("none", base), ("always", always)):
                    if ref is None or ref is r:
                        continue
                    for q, tag in ((50, "p50"), (95, "p95")):
                        d, lo, hi = paired(lat, ref["steps"]["latency_ms"], samples, q)
                        row[f"d{tag}_vs_{ref_name}"], row[f"d{tag}_vs_{ref_name}_lo"], row[f"d{tag}_vs_{ref_name}_hi"] = d, lo, hi
                if lab != "none":
                    lo, hi = row["dp95_vs_none_lo"], row["dp95_vs_none_hi"]
                    row["verdict"] = "harms" if lo > 0 else ("helps" if hi < 0 else "neutral")
                rows.append(row)

                def fmt(k):
                    return (f"{row[k]:+6.1f} [{row[k + '_lo']:+6.1f},{row[k + '_hi']:+6.1f}]"
                            if k in row else f"{'-':>24s}")
                idle = f"{row['idle_share']:.2f}" if row["idle_share"] is not None else "-"
                print(f"  {lab:22s} {row['p50_ms']:7.1f} {row['p95_ms']:7.1f} {row['miss_rate']:6.3f} "
                      f"{row['mb_per_step']:7.0f} {idle:>5s} {fmt('dp95_vs_none'):>24s} {fmt('dp95_vs_always'):>24s}"
                      f"  {row.get('verdict', '')}")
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
