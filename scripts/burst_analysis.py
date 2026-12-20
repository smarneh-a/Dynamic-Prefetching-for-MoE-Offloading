"""H5: does the transfer budget follow bursty PCIe traffic? (job G, piece b1_burst)

The traffic process logs every switch ("phase on <epoch s>" / "phase off <epoch s>") in
<level>/phases.log; every decode step has its start time in the t_wall column of the run's
CSV. Each step is assigned to the phase that was active when it started. Per run:

- p50/p95 step latency, prefetch copies per step and budget cuts per step, during bursts
  ("on") and between them ("off");
- the response after a switch: copies per step in bins of --bin seconds after each switch,
  averaged over all switches of that kind, and the number of steps until copies per step
  first reach the midpoint between the off and on levels.

    python scripts/burst_analysis.py results/abstention_<id>/b1_burst/burst \
        --out results/analysis/burst_<id>.csv --response results/analysis/burst_response_<id>.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

from compare_policies import label


def read_phases(path: Path) -> list[tuple[float, str]]:
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "phase" and parts[1] in ("on", "off"):
            out.append((float(parts[2]), parts[1]))
    return sorted(out)


def assign(t: np.ndarray, switches: list[tuple[float, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Phase of each step ('on', 'off', or 'before' the first switch) and seconds since the
    last switch."""
    times = [s[0] for s in switches]
    phase = np.empty(len(t), dtype=object)
    since = np.full(len(t), np.nan)
    for i, x in enumerate(t):
        j = bisect_right(times, x) - 1
        if j < 0:
            phase[i] = "before"
        else:
            phase[i], since[i] = switches[j][1], x - times[j]
    return phase, since


def load(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in ("t_wall", "latency_ms", "prefetch_issued", "prefetch_budget_cut", "prefetch_idle", "prefetch_decisions"):
        if k in rows[0]:
            cols[k] = np.array([float(r[k]) for r in rows])
    return cols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="a burst level folder with phases.log and run results")
    ap.add_argument("--bin", type=float, default=1.0, help="seconds per bin of the response after a switch")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--response", type=Path)
    args = ap.parse_args()
    switches = read_phases(args.folder / "phases.log")
    if not switches:
        raise SystemExit(f"no phase switches in {args.folder / 'phases.log'}")
    rows, resp = [], []
    print(f"{args.folder}: {len(switches)} switches")
    print(f"  {'policy':22s} {'p50 on':>7s} {'p50 off':>7s} {'p95 on':>7s} {'p95 off':>7s} "
          f"{'copies on':>9s} {'copies off':>10s} {'steps to mid':>12s}")
    for js in sorted(args.folder.glob("offload_*.json")):
        run = json.loads(js.read_text())
        st = load(js.with_suffix(".csv"))
        if "t_wall" not in st:
            print(f"  skip {run['name']}: no t_wall column (results made before 5 Dec)")
            continue
        pol = label(run["config"]["offload"])
        phase, since = assign(st["t_wall"], switches)
        row = {"name": run["name"], "policy": pol, "steps": len(phase)}
        for ph in ("on", "off"):
            sel = phase == ph
            row[f"steps_{ph}"] = int(sel.sum())
            if not sel.any():
                continue
            lat = st["latency_ms"][sel]
            row[f"p50_{ph}"] = float(np.percentile(lat, 50))
            row[f"p95_{ph}"] = float(np.percentile(lat, 95))
            for k in ("prefetch_issued", "prefetch_budget_cut", "prefetch_idle"):
                if k in st:
                    row[f"{k}_per_step_{ph}"] = float(st[k][sel].mean())
        # response: copies per step by time since the last switch
        steps_to_mid = {}
        if "prefetch_issued" in st and row.get("steps_on") and row.get("steps_off"):
            on_lvl, off_lvl = row["prefetch_issued_per_step_on"], row["prefetch_issued_per_step_off"]
            mid = (on_lvl + off_lvl) / 2
            for ph in ("on", "off"):
                sel = phase == ph
                nb = int(np.nanmax(since[sel]) // args.bin) + 1
                for b in range(nb):
                    m = sel & (since >= b * args.bin) & (since < (b + 1) * args.bin)
                    if m.any():
                        resp.append({"policy": pol, "phase": ph, "t_s": (b + 0.5) * args.bin,
                                     "copies_per_step": float(st["prefetch_issued"][m].mean()), "n": int(m.sum())})
                # steps after each switch until copies per step cross the midpoint, median over switches
                counts = []
                idx = np.flatnonzero(sel)
                starts = idx[np.r_[True, np.diff(idx) > 1]]
                for s0 in starts:
                    k, n = s0, 0
                    while k < len(phase) and phase[k] == ph:
                        crossed = st["prefetch_issued"][k] <= mid if ph == "on" else st["prefetch_issued"][k] >= mid
                        if crossed:
                            break
                        k, n = k + 1, n + 1
                    counts.append(n)
                reacts = abs(on_lvl - off_lvl) >= 0.5  # otherwise the policy does not follow the bursts
                steps_to_mid[ph] = float(np.median(counts)) if counts and reacts else None
                row[f"steps_to_mid_after_{ph}"] = steps_to_mid[ph]
        rows.append(row)

        def f(k, nd=1):
            return f"{row[k]:.{nd}f}" if row.get(k) is not None else "-"
        print(f"  {pol:22s} {f('p50_on'):>7s} {f('p50_off'):>7s} {f('p95_on'):>7s} {f('p95_off'):>7s} "
              f"{f('prefetch_issued_per_step_on', 2):>9s} {f('prefetch_issued_per_step_off', 2):>10s} "
              f"{f('steps_to_mid_after_on', 0):>6s}/{f('steps_to_mid_after_off', 0):<5s}")
    for path, data in ((args.out, rows), (args.response, resp)):
        if path and data:
            path.parent.mkdir(parents=True, exist_ok=True)
            fields = list(dict.fromkeys(k for r in data for k in r))
            with path.open("w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
                wr.writeheader()
                wr.writerows(data)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
