"""Cache simulator on routing traces (the logic is in src/moe_offload/simulate.py).

Check the simulator against the GPU runs of one sweep task (they share its trace.npz):
    python scripts/simulate_cache.py validate results/sweep_<id>/b1_interleave

Simulate a grid of configurations on a trace (miss rates, prefetch traffic, Belady bound):
    python scripts/simulate_cache.py grid results/trace_<id>/trace_b1_full.npz \
        --slots 8,16,24,32,48 --policy lru,lfu,belady --prefetch-budget 0,4,8 \
        --prefetch-min-score 0,0.05,0.1 --oracle --out results/sim/b1_full.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np

from moe_offload.config import OffloadConfig
from moe_offload.simulate import ITEMSIZE, OLMOE_EXPERT_NUMEL, needed_experts, prefetch_candidates, simulate

COUNTERS = ("accesses", "hits", "misses", "demand_bytes", "prefetch_issued", "prefetch_bytes", "prefetch_used",
            "prefetch_wasted", "prefetch_wasted_bytes", "prefetch_induced_misses",
            # from 5 Dec (compared only when the GPU run recorded them)
            "prefetch_decisions", "prefetch_gate_cut", "prefetch_cache_cut", "prefetch_idle")


def ints(s): return [int(x) for x in s.split(",")]
def floats(s): return [float(x) for x in s.split(",")]
def strs(s): return s.split(",")


def load_trace(path: Path) -> dict:
    t = np.load(path)
    return {"routing": t["routing"], "pred_probs": t["pred_probs"] if "pred_probs" in t.files else None,
            "domains": t["domains"], "meta": json.loads(str(t["meta"]))}


class Replayer:
    """One trace with its needed-expert lists and prefetch candidates computed once."""

    def __init__(self, trace: dict):
        self.trace = trace
        self.n_experts = trace["meta"]["n_experts"]
        self.needed = needed_experts(trace["routing"])
        self._cands: dict[tuple, list] = {}

    def run(self, cfg: OffloadConfig, policy: str | None = None, expert_bytes: int | None = None) -> dict:
        cands = None
        if cfg.prefetch_budget:
            key = (cfg.prefetch_oracle, cfg.prefetch_budget, None if cfg.prefetch_oracle else cfg.prefetch_topk)
            if key not in self._cands:
                self._cands[key] = prefetch_candidates(cfg, self.trace["routing"], self.n_experts,
                                                       self.trace["pred_probs"])
            cands = self._cands[key]
        if expert_bytes is None:
            expert_bytes = OLMOE_EXPERT_NUMEL * ITEMSIZE[self.trace["meta"]["dtype"]]
        return simulate(self.trace["routing"], cfg, n_experts=self.n_experts, policy=policy,
                        domains=self.trace["domains"], expert_bytes=expert_bytes, needed=self.needed,
                        candidates=cands)


def validate(args) -> None:
    trace_path = args.trace or args.task_dir / "trace.npz"
    trace = load_trace(trace_path)
    rep = Replayer(trace)
    n_ok = n_bad = 0
    print(f"trace {trace_path}: {trace['routing'].shape[0]} steps, workload {trace['meta']['workload']}")
    for p in sorted(args.task_dir.glob("offload_*.json")):
        r = json.loads(p.read_text())
        if r["config"]["workload"] != trace["meta"]["workload"]:
            print(f"  skip {r['name']}: different workload")
            continue
        cfg = OffloadConfig(**r["config"]["offload"])
        if cfg.prefetch_transfer_fraction:
            print(f"  skip {r['name']}: transfer-budget decisions depend on measured timing")
            continue
        sim = rep.run(cfg, expert_bytes=r.get("expert_bytes"))
        diff = {k: (r["summary"][k], sim[k]) for k in COUNTERS if k in r["summary"] and r["summary"][k] != sim[k]}
        if diff:
            n_bad += 1
            print(f"  DIFF  {r['name']}: " + ", ".join(f"{k} gpu {g} sim {s}" for k, (g, s) in diff.items()))
        else:
            n_ok += 1
            print(f"  match {r['name']}  (misses {sim['misses']}, prefetch {sim['prefetch_issued']})")
    print(f"\n{n_ok} runs reproduced exactly, {n_bad} differ")


def grid(args) -> None:
    trace = load_trace(args.trace)
    rep = Replayer(trace)
    configs = []
    for slots, pol, budget, topk, gate, guard, gmax in itertools.product(
            args.slots, args.policy, args.prefetch_budget, args.prefetch_topk, args.prefetch_min_score,
            args.cache_guard, args.gate_max):
        if budget == 0 and (topk, gate, guard, gmax) != (args.prefetch_topk[0], args.prefetch_min_score[0],
                                                         args.cache_guard[0], args.gate_max[0]):
            continue  # prefetch settings are irrelevant without prefetch
        if pol == "belady" and budget:
            continue  # Belady is a demand-only bound
        if gmax and not gate:
            continue  # without a threshold the max gate is the same as no gate
        configs.append((pol, OffloadConfig(slots_per_layer=slots, policy="lru" if pol == "belady" else pol,
                                           prefetch_budget=budget, prefetch_topk=topk, prefetch_min_score=gate,
                                           prefetch_gate_max=bool(gmax and budget),
                                           prefetch_cache_guard=bool(guard and budget))))
        if args.oracle and budget and pol != "belady" and gate == args.prefetch_min_score[0] \
                and topk == args.prefetch_topk[0] and not gmax:
            configs.append((pol, OffloadConfig(slots_per_layer=slots, policy=pol, prefetch_budget=budget,
                                               prefetch_oracle=True, prefetch_cache_guard=bool(guard))))
    rows = []
    steps = trace["routing"].shape[0]
    print(f"trace {args.trace}: {steps} steps, batch {trace['routing'].shape[2]}; {len(configs)} configurations")
    print(f"{'policy':7s} {'slots':>5s} {'pf':>3s} {'gate':>5s} {'oracle':>6s} {'guard':>5s} {'miss':>6s} "
          f"{'pf_acc':>6s} {'wasted/step':>11s} {'induced':>7s} {'MB/step':>8s} {'idle':>5s} {'sec':>5s}")
    for pol, cfg in configs:
        try:
            cfg.validate(rep.n_experts)
        except ValueError as e:
            print(f"skip {pol} {cfg.name}: {e}")
            continue
        t0 = time.perf_counter()
        sim = rep.run(cfg, policy=pol)
        dt = time.perf_counter() - t0
        row = {"trace": str(args.trace), "policy": pol, "slots": cfg.slots_per_layer, "prefetch_budget": cfg.prefetch_budget,
               "prefetch_topk": cfg.prefetch_topk, "prefetch_min_score": cfg.prefetch_min_score,
               "prefetch_oracle": cfg.prefetch_oracle, "prefetch_cache_guard": cfg.prefetch_cache_guard,
               "prefetch_gate_max": cfg.prefetch_gate_max,
               "steps": steps}
        row.update({k: v for k, v in sim.items() if k not in ("miss_rate_per_layer", "misses_per_step")})
        row["mb_per_step"] = (sim["demand_bytes"] + sim["prefetch_bytes"]) / steps / 2**20
        row["idle_share"] = sim["prefetch_idle"] / sim["prefetch_decisions"] if sim["prefetch_decisions"] else None
        row.update({f"miss_rate_layer{l}": m for l, m in enumerate(sim["miss_rate_per_layer"])})
        rows.append(row)
        acc = f"{sim['prefetch_accuracy']:.3f}" if sim["prefetch_accuracy"] is not None else "-"
        idle = f"{row['idle_share']:.2f}" if row["idle_share"] is not None else "-"
        print(f"{pol:7s} {cfg.slots_per_layer:5d} {cfg.prefetch_budget:3d} {cfg.prefetch_min_score:5.2f}{'m' if cfg.prefetch_gate_max else ' '}"
              f"{str(cfg.prefetch_oracle):>6s} {str(cfg.prefetch_cache_guard):>5s} {sim['miss_rate']:6.3f} {acc:>6s} "
              f"{sim['prefetch_wasted'] / steps:11.2f} {sim['prefetch_induced_misses']:7d} {row['mb_per_step']:8.1f} "
              f"{idle:>5s} {dt:5.1f}", flush=True)
    if args.out and rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with args.out.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="reproduce the counters of the GPU runs in a sweep task folder")
    v.add_argument("task_dir", type=Path)
    v.add_argument("--trace", type=Path, help="default: <task_dir>/trace.npz")
    g = sub.add_parser("grid", help="simulate a grid of configurations on a trace")
    g.add_argument("trace", type=Path)
    g.add_argument("--slots", type=ints, default=[8, 16, 32])
    g.add_argument("--policy", type=strs, default=["lru", "lfu", "belady"])
    g.add_argument("--prefetch-budget", type=ints, default=[0])
    g.add_argument("--prefetch-topk", type=ints, default=[8])
    g.add_argument("--prefetch-min-score", type=floats, default=[0.0])
    g.add_argument("--cache-guard", type=ints, default=[0], help="1 = cache budget; 0,1 runs both")
    g.add_argument("--gate-max", type=ints, default=[0], help="1 = gate on the highest per-token score; 0,1 runs both")
    g.add_argument("--oracle", action="store_true", help="also oracle prefetch for every budget > 0")
    g.add_argument("--out", type=Path, help="CSV with one row per configuration")
    args = ap.parse_args()
    validate(args) if args.cmd == "validate" else grid(args)


if __name__ == "__main__":
    main()
