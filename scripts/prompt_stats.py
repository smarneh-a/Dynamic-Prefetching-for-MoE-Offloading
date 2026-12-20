"""Confidence intervals across prompts for cache statistics, at batch 1 and at batch 4/8,
from job A's batch-1 routing trace (32 prompts x 256 tokens per domain).

Why: the timed runs use 8 prompts x 128 tokens per domain. Tokens of one prompt are
correlated, so for claims across prompts (overall miss rate, WikiText vs FineWeb) the
sample is the prompts, not the decode steps. Here the unit is a batch (one prompt at batch
1), resampled within its domain (stratified percentile bootstrap); the miss rate is pooled
(misses / accesses) in each resample. The cache carries over from one batch to the next,
so units are not fully independent: the first few tokens of a prompt depend on the
previous prompt's experts.

Rebuilt batches: in teacher-forced decoding every prompt has its own KV cache and all
prompts have the same length (no padding), so a token's routing depends only on its own
prompt. A batch-B trace is then the batch-1 routing (and predictor scores) of its B
prompts at each position, stacked, in the engine's schedule order (a copy of
``moe_offload.runner.schedule``, which needs transformers). fp16 batched kernels round
differently, so about 1% of token-layer routings differ from a real batch-B run; ``check``
measures this against job B's real b4/b8 traces and compares the simulated counters.

    python scripts/prompt_stats.py check results/trace_11147313/trace_b1_full.npz results/sweep_11147322 \
        --out results/analysis/batch_rebuild_check.csv
    python scripts/prompt_stats.py ci results/trace_11147313/trace_b1_full.npz --batch 1,4,8 \
        --workload 8x128,32x128,32x256 --out results/analysis/prompt_ci.csv
    python scripts/prompt_stats.py groupings results/trace_11147313/trace_b1_full.npz --batch 4,8 \
        --repeats 20 --out results/analysis/batch_groupings.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from simulate_cache import Replayer  # scripts/ is on sys.path when run as a script
from moe_offload.config import OffloadConfig

DOMAINS = ("wikitext", "fineweb")
ROOT = Path(__file__).resolve().parents[1]
MIN_UNITS_FOR_CI = 4  # per domain; below this no interval is reported

# (label, policy for the simulator, config)
CONFIGS = [
    ("lru s8", "lru", OffloadConfig(slots_per_layer=8)),
    ("lru s16", "lru", OffloadConfig(slots_per_layer=16)),
    ("lru s32", "lru", OffloadConfig(slots_per_layer=32)),
    ("lfu s16", "lfu", OffloadConfig(slots_per_layer=16, policy="lfu")),
    ("lfu s32", "lfu", OffloadConfig(slots_per_layer=32, policy="lfu")),
    ("belady s16", "belady", OffloadConfig(slots_per_layer=16)),
    ("belady s32", "belady", OffloadConfig(slots_per_layer=32)),
    ("lru s16 top-4", "lru", OffloadConfig(slots_per_layer=16, prefetch_budget=4)),
    ("lru s16 top-8", "lru", OffloadConfig(slots_per_layer=16, prefetch_budget=8)),
    ("lru s16 top-8 gate 0.03", "lru", OffloadConfig(slots_per_layer=16, prefetch_budget=8, prefetch_min_score=0.03)),
    ("lru s16 top-8 gate 0.04", "lru", OffloadConfig(slots_per_layer=16, prefetch_budget=8, prefetch_min_score=0.04)),
    ("lru s16 oracle-8", "lru", OffloadConfig(slots_per_layer=16, prefetch_budget=8, prefetch_oracle=True)),
]
GROUPING_CONFIGS = ("lru s16", "lru s32", "lru s16 top-8", "lru s16 top-8 gate 0.03")


def ints(s): return [int(x) for x in s.split(",")]


def workloads(s):
    out = []
    for w in s.split(","):
        n, t = w.lower().split("x")
        out.append((int(n), int(t)))
    return out


# --- rebuilding batch-B traces from a batch-1 trace ---
def prompt_steps(trace: dict) -> dict[str, list[np.ndarray]]:
    """Per domain, each prompt's step indices ordered by position, prompts in the order
    they were run. Needs a batch-1 trace."""
    if trace["routing"].shape[2] != 1:
        raise ValueError("prompt_steps needs a batch-1 trace")
    out = {d: [] for d in DOMAINS}
    batch, pos, dom = trace["batch"], trace["pos"], trace["domains"]
    for b in np.unique(batch):  # batch ids increase in run order
        idx = np.flatnonzero(batch == b)
        d = str(dom[idx[0]])
        if not (dom[idx] == d).all():
            raise ValueError(f"batch {b} mixes domains")
        idx = idx[np.argsort(pos[idx], kind="stable")]
        if not (pos[idx] == np.arange(len(idx))).all():
            raise ValueError(f"batch {b}: positions are not 0..{len(idx) - 1}")
        out[d].append(idx)
    return out


def schedule(prompts: dict[str, list], batch_size: int, n_prompts: int, n_tokens: int, order: str) -> list:
    """Copy of moe_offload.runner.schedule: batches of (domain, prompts)."""
    per = {d: [p[:n_tokens] for p in ps[:n_prompts]] for d, ps in prompts.items()}
    batches = {d: [ps[i:i + batch_size] for i in range(0, len(ps), batch_size)] for d, ps in per.items()}
    if order == "blocked":
        return [(d, b) for d in DOMAINS for b in batches[d]]
    out = []
    for wb, fb in zip(batches["wikitext"], batches["fineweb"]):
        out += [("wikitext", wb), ("fineweb", fb)]
    return out


def rebuild(trace: dict, batch_size: int, n_prompts: int, n_tokens: int, order: str = "interleave",
            perm: dict[str, np.ndarray] | None = None) -> dict:
    """A batch-``batch_size`` trace of the workload (n_prompts x n_tokens per domain) from a
    batch-1 trace. ``perm`` reorders each domain's prompts first (random batch groupings)."""
    steps = prompt_steps(trace)
    for d, ps in steps.items():
        if len(ps) < n_prompts or min(len(p) for p in ps) < n_tokens:
            raise ValueError(f"{d}: trace has {len(ps)} prompts of >= {min(len(p) for p in ps)} tokens")
    if n_prompts % batch_size:
        raise ValueError("n_prompts must be a multiple of batch_size")
    if perm is not None:
        steps = {d: [ps[i] for i in perm[d]] for d, ps in steps.items()}
    R, P = trace["routing"], trace.get("pred_probs")
    rout, pred, dom, bat, pos = [], [], [], [], []
    for b, (d, group) in enumerate(schedule(steps, batch_size, n_prompts, n_tokens, order)):
        idx = np.stack(group, axis=1)  # (tokens, batch)
        rout.append(R[idx, :, 0, :].transpose(0, 2, 1, 3))  # (tokens, layers, batch, k)
        if P is not None:
            pred.append(P[idx, :, 0, :].transpose(0, 2, 1, 3))
        dom += [d] * n_tokens
        bat += [b] * n_tokens
        pos.append(np.arange(n_tokens))
    meta = dict(trace["meta"])
    meta["workload"] = {"batch_size": batch_size, "n_prompts": n_prompts, "n_tokens": n_tokens, "order": order}
    meta["rebuilt_from_batch1"] = True
    return {"routing": np.concatenate(rout), "pred_probs": np.concatenate(pred) if pred else None,
            "domains": np.array(dom), "batch": np.array(bat), "pos": np.concatenate(pos), "meta": meta}


def load_full(path: Path) -> dict:
    t = np.load(path)
    out = {k: t[k] for k in t.files}
    out["meta"] = json.loads(str(out["meta"]))
    out.setdefault("pred_probs", None)
    return out


# --- statistics across units (batches) ---
def unit_totals(trace: dict, rep: Replayer, misses_per_step: np.ndarray):
    """Per unit (batch): misses, accesses and domain."""
    acc_step = np.array([sum(len(x) for x in rep.needed[s]) for s in range(len(rep.needed))])
    n = int(trace["batch"].max()) + 1
    m = np.bincount(trace["batch"], weights=misses_per_step, minlength=n)
    a = np.bincount(trace["batch"], weights=acc_step, minlength=n)
    dom = np.empty(n, dtype=object)
    dom[trace["batch"]] = trace["domains"]
    return m, a, dom


def boot_indices(dom: np.ndarray, n_boot: int, rng) -> dict[str, np.ndarray]:
    """Resample indices within each domain, drawn once per workload and reused for every
    configuration (so configurations are compared on the same resamples)."""
    out = {}
    for d in DOMAINS:
        units = np.flatnonzero(dom == d)
        out[d] = units[rng.integers(0, len(units), (n_boot, len(units)))]
    return out


def ci_stats(m, a, dom, idx) -> dict:
    """Point estimates and 95% percentile intervals: overall, per domain, WikiText - FineWeb."""
    w, f = (dom == "wikitext"), (dom == "fineweb")
    row = {"miss_rate": m.sum() / a.sum(), "miss_wikitext": m[w].sum() / a[w].sum(),
           "miss_fineweb": m[f].sum() / a[f].sum()}
    row["diff_wiki_minus_fine"] = row["miss_wikitext"] - row["miss_fineweb"]
    rates = m / a
    row["unit_sd"] = float(rates.std(ddof=1)) if len(rates) > 1 else None
    units = min(int(w.sum()), int(f.sum()))
    if units >= MIN_UNITS_FOR_CI:
        mw, aw = m[idx["wikitext"]].sum(1), a[idx["wikitext"]].sum(1)
        mf, af = m[idx["fineweb"]].sum(1), a[idx["fineweb"]].sum(1)
        for key, v in (("miss_rate", (mw + mf) / (aw + af)), ("miss_wikitext", mw / aw),
                       ("miss_fineweb", mf / af), ("diff_wiki_minus_fine", mw / aw - mf / af)):
            row[f"{key}_lo"], row[f"{key}_hi"] = (float(x) for x in np.percentile(v, [2.5, 97.5]))
    return row


def code_hashes() -> str:
    files = ["scripts/prompt_stats.py", "scripts/simulate_cache.py", "src/moe_offload/simulate.py"]
    return ", ".join(f"{f} {hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]}" for f in files)


def write_csv(rows: list[dict], path: Path | None) -> None:
    if not path or not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {path}")


def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


# --- subcommands ---
def check(args) -> None:
    """Rebuilt traces against job B's real ones: routing, and simulated counters."""
    full = load_full(args.trace)
    print(f"code: {code_hashes()}")
    rows = []
    # batch 1: the rebuilt 8 x 128 traces must equal job B's batch-1 traces exactly
    for order in ("interleave", "blocked"):
        real = load_full(args.sweep / f"b1_{order}" / "trace.npz")
        w = real["meta"]["workload"]
        syn = rebuild(full, 1, w["n_prompts"], w["n_tokens"], order)
        same_r = bool(np.array_equal(syn["routing"], real["routing"]))
        same_p = bool(np.array_equal(syn["pred_probs"], real["pred_probs"]))
        same_d = bool((syn["domains"] == real["domains"]).all() and (syn["batch"] == real["batch"]).all())
        print(f"b1 {order}: rebuilt == job B trace: routing {same_r}, predictor scores {same_p}, "
              f"domains and batches {same_d}")
        if not (same_r and same_p and same_d):
            raise SystemExit("batch-1 rebuild does not reproduce job B's trace")
    # per step against a GPU run's own CSV (b1 interleaved, LRU 16 slots, no prefetch)
    syn = rebuild(full, 1, 8, 128, "interleave")
    gpu = args.sweep / "b1_interleave" / "offload_float16_b1_interleave_lru_s16_pf0.csv"
    with gpu.open() as f:
        gpu_miss = np.array([int(r["misses"]) for r in csv.DictReader(f)])
    sim = Replayer(syn).run(OffloadConfig(slots_per_layer=16))
    print(f"b1 LRU 16 per-step misses, rebuilt trace vs GPU CSV {gpu.name}: "
          f"{int((sim['misses_per_step'] == gpu_miss).sum())}/{len(gpu_miss)} steps equal")
    # batch 4 and 8: routing agreement and counters
    for B in (4, 8):
        real = load_full(args.sweep / f"b{B}_interleave" / "trace.npz")
        w = real["meta"]["workload"]
        syn = rebuild(full, B, w["n_prompts"], w["n_tokens"], "interleave")
        assert (syn["domains"] == real["domains"]).all() and (syn["batch"] == real["batch"]).all()
        rr, sr = real["routing"], syn["routing"]
        tok_same = (np.sort(rr, axis=3) == np.sort(sr, axis=3)).all(axis=3)
        steps, layers = rr.shape[:2]
        union_same = sum(set(rr[s, l].ravel().tolist()) == set(sr[s, l].ravel().tolist())
                         for s in range(steps) for l in range(layers))
        pdiff = np.abs(real["pred_probs"] - syn["pred_probs"])
        print(f"\nb{B}: token-layer top-8 sets equal {tok_same.mean():.4f} ({int((~tok_same).sum())} of "
              f"{tok_same.size} differ; per layer {(~tok_same).sum(axis=(0, 2)).tolist()}); "
              f"experts needed per (step, layer) equal {union_same}/{steps * layers}; "
              f"predictor scores max abs diff {pdiff.max():.3g}, mean {pdiff.mean():.2g}")
        rep_r, rep_s = Replayer(real), Replayer(syn)
        print(f"{'config':26s} {'miss real':>9s} {'rebuilt':>8s} {'diff':>8s} {'pf real':>8s} {'rebuilt':>8s} "
              f"{'induced real':>12s} {'rebuilt':>8s}")
        for label, pol, cfg in CONFIGS:
            a, b = rep_r.run(cfg, policy=pol), rep_s.run(cfg, policy=pol)
            rows.append({"batch": B, "config": label, "token_layer_sets_equal": float(tok_same.mean()),
                         "miss_real": a["miss_rate"], "miss_rebuilt": b["miss_rate"],
                         "miss_diff": b["miss_rate"] - a["miss_rate"],
                         "prefetch_issued_real": a["prefetch_issued"], "prefetch_issued_rebuilt": b["prefetch_issued"],
                         "prefetch_wasted_real": a["prefetch_wasted"], "prefetch_wasted_rebuilt": b["prefetch_wasted"],
                         "induced_real": a["prefetch_induced_misses"], "induced_rebuilt": b["prefetch_induced_misses"]})
            print(f"{label:26s} {a['miss_rate']:9.4f} {b['miss_rate']:8.4f} {b['miss_rate'] - a['miss_rate']:+8.4f} "
                  f"{a['prefetch_issued']:8d} {b['prefetch_issued']:8d} {a['prefetch_induced_misses']:12d} "
                  f"{b['prefetch_induced_misses']:8d}", flush=True)
    write_csv(rows, args.out)


def ci(args) -> None:
    full = load_full(args.trace)
    print(f"code: {code_hashes()}")
    print(f"bootstrap: {args.n_boot} resamples of units within each domain, seed {args.seed}; "
          f"no interval below {MIN_UNITS_FOR_CI} units per domain")
    rows = []
    for B in args.batch:
        for n_prompts, n_tokens in args.workload:
            t0 = time.perf_counter()
            tr = rebuild(full, B, n_prompts, n_tokens)  # at batch 1, the recorded trace (or its first part)
            rep = Replayer(tr)
            units_per_domain = n_prompts // B
            idx = None
            # working set: distinct experts needed per layer per step, by domain
            need = np.array([[len(x) for x in step] for step in rep.needed]).mean(axis=1)
            ws = {d: float(need[tr["domains"] == d].mean()) for d in DOMAINS}
            print(f"\nbatch {B}, {n_prompts} prompts x {n_tokens} tokens per domain: {len(tr['domains'])} steps, "
                  f"{units_per_domain} batches per domain; experts needed per layer per step: "
                  f"wikitext {ws['wikitext']:.2f}, fineweb {ws['fineweb']:.2f}")
            print(f"{'config':26s} {'miss':>6s} {'95% CI':>15s} {'wiki':>6s} {'fine':>6s} {'wiki-fine':>9s} "
                  f"{'95% CI':>17s} {'unit sd':>7s}")
            for label, pol, cfg in CONFIGS:
                sim = rep.run(cfg, policy=pol)
                m, a, dom = unit_totals(tr, rep, sim["misses_per_step"])
                if idx is None:
                    idx = boot_indices(dom, args.n_boot, np.random.default_rng(args.seed))
                row = {"batch": B, "n_prompts": n_prompts, "n_tokens": n_tokens,
                       "units_per_domain": units_per_domain, "config": label,
                       "experts_needed_wikitext": ws["wikitext"], "experts_needed_fineweb": ws["fineweb"]}
                row.update(ci_stats(m, a, dom, idx))
                steps = len(tr["domains"])
                row.update({"prefetch_accuracy": sim["prefetch_accuracy"],
                            "prefetch_wasted_per_step": sim["prefetch_wasted"] / steps,
                            "prefetch_induced_misses": sim["prefetch_induced_misses"],
                            "mb_per_step": (sim["demand_bytes"] + sim["prefetch_bytes"]) / steps / 2**20})
                rows.append(row)
                c = (f"[{row['miss_rate_lo']:.4f},{row['miss_rate_hi']:.4f}]" if "miss_rate_lo" in row else "-")
                cd = (f"[{row['diff_wiki_minus_fine_lo']:+.4f},{row['diff_wiki_minus_fine_hi']:+.4f}]"
                      if "diff_wiki_minus_fine_lo" in row else "-")
                print(f"{label:26s} {row['miss_rate']:6.4f} {c:>15s} {row['miss_wikitext']:6.4f} "
                      f"{row['miss_fineweb']:6.4f} {row['diff_wiki_minus_fine']:+9.4f} {cd:>17s} "
                      f"{fmt(row['unit_sd'], 3):>7s}", flush=True)
            print(f"({time.perf_counter() - t0:.0f} s)")
    write_csv(rows, args.out)


def groupings(args) -> None:
    """Spread of the cache statistics over random groupings of the prompts into batches
    (within each domain, all prompts and tokens of the trace)."""
    full = load_full(args.trace)
    print(f"code: {code_hashes()}")
    n_prompts = min(len(v) for v in prompt_steps(full).values())
    n_tokens = int(full["pos"].max()) + 1
    rng = np.random.default_rng(args.seed)
    cfgs = [c for c in CONFIGS if c[0] in GROUPING_CONFIGS]
    rows = []
    for B in args.batch:
        print(f"\nbatch {B}: {args.repeats} random groupings of {n_prompts} prompts x {n_tokens} tokens per domain "
              f"(seed {args.seed}); repeat 0 = the run order")
        for r in range(args.repeats + 1):
            perm = None if r == 0 else {d: rng.permutation(n_prompts) for d in DOMAINS}
            rep = Replayer(rebuild(full, B, n_prompts, n_tokens, perm=perm))
            for label, pol, cfg in cfgs:
                sim = rep.run(cfg, policy=pol)
                rows.append({"batch": B, "repeat": r, "config": label, "miss_rate": sim["miss_rate"],
                             "miss_wikitext": sim["miss_rate_wikitext"], "miss_fineweb": sim["miss_rate_fineweb"],
                             "prefetch_induced_misses": sim["prefetch_induced_misses"]})
        print(f"{'config':26s} {'run order':>9s} {'mean':>7s} {'sd':>7s} {'min':>7s} {'max':>7s}")
        for label, _, _ in cfgs:
            v = np.array([x["miss_rate"] for x in rows if x["batch"] == B and x["config"] == label and x["repeat"] > 0])
            r0 = next(x["miss_rate"] for x in rows if x["batch"] == B and x["config"] == label and x["repeat"] == 0)
            print(f"{label:26s} {r0:9.4f} {v.mean():7.4f} {v.std(ddof=1):7.4f} {v.min():7.4f} {v.max():7.4f}",
                  flush=True)
    write_csv(rows, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="rebuilt batch traces against job B's real traces")
    c.add_argument("trace", type=Path, help="batch-1 trace (job A's full trace)")
    c.add_argument("sweep", type=Path, help="job B's sweep folder (b1_interleave, b1_blocked, b4_..., b8_...)")
    c.add_argument("--out", type=Path)
    i = sub.add_parser("ci", help="confidence intervals across prompts / batches")
    i.add_argument("trace", type=Path)
    i.add_argument("--batch", type=ints, default=[1, 4, 8])
    i.add_argument("--workload", type=workloads, default=workloads("8x128,32x128,32x256"),
                   help="prompts x tokens per domain, comma-separated")
    i.add_argument("--n-boot", type=int, default=10000)
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", type=Path)
    g = sub.add_parser("groupings", help="spread over random groupings of prompts into batches")
    g.add_argument("trace", type=Path)
    g.add_argument("--batch", type=ints, default=[4, 8])
    g.add_argument("--repeats", type=int, default=20)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", type=Path)
    args = ap.parse_args()
    {"check": check, "ci": ci, "groupings": groupings}[args.cmd](args)


if __name__ == "__main__":
    main()
