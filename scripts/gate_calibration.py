"""Does the uncertainty gate hold up on held-out prompts and across a domain shift?

The gate thresholds of jobs C-E (0.03, 0.04) were read off the predictor curve of the full
batch-1 trace, which contains the evaluation prompts (the first 8 prompts of each domain,
first 128 tokens). This script recalibrates on prompts disjoint from them and checks what
the chosen threshold gives on the evaluation prompts, per domain:

- held out: calibrate on prompts >= --eval-prompts of both domains, evaluate on the
  evaluation prompts (first --eval-prompts prompts, first --eval-tokens tokens);
- cross domain: calibrate on one domain's held-out prompts, evaluate on the other domain
  (and on the same domain, for comparison): does a gate tuned on one stream keep its
  precision on another?
- reliability: for the candidates (top-`budget` by score), the share actually used by the
  next layer, per score bin and domain. If the curves coincide, a threshold means the same
  in both domains and the gate needs no domain signal;
- position: precision and prefetches per layer at the gate, by position in the prompt
  (0-7, 8-31, 32+), per domain: does the gate abstain more where a new prompt starts?

Only batch-1 traces (every step is one prompt). Same scores as the engine
(predictor_curve.mean_topk_scores).

    python scripts/gate_calibration.py results/trace_11147313/trace_b1_full.npz \
        --out results/analysis/gate_calibration.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from predictor_curve import mean_topk_scores, next_layer_truth

GATES = np.round(np.arange(0.0, 0.151, 0.01), 2)
BINS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.15, 0.25, 1.01]
POS_BUCKETS = [(0, 8), (8, 32), (32, 10**9)]


def prompt_index(domains: np.ndarray, batch: np.ndarray) -> np.ndarray:
    """Per step, the index of its prompt within its domain (order of first appearance)."""
    out = np.empty(len(batch), dtype=np.int64)
    seen: dict[str, dict[int, int]] = {}
    for i, (d, b) in enumerate(zip(domains.tolist(), batch.tolist())):
        m = seen.setdefault(d, {})
        out[i] = m.setdefault(b, len(m))
    return out


def curve(top: np.ndarray, score: np.ndarray, truth: np.ndarray, sel: np.ndarray) -> list[dict]:
    """Precision, recall and prefetches per layer for every gate, on the steps in sel."""
    t, s, tr = top[sel], score[sel], truth[sel]
    n_used = tr.sum()
    rows = []
    for g in GATES:
        m = t & (s >= g)
        tp = (m & tr).sum()
        rows.append({"gate": float(g), "precision": float(tp / max(m.sum(), 1)), "recall": float(tp / max(n_used, 1)),
                     "prefetch_per_layer": float(m.sum() / (m.shape[0] * m.shape[1]))})
    return rows


def pick(rows: list[dict], target: float) -> float | None:
    ok = [r for r in rows if r["precision"] >= target and r["prefetch_per_layer"] > 0]
    return ok[0]["gate"] if ok else None


def at(rows: list[dict], gate: float) -> dict:
    return next(r for r in rows if abs(r["gate"] - gate) < 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path, nargs="+", help="batch-1 traces; domains must differ between files")
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--eval-prompts", type=int, default=8, help="the first N prompts per domain are the evaluation set")
    ap.add_argument("--eval-tokens", type=int, default=128)
    ap.add_argument("--targets", default="0.9,0.95", help="precision targets for the calibrated gate")
    ap.add_argument("--used-gates", default="0.03,0.04", help="gates used in the GPU runs")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    parts, seen = [], set()
    for path in args.trace:
        t = np.load(path)
        if t["pred_probs"].shape[2] != 1:
            raise SystemExit(f"{path}: batch-1 traces only (every step must be one prompt)")
        doms_here = set(t["domains"].tolist())
        if doms_here & seen:
            raise SystemExit(f"{path}: domains {doms_here & seen} already come from another trace")
        seen |= doms_here
        parts.append({"meta": json.loads(str(t["meta"])), "pred_probs": t["pred_probs"], "routing": t["routing"],
                      "domains": t["domains"], "pos": t["pos"], "prompt": prompt_index(t["domains"], t["batch"])})
    meta = parts[0]["meta"]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in ("pred_probs", "routing", "domains", "pos", "prompt")}
    probs, routing, domains, pos, prompt = (cat[k] for k in ("pred_probs", "routing", "domains", "pos", "prompt"))
    score = mean_topk_scores(probs, meta["top_k"])
    truth = next_layer_truth(routing, probs.shape[-1])
    rank = np.argsort(np.argsort(-score, axis=-1, kind="stable"), axis=-1)
    top = (rank < args.budget) & (score > 0)
    doms = sorted(set(domains.tolist()))
    targets = [float(x) for x in args.targets.split(",")]
    used = [float(x) for x in args.used_gates.split(",")]

    evals = (prompt < args.eval_prompts) & (pos < args.eval_tokens)
    calib = prompt >= args.eval_prompts
    print(f"{', '.join(map(str, args.trace))}: {len(pos)} steps; calibration = prompts >= {args.eval_prompts} "
          f"({calib.sum()} steps), evaluation = first {args.eval_prompts} prompts x {args.eval_tokens} tokens "
          f"({evals.sum()} steps), budget {args.budget}")
    res: dict = {"trace": [str(x) for x in args.trace], "budget": args.budget, "eval_prompts": args.eval_prompts,
                 "eval_tokens": args.eval_tokens, "curves": {}, "held_out": {}, "cross_domain": {},
                 "reliability": {}, "position": {}}

    sets = {"calib_all": calib, "eval_all": evals}
    for d in doms:
        sets[f"calib_{d}"] = calib & (domains == d)
        sets[f"eval_{d}"] = evals & (domains == d)
    curves = {k: curve(top, score, truth, v) for k, v in sets.items()}
    res["curves"] = curves

    print("\n1. Held out: gate chosen on the calibration prompts, applied to the evaluation prompts")
    for tg in targets:
        g = pick(curves["calib_all"], tg)
        row = {"gate": g, "calib_precision": at(curves["calib_all"], g)["precision"] if g is not None else None}
        for d in ["all"] + doms:
            r = at(curves[f"eval_{d}"], g) if g is not None else None
            row[f"eval_{d}"] = r
        res["held_out"][str(tg)] = row
        print(f"  target {tg:.2f}: gate {g}  calibration precision {row['calib_precision']:.3f}  ->  evaluation "
              + "  ".join(f"{d} {row[f'eval_{d}']['precision']:.3f} ({row[f'eval_{d}']['prefetch_per_layer']:.2f}/layer)"
                          for d in ["all"] + doms))
    for g in used:
        print(f"  used gate {g}: " + "  ".join(
            f"{k} {at(curves[k], g)['precision']:.3f}/{at(curves[k], g)['recall']:.3f}/{at(curves[k], g)['prefetch_per_layer']:.2f}"
            for k in curves) + "   (precision/recall/per layer)")

    print("\n2. Cross domain: gate chosen on one domain's calibration prompts")
    for tg in targets:
        for src in doms:
            g = pick(curves[f"calib_{src}"], tg)
            out = {"gate": g}
            for dst in doms:
                out[dst] = at(curves[f"eval_{dst}"], g) if g is not None else None
            res["cross_domain"][f"{tg}_{src}"] = out
            print(f"  target {tg:.2f}, calibrated on {src:9s}: gate {g}  ->  " + "  ".join(
                f"{dst} precision {out[dst]['precision']:.3f} ({out[dst]['prefetch_per_layer']:.2f}/layer)" for dst in doms))

    print("\n3. Reliability of the score (candidates only, all prompts): share used by the next layer")
    print("  score bin      " + "  ".join(f"{d:>18s}" for d in doms))
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        cells, entry = [], {}
        for d in doms:
            m = top & (score >= lo) & (score < hi) & (domains == d)[:, None, None]
            n = int(m.sum())
            p = float((m & truth).sum() / n) if n else None
            entry[d] = {"n": n, "used": p}
            cells.append(f"{p:6.3f} (n={n:8d})" if n else f"{'-':>18s}")
        res["reliability"][f"{lo:.2f}-{hi:.2f}"] = entry
        print(f"  [{lo:.2f}, {hi:.2f})  " + "  ".join(cells))

    print("\n4. By position in the prompt (all prompts): precision / recall / prefetches per layer")
    for g in [0.0] + used:
        for d in doms:
            cells = []
            for lo, hi in POS_BUCKETS:
                sel = (domains == d) & (pos >= lo) & (pos < hi)
                r = at(curve(top, score, truth, sel), g)
                res["position"][f"g{g}_{d}_{lo}"] = r
                cells.append(f"pos {lo}-{min(hi, 999) - 1}: {r['precision']:.3f}/{r['recall']:.3f}/{r['prefetch_per_layer']:.2f}")
            print(f"  gate {g:.2f} {d:9s} " + "   ".join(cells))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
