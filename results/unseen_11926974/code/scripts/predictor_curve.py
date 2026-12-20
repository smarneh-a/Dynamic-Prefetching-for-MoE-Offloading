"""Prefetch predictor quality from a routing trace, independent of any cache.

For each gate threshold: precision and recall of the experts the engine would consider
for prefetch (the top-`budget` experts by mean predicted probability, kept if the score
is >= the threshold) against the experts the next layer really uses. Also per-layer and
per-domain precision/recall without a gate, and the thresholds that reach 80% and 90%
precision (the inputs to sweep_gated.slurm).

    python scripts/predictor_curve.py results/trace_<job>/trace_b1_full.npz --budget 8 \
        --out results/trace_<job>/predictor_curve.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def mean_topk_scores(pred_probs: np.ndarray, topk: int) -> np.ndarray:
    """(steps, layers-1, batch, experts) -> (steps, layers-1, experts): each expert's
    probability averaged over the tokens, 0 where it is not in a token's top-k (the
    same score as OffloadEngine.predict)."""
    idx = np.argpartition(-pred_probs, topk - 1, axis=-1)[..., :topk]
    picked = np.zeros_like(pred_probs)
    np.put_along_axis(picked, idx, np.take_along_axis(pred_probs, idx, axis=-1), axis=-1)
    return picked.mean(axis=2)


def next_layer_truth(routing: np.ndarray, n_experts: int) -> np.ndarray:
    """(steps, layers, batch, k) -> (steps, layers-1, experts): used by the next layer."""
    steps, n_layers = routing.shape[:2]
    truth = np.zeros((steps, n_layers - 1, n_experts), dtype=bool)
    np.put_along_axis(truth, routing[:, 1:].reshape(steps, n_layers - 1, -1).astype(np.int64), True, axis=-1)
    return truth


def pr(mask: np.ndarray, truth: np.ndarray, axis=None):
    tp = (mask & truth).sum(axis=axis)
    return tp / np.maximum(mask.sum(axis=axis), 1), tp / np.maximum(truth.sum(axis=axis), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--budget", type=int, default=8, help="prefetch budget (candidates per layer)")
    ap.add_argument("--topk", type=int, default=None, help="predicted experts per token (default: model top_k)")
    ap.add_argument("--out", type=Path, help="write the curve as JSON here")
    args = ap.parse_args()

    t = np.load(args.trace)
    if "pred_probs" not in t:
        raise SystemExit(f"{args.trace} has no predictor probabilities (made with an older run_offload.py?)")
    meta = json.loads(str(t["meta"]))
    topk = args.topk or meta["top_k"]
    probs, routing, domains = t["pred_probs"], t["routing"], t["domains"]
    n_experts = probs.shape[-1]
    score = mean_topk_scores(probs, topk)
    truth = next_layer_truth(routing, n_experts)
    rank = np.argsort(np.argsort(-score, axis=-1, kind="stable"), axis=-1)
    top = (rank < args.budget) & (score > 0)
    print(f"trace {args.trace}: {probs.shape[0]} steps, batch {probs.shape[2]}, {probs.shape[1] + 1} layers, "
          f"top-{topk} per token, budget {args.budget}")

    curve = []
    print(f"\n{'gate':>6s} {'precision':>9s} {'recall':>7s} {'prefetch/layer':>14s}")
    for gate in np.round(np.arange(0.0, 0.301, 0.01), 2):
        mask = top & (score >= gate)
        p, r = pr(mask, truth)
        per_layer = mask.sum() / (mask.shape[0] * mask.shape[1])
        curve.append({"gate": float(gate), "precision": float(p), "recall": float(r), "prefetch_per_layer": float(per_layer)})
        print(f"{gate:6.2f} {p:9.3f} {r:7.3f} {per_layer:14.2f}")

    p_l, r_l = pr(top, truth, axis=(0, 2))
    print("\nno gate, per predicted layer (layer l predicts l+1):")
    print("  layer     " + " ".join(f"{l + 1:5d}" for l in range(len(p_l))))
    print("  precision " + " ".join(f"{x:5.2f}" for x in p_l))
    print("  recall    " + " ".join(f"{x:5.2f}" for x in r_l))
    per_domain = {}
    for d in sorted(set(domains.tolist())):
        sel = domains == d
        p, r = pr(top[sel], truth[sel])
        per_domain[d] = {"precision": float(p), "recall": float(r)}
        print(f"no gate, {d:9s} precision {p:.3f} recall {r:.3f}")

    suggest = {}
    for target in (0.8, 0.9):
        ok = [c for c in curve if c["precision"] >= target and c["prefetch_per_layer"] > 0]
        suggest[str(target)] = ok[0]["gate"] if ok else None
    print(f"\nsmallest gate reaching 80% precision: {suggest['0.8']}, 90%: {suggest['0.9']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"trace": str(args.trace), "budget": args.budget, "topk": topk, "curve": curve,
                                        "per_layer_precision": p_l.tolist(), "per_layer_recall": r_l.tolist(),
                                        "per_domain": per_domain, "suggested_gates": suggest}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
