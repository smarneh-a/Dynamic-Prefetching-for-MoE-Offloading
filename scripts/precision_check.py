"""Precision check for OLMoE on the V100: fp16 and bf16 against an fp32 reference.

The V100 (compute capability 7.0) has no native bf16, so experiments must use fp16 or
fp32. This script runs the same fixed prompts in each precision and reports, per domain:

- non-finite values in logits and in any layer's activations;
- the largest activation per layer, against the fp16 limit (65504);
- routing agreement with fp32: identical top-k expert set, mean overlap, top-1 match;
- the fp32 router margin (k-th minus (k+1)-th logit) where routing disagrees;
- next-token argmax agreement, KL(fp32 || candidate), max logit difference, perplexity;
- forward speed, and whether a repeated run is bit-identical (determinism).

bf16 is the precision OLMoE was trained in. Its distance from fp32 is a natural scale for
"acceptable" fp16 error. On the V100 bf16 is emulated and slow, so its speed is not a
candidate; it is reported for context only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from moe_offload.config import OLMOE_ID, OLMOE_REVISION

FP16_MAX = 65504.0
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
N_REPEAT = 8  # prompts per domain re-run to test bit-identical repeats
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # cpu only for local logic tests

# Acceptance rule for fp16, decided before the run.
THRESHOLDS = {
    "nonfinite": 0,                 # no inf or NaN anywhere
    "max_activation_frac": 0.25,    # largest activation below 25% of the fp16 limit
    "ppl_rel_diff": 0.01,           # perplexity within 1% of fp32
    "argmax_agree": 0.99,           # next-token choice matches fp32 on 99% of tokens
}


def load_prompts(prompt_dir: Path) -> dict[str, list[list[int]]]:
    out = {}
    for domain in ("wikitext", "fineweb"):
        lines = (prompt_dir / f"{domain}.jsonl").read_text().splitlines()
        out[domain] = [json.loads(line)["ids"] for line in lines if line.strip()]
    return out


class ActivationMonitor:
    """Per decoder layer: largest finite |value| and count of non-finite values in the
    outputs of every Linear (including each expert and the router) and of the layer itself.
    Accumulates on the GPU so the forward pass is not synchronized by every hook."""

    def __init__(self, model: torch.nn.Module):
        layers = model.model.layers
        device = next(model.parameters()).device
        self.max_abs = torch.zeros(len(layers), device=device)
        self.nonfinite = torch.zeros(len(layers), device=device, dtype=torch.int64)
        self.handles = []
        for i, layer in enumerate(layers):
            for module in layer.modules():
                if isinstance(module, torch.nn.Linear):
                    self.handles.append(module.register_forward_hook(self._hook(i)))
            self.handles.append(layer.register_forward_hook(self._hook(i)))

    def _hook(self, i: int):
        def fn(module, inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(t) or t.numel() == 0:
                return
            t = t.detach()
            finite = torch.isfinite(t)
            self.nonfinite[i] += (~finite).sum()
            peak = t.abs().masked_fill(~finite, 0).max().float()
            self.max_abs[i] = torch.maximum(self.max_abs[i], peak)
        return fn

    def reset(self) -> None:
        self.max_abs.zero_()
        self.nonfinite.zero_()

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def load_model(dtype: torch.dtype, attn: str):
    model = AutoModelForCausalLM.from_pretrained(
        OLMOE_ID,
        revision=OLMOE_REVISION,
        torch_dtype=dtype,
        device_map={"": DEVICE},
        attn_implementation=attn,
    )
    model.eval()
    return model


@torch.inference_mode()
def forward(model, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return fp32 logits (T, V), fp32 router logits (L, T, E), and elapsed seconds."""
    x = torch.tensor([ids], device=DEVICE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=x, output_router_logits=True, use_cache=False)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    logits = out.logits[0].float()
    router = torch.stack([r.reshape(-1, r.shape[-1]) for r in out.router_logits]).float()
    return logits, router, elapsed


def nll_sum(logits: torch.Tensor, ids: list[int]) -> float:
    target = torch.tensor(ids[1:], device=logits.device)
    return F.cross_entropy(logits[:-1], target, reduction="sum").item()


def topk_sets(router: torch.Tensor, k: int) -> torch.Tensor:
    return router.topk(k, dim=-1).indices.sort(dim=-1).values


def run_precision(name: str, prompts, attn: str, k: int, ref: dict | None) -> tuple[dict, dict]:
    """Run every prompt in one precision. With ref=None this is the fp32 reference and
    the per-prompt outputs are kept (returned as the second value) for later comparison."""
    dtype = DTYPES[name]
    t0 = time.time()
    model = load_model(dtype, attn)
    load_s = time.time() - t0
    monitor = ActivationMonitor(model)
    n_layers = len(model.model.layers)

    # Warm-up (excluded from timing).
    first = next(iter(prompts.values()))[0]
    forward(model, first)
    forward(model, first)
    monitor.reset()

    keep = {}
    report = {"dtype": name, "load_seconds": round(load_s, 1), "domains": {}}
    for domain, plist in prompts.items():
        tokens = nll = seconds = 0.0
        agg = {
            "logit_nonfinite": 0, "argmax_agree": 0, "kl_sum": 0.0, "kl_max": 0.0,
            "logit_maxdiff": 0.0, "set_match": torch.zeros(n_layers), "overlap": torch.zeros(n_layers),
            "top1_match": torch.zeros(n_layers), "positions": 0,
            "margin_all": [], "margin_mismatch": [],
        }
        first_logits = []
        monitor.reset()
        for i, ids in enumerate(plist):
            logits, router, dt = forward(model, ids)
            seconds += dt
            tokens += len(ids)
            nll += nll_sum(logits, ids)
            if i < N_REPEAT:
                first_logits.append(logits.cpu())
            if ref is None:
                keep[(domain, i)] = (logits.cpu(), router.cpu())
                continue
            r_logits, r_router = (t.to(DEVICE) for t in ref[(domain, i)])
            finite = torch.isfinite(logits).all(-1)
            agg["logit_nonfinite"] += int((~torch.isfinite(logits)).sum())
            agg["argmax_agree"] += int((logits.argmax(-1) == r_logits.argmax(-1)).sum())
            if finite.any():
                lp, lq = r_logits[finite].log_softmax(-1), logits[finite].log_softmax(-1)
                kl = (lp.exp() * (lp - lq)).sum(-1)
                agg["kl_sum"] += kl.sum().item()
                agg["kl_max"] = max(agg["kl_max"], kl.max().item())
                diff = (logits[finite] - r_logits[finite]).abs().max().item()
                agg["logit_maxdiff"] = max(agg["logit_maxdiff"], diff)
            # Routing: compare top-k sets per (layer, token).
            s_ref, s_cand = topk_sets(r_router, k), topk_sets(router, k)
            same = (s_ref == s_cand).all(-1)                              # (L, T)
            overlap = (s_cand[..., :, None] == s_ref[..., None, :]).any(-1).sum(-1) / k
            top1 = r_router.argmax(-1) == router.argmax(-1)
            agg["set_match"] += same.float().sum(-1).cpu()
            agg["overlap"] += overlap.float().sum(-1).cpu()
            agg["top1_match"] += top1.float().sum(-1).cpu()
            agg["positions"] += same.shape[1]
            top = r_router.topk(k + 1, dim=-1).values
            margin = (top[..., k - 1] - top[..., k]).flatten()
            agg["margin_all"].append(margin.cpu())
            agg["margin_mismatch"].append(margin[(~same).flatten()].cpu())

        # Determinism: re-run the first prompts and compare bit for bit.
        bit_identical, repeat_maxdiff = True, 0.0
        for i, ids in enumerate(plist[:N_REPEAT]):
            logits, _, _ = forward(model, ids)
            logits = logits.cpu()
            if not torch.equal(logits, first_logits[i]):
                bit_identical = False
                repeat_maxdiff = max(repeat_maxdiff, (logits - first_logits[i]).abs().max().item())

        d = {
            "prompts": len(plist),
            "tokens": int(tokens),
            "perplexity": float(torch.tensor(nll / (tokens - len(plist))).exp()),
            "tokens_per_second": round(tokens / seconds, 1),
            "activation_nonfinite": int(monitor.nonfinite.sum()),
            "max_activation_per_layer": [round(v, 2) for v in monitor.max_abs.tolist()],
            "max_activation": round(monitor.max_abs.max().item(), 2),
            "max_activation_frac_of_fp16_limit": round(monitor.max_abs.max().item() / FP16_MAX, 4),
            "repeat_bit_identical": bit_identical,
            "repeat_max_abs_diff": repeat_maxdiff,
        }
        if ref is not None:
            n_tok, n_pos = tokens, agg["positions"]
            all_m = torch.cat(agg["margin_all"])
            mis_m = torch.cat(agg["margin_mismatch"]) if agg["margin_mismatch"] else torch.empty(0)
            d.update({
                "logit_nonfinite": agg["logit_nonfinite"],
                "argmax_agree": round(agg["argmax_agree"] / n_tok, 5),
                "kl_mean": agg["kl_sum"] / n_tok,
                "kl_max": agg["kl_max"],
                "logit_max_abs_diff": agg["logit_maxdiff"],
                "routing_set_match": round((agg["set_match"].sum() / (n_pos * n_layers)).item(), 5),
                "routing_set_match_per_layer": [round(v, 4) for v in (agg["set_match"] / n_pos).tolist()],
                "routing_mean_overlap": round((agg["overlap"].sum() / (n_pos * n_layers)).item(), 5),
                "routing_top1_match": round((agg["top1_match"].sum() / (n_pos * n_layers)).item(), 5),
                "router_margin_median_all": round(all_m.median().item(), 5),
                "router_margin_median_at_mismatch": round(mis_m.median().item(), 5) if mis_m.numel() else None,
                "routing_mismatches": int(mis_m.numel()),
            })
        report["domains"][domain] = d

    monitor.remove()
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return report, keep


def verdict(fp32: dict, fp16: dict) -> dict:
    checks = {}
    for domain, d in fp16["domains"].items():
        ref = fp32["domains"][domain]
        ref_ppl = ref["perplexity"]
        checks[domain] = {
            "no_nonfinite": d["activation_nonfinite"] + d["logit_nonfinite"] <= THRESHOLDS["nonfinite"],
            # Headroom uses the fp32 run: it shows how large the values fp16 must hold are.
            # The fp16 run's own maximum skips values that already overflowed.
            "activation_headroom": ref["max_activation_frac_of_fp16_limit"] <= THRESHOLDS["max_activation_frac"],
            "perplexity": abs(d["perplexity"] - ref_ppl) / ref_ppl <= THRESHOLDS["ppl_rel_diff"],
            "argmax_agree": d["argmax_agree"] >= THRESHOLDS["argmax_agree"],
        }
    passed = all(all(c.values()) for c in checks.values())
    return {"thresholds": THRESHOLDS, "checks": checks, "fp16_acceptable": passed,
            "recommendation": "float16" if passed else "float32"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, default=Path("data/prompts"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument("--skip-bf16", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    prompts = load_prompts(args.prompts)
    k = 8  # OLMoE num_experts_per_tok
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none (cpu)"
    print(f"GPU: {gpu}  torch {torch.__version__}  attn={args.attn}")

    results = {"model": {"id": OLMOE_ID, "revision": OLMOE_REVISION}, "attn": args.attn, "runs": {}}
    print("== float32 (reference)")
    fp32, ref = run_precision("float32", prompts, args.attn, k, ref=None)
    results["runs"]["float32"] = fp32

    candidates = ["float16"] + ([] if args.skip_bf16 else ["bfloat16"])
    for name in candidates:
        print(f"== {name}")
        try:
            results["runs"][name], _ = run_precision(name, prompts, args.attn, k, ref=ref)
        except Exception as e:  # bf16 may be unsupported for some kernels on sm_70
            print(f"{name} failed: {type(e).__name__}: {e}")
            results["runs"][name] = {"dtype": name, "error": f"{type(e).__name__}: {e}"}

    if "error" not in results["runs"]["float16"]:
        results["verdict"] = verdict(fp32, results["runs"]["float16"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")
    print_summary(results)


def print_summary(results: dict) -> None:
    cols = ["perplexity", "tokens_per_second", "max_activation", "activation_nonfinite",
            "repeat_bit_identical", "argmax_agree", "kl_mean", "routing_set_match",
            "routing_top1_match", "router_margin_median_all", "router_margin_median_at_mismatch"]
    for domain in ("wikitext", "fineweb"):
        print(f"\n--- {domain} ---")
        print("metric".ljust(34) + "".join(n.rjust(14) for n in results["runs"]))
        for c in cols:
            row = c.ljust(34)
            for run in results["runs"].values():
                v = run.get("domains", {}).get(domain, {}).get(c, "-")
                row += (f"{v:.4g}" if isinstance(v, float) else str(v)).rjust(14)
            print(row)
    if "verdict" in results:
        v = results["verdict"]
        print(f"\nfp16 acceptable: {v['fp16_acceptable']}  ->  use {v['recommendation']}")
        print(json.dumps(v["checks"], indent=2))


if __name__ == "__main__":
    main()
