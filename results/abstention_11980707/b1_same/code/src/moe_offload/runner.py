"""Workload driver shared by the resident reference and the offload engine.

Teacher-forced decoding: batches of stored prompts are fed one token per step with a KV
cache, so every run sees exactly the same inputs and the same routing. Per step it records
latency, cache counters, a hash of the logits (exact-match check against the reference)
and the selected experts of every layer (the routing trace).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from moe_offload.config import DEFAULT_DOMAINS, WorkloadConfig

N_LOGITS_KEPT = 8  # full logits kept for the first steps, to report the size of any mismatch
COUNTER_TOTALS = ("accesses", "hits", "misses", "demand_bytes", "prefetch_issued", "prefetch_bytes", "prefetch_used",
                  "prefetch_wasted", "prefetch_wasted_bytes", "prefetch_induced_misses", "prefetch_abstained",
                  "prefetch_budget_cut", "prefetch_decisions", "prefetch_gate_cut", "prefetch_cache_cut",
                  "prefetch_idle")


def load_prompts(prompt_dir: Path, domains: tuple[str, ...] = DEFAULT_DOMAINS) -> dict[str, list[list[int]]]:
    out = {}
    for domain in domains:
        lines = (Path(prompt_dir) / f"{domain}.jsonl").read_text().splitlines()
        out[domain] = [json.loads(line)["ids"] for line in lines if line.strip()]
    return out


def schedule(prompts: dict[str, list[list[int]]], w: WorkloadConfig) -> list[tuple[str, list[list[int]]]]:
    """Batches of (domain, prompts). Same prompts and order for every run with this workload.
    Interleave cycles through w.domains batch by batch (W, F, W, F, ... for the default);
    blocked runs all batches of one domain, then the next."""
    doms = tuple(w.domains)
    per = {d: [p[: w.n_tokens] for p in prompts[d][: w.n_prompts]] for d in doms}
    batches = {d: [ps[i:i + w.batch_size] for i in range(0, len(ps), w.batch_size)] for d, ps in per.items()}
    if w.order == "blocked":
        return [(d, b) for d in doms for b in batches[d]]
    out = []
    for group in zip(*(batches[d] for d in doms)):
        out += list(zip(doms, group))
    return out


class RoutingRecorder:
    """Captures each MoE layer's router logits (works for both block types).

    With ``predictions=True`` it also records, for every layer but the last, the next
    layer's router probabilities on this layer's MoE input. These are exactly the values
    the engine's prefetch predictor computes, so a simulator can replay prefetch
    decisions. This adds one small matmul per layer to the timed forward pass.
    """

    def __init__(self, model, predictions: bool = False):
        self.logits: list[torch.Tensor] = []
        self.probs: list[torch.Tensor] = []
        layers = model.model.layers
        self.handles = []
        for l, layer in enumerate(layers):
            nxt = layers[l + 1].mlp.gate if predictions and l + 1 < len(layers) else None
            self.handles.append(layer.mlp.register_forward_hook(self._hook(nxt)))

    def _hook(self, nxt):
        def fn(module, inputs, output):
            self.logits.append(output[1])
            if nxt is not None:  # same ops as OffloadEngine.predict
                h = inputs[0]
                self.probs.append(F.softmax(nxt(h.view(-1, h.shape[-1])), dim=1, dtype=torch.float))
        return fn

    def pop(self, top_k: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(layers, tokens, top_k) selected experts, chosen exactly as the MoE block does,
        and (layers - 1, tokens, experts) next-layer probabilities, or None."""
        sel = [torch.topk(F.softmax(r, dim=1, dtype=torch.float), top_k, dim=-1).indices for r in self.logits]
        probs = torch.stack(self.probs) if self.probs else None
        self.logits, self.probs = [], []
        return torch.stack(sel), probs

    def remove(self):
        for h in self.handles:
            h.remove()


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def warmup(model, device, vocab: int, steps: int = 4):
    cache = DynamicCache()
    x = torch.zeros((1, 1), dtype=torch.long, device=device)
    for _ in range(steps):
        model(input_ids=x, past_key_values=cache, use_cache=True)
        x = (x + 1) % vocab
    _sync(device)


@torch.inference_mode()
def run_workload(model, prompts, w: WorkloadConfig, device, engine=None, reference: dict | None = None,
                 record_predictions: bool = False):
    """Returns (rows, trace). rows: one dict per decode step. trace: routing, hashes and,
    with record_predictions, the predictor's next-layer probabilities per step."""
    device = torch.device(device)
    top_k = model.config.num_experts_per_tok
    rec = RoutingRecorder(model, predictions=record_predictions)
    rows, hashes, routing, kept, pred = [], [], [], [], []
    step = 0
    try:
        for b, (domain, batch) in enumerate(schedule(prompts, w)):
            ids = torch.tensor(batch, device=device)
            cache = DynamicCache()
            for pos in range(ids.shape[1]):
                before = engine.counters.snapshot() if engine else None
                _sync(device)
                t_wall = time.time()  # epoch seconds: lines steps up with other processes' logs (traffic bursts)
                t0 = time.perf_counter()
                out = model(input_ids=ids[:, pos:pos + 1], past_key_values=cache, use_cache=True)
                _sync(device)
                dt = time.perf_counter() - t0

                logits = out.logits[:, -1, :].float().cpu()
                h = hashlib.sha256(logits.numpy().tobytes()).hexdigest()[:20]
                sel, probs = rec.pop(top_k)
                sel = sel.to(torch.uint8).cpu()  # (layers, batch, top_k)
                if probs is not None:
                    pred.append(probs.cpu())  # (layers - 1, batch, experts)
                hashes.append(h)
                routing.append(sel)
                if step < N_LOGITS_KEPT:
                    kept.append(logits)
                row = {"step": step, "batch": b, "domain": domain, "pos": pos,
                       "tokens": ids.shape[0], "latency_ms": dt * 1e3, "t_wall": t_wall}
                if engine:
                    after = engine.counters.snapshot()
                    row.update({k: after[k] - before[k] for k in after})
                    if engine.track_link:  # the engine's current link estimates, after this step
                        row["link_bw_gbps"] = engine.bw_est / 1e9 if engine.bw_est else None
                        row["window_ms"] = engine.win_est * 1e3 if engine.win_est else None
                if reference is not None:
                    row["logits_match"] = int(h == reference["hashes"][step])
                    row["routing_match"] = int(torch.equal(sel, reference["routing"][step]))
                    if step < N_LOGITS_KEPT:
                        row["max_abs_diff"] = (logits - reference["logits"][step]).abs().max().item()
                rows.append(row)
                step += 1
    finally:
        rec.remove()
    trace = {"hashes": hashes, "routing": torch.stack(routing),
             "logits": torch.stack(kept), "domains": [r["domain"] for r in rows],
             "batch": [r["batch"] for r in rows], "pos": [r["pos"] for r in rows]}
    if pred:
        trace["pred_probs"] = torch.stack(pred)  # (steps, layers - 1, batch, experts)
    return rows, trace


def summarize(rows: list[dict]) -> dict:
    lat = np.array([r["latency_ms"] for r in rows])
    s = {"steps": len(rows), "latency_ms_mean": float(lat.mean()), "latency_ms_p50": float(np.percentile(lat, 50)),
         "latency_ms_p95": float(np.percentile(lat, 95)), "latency_ms_p99": float(np.percentile(lat, 99)),
         "total_s": float(lat.sum() / 1e3)}
    if "accesses" in rows[0]:
        tot = {k: int(sum(r[k] for r in rows)) for k in COUNTER_TOTALS if k in rows[0]}
        s.update(tot)
        s["miss_rate"] = tot["misses"] / max(tot["accesses"], 1)
        s["prefetch_accuracy"] = tot["prefetch_used"] / tot["prefetch_issued"] if tot["prefetch_issued"] else None
        # decisions that copied nothing although a predicted expert was missing, for any reason
        s["prefetch_idle_share"] = (tot["prefetch_idle"] / tot["prefetch_decisions"]
                                    if tot.get("prefetch_decisions") else None)
        for d in dict.fromkeys(r["domain"] for r in rows):  # domains in stream order
            acc = sum(r["accesses"] for r in rows if r["domain"] == d)
            s[f"miss_rate_{d}"] = sum(r["misses"] for r in rows if r["domain"] == d) / max(acc, 1)
    if "logits_match" in rows[0]:
        s["steps_logits_match"] = int(sum(r["logits_match"] for r in rows))
        s["steps_routing_match"] = int(sum(r["routing_match"] for r in rows))
        s["exact_match"] = s["steps_logits_match"] == len(rows) and s["steps_routing_match"] == len(rows)
        diffs = [r["max_abs_diff"] for r in rows if "max_abs_diff" in r]
        s["max_abs_diff_first_steps"] = max(diffs) if diffs else None
    return s
