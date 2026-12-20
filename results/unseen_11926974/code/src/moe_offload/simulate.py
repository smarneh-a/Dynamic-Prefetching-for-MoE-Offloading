"""Offline replay of the offload engine's cache decisions on a routing trace.

``simulate`` follows OffloadEngine decision by decision: the same per-layer slots, victim
order, protection of the current layer's experts, prefetch candidates (top-budget by mean
predicted probability, then the gate; no candidate evicted for another) and counters. On
the trace of a run it therefore reproduces that run's counters; the tests check this
against the engine on CPU, and ``scripts/simulate_cache.py validate`` against GPU runs.

It adds one policy the engine cannot run: Belady (MIN), which evicts the cached expert
whose next use is farthest in the future. With at least as many slots as experts needed
per step this is the offline optimum for demand caching, so it bounds LRU and LFU.

Only cache contents and transfers are simulated, not time.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import asdict

import numpy as np

from moe_offload.config import OffloadConfig
from moe_offload.offload import Counters

POLICIES = ("lru", "lfu", "belady")
OLMOE_EXPERT_NUMEL = 3 * 1024 * 2048  # gate, up and down projections
ITEMSIZE = {"float16": 2, "bfloat16": 2, "float32": 4}


def needed_experts(routing: np.ndarray) -> list[list[list[int]]]:
    """(steps, layers, batch, k) -> per step and layer, the sorted distinct experts used
    (the order in which the engine visits them)."""
    steps, n_layers = routing.shape[:2]
    flat = routing.reshape(steps, n_layers, -1)
    return [[sorted(set(flat[s, l].tolist())) for l in range(n_layers)] for s in range(steps)]


def top_k(score: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, highest first, ties to the lower expert index.
    fp16 router logits often tie exactly; this rule reproduced torch.topk on the V100 in
    every validated run (and on the CPU in the tests), where relying on a library's own
    tie order did not."""
    return np.lexsort((np.arange(len(score)), -score))[:k]


def prefetch_candidates(cfg: OffloadConfig, routing: np.ndarray, n_experts: int,
                        pred_probs: np.ndarray | None = None) -> list[list[tuple[list[float], list[int], list[int]]]]:
    """Per step and layer l (all but the last), the top-`prefetch_budget` (scores, experts)
    the engine considers for layer l+1, highest first, before the gate, and every expert
    with a positive score (what the cache budget keeps). Same scores as
    OffloadEngine.predict / set_oracle, in float32."""
    steps, n_layers, batch, k = routing.shape
    flat = routing.reshape(steps, n_layers, batch * k)
    if not cfg.prefetch_oracle and pred_probs is None:
        raise ValueError("predictor prefetch needs the trace's pred_probs")
    out = []
    for s in range(steps):
        row = []
        for l in range(n_layers - 1):
            if cfg.prefetch_oracle:  # fraction of the step's tokens that select the expert
                score = np.bincount(flat[s, l + 1], minlength=n_experts).astype(np.float32) / np.float32(batch)
                smax = (score > 0).astype(np.float32)
            else:  # each token's top-k probabilities, averaged over the tokens
                probs = pred_probs[s, l]
                picked = np.zeros_like(probs)
                for t in range(probs.shape[0]):
                    i = top_k(probs[t], cfg.prefetch_topk)
                    picked[t, i] = probs[t, i]
                score = picked.sum(axis=0, dtype=np.float32) / np.float32(probs.shape[0])
                smax = picked.max(axis=0)
            top = top_k(score, cfg.prefetch_budget)
            row.append((score[top].tolist(), top.tolist(), np.flatnonzero(score > 0).tolist(), smax[top].tolist()))
        out.append(row)
    return out


class _Cache:
    __slots__ = ("expert_of", "slot_of", "last_use", "freq", "prefetched", "evicted_by_prefetch")

    def __init__(self, n_slots: int, n_experts: int):
        self.expert_of = [-1] * n_slots
        self.slot_of: dict[int, int] = {}
        self.last_use = [0] * n_slots
        self.freq = [0] * n_experts
        self.prefetched: set[int] = set()
        self.evicted_by_prefetch: set[int] = set()

    def load(self, slot: int, expert: int) -> None:
        old = self.expert_of[slot]
        if old >= 0:
            del self.slot_of[old]
        self.prefetched.discard(slot)
        self.expert_of[slot], self.slot_of[expert] = expert, slot


def simulate(routing: np.ndarray, cfg: OffloadConfig, *, n_experts: int, policy: str | None = None,
             pred_probs: np.ndarray | None = None, domains: np.ndarray | None = None,
             expert_bytes: int = OLMOE_EXPERT_NUMEL * 2, needed: list | None = None,
             candidates: list | None = None) -> dict:
    """Replay ``cfg`` (slots, policy, prefetch) on ``routing`` (steps, layers, batch, k).

    ``policy`` overrides ``cfg.policy`` and may be "belady" (demand only). ``needed`` and
    ``candidates`` can be passed in precomputed (needed_experts / prefetch_candidates) to
    reuse them across configurations. Returns the engine's counters plus miss rates:
    overall, per domain (if ``domains`` is given), per layer, and misses per step.
    """
    policy = policy or cfg.policy
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if policy == "belady" and cfg.prefetch_budget:
        raise ValueError("belady is a demand-only bound; use prefetch_budget=0")
    if cfg.prefetch_transfer_fraction:
        raise ValueError("transfer-budget decisions depend on measured timing and cannot be replayed")
    if policy != "belady":
        cfg.validate(n_experts)
    steps, n_layers = routing.shape[:2]
    n_slots = cfg.slots_per_layer
    needed = needed if needed is not None else needed_experts(routing)
    if cfg.prefetch_budget and candidates is None:
        candidates = prefetch_candidates(cfg, routing, n_experts, pred_probs)

    uses = None
    if policy == "belady":  # steps at which each (layer, expert) is needed
        uses = [[[] for _ in range(n_experts)] for _ in range(n_layers)]
        for s in range(steps):
            for l in range(n_layers):
                for e in needed[s][l]:
                    uses[l][e].append(s)

    caches = [_Cache(n_slots, n_experts) for _ in range(n_layers)]
    if cfg.preload:
        for c in caches:
            for e in range(n_experts):
                c.load(e, e)
    cnt = Counters()
    tick = 0
    layer_acc, layer_miss = [0] * n_layers, [0] * n_layers
    miss_step = np.zeros(steps, dtype=np.int64)

    def victim(c: _Cache, protected: set[int], l: int, s: int) -> int | None:
        best, best_key = None, None
        for slot in range(n_slots):
            ex = c.expert_of[slot]
            if ex < 0:
                return slot
            if ex in protected:
                continue
            if policy == "lru":
                key = (c.last_use[slot],)
            elif policy == "lfu":
                key = (c.freq[ex], c.last_use[slot])
            else:  # farthest next use first
                u = uses[l][ex]
                i = bisect_right(u, s)
                key = (-(u[i] if i < len(u) else math.inf),)
            if best_key is None or key < best_key:
                best, best_key = slot, key
        return best

    for s in range(steps):
        for l in range(n_layers):
            c, need = caches[l], needed[s][l]
            # --- OffloadEngine.run_layer ---
            need_set = set(need)
            for slot in c.prefetched:  # LayerCache.settle_prefetch
                if c.expert_of[slot] in need_set:
                    cnt.prefetch_used += 1
                else:
                    cnt.prefetch_wasted += 1
                    cnt.prefetch_wasted_bytes += expert_bytes
            cnt.prefetch_induced_misses += sum(1 for e in c.evicted_by_prefetch
                                               if e in need_set and e not in c.slot_of)
            c.prefetched.clear()
            c.evicted_by_prefetch.clear()
            hits = [e for e in need if e in c.slot_of]
            pending = [e for e in need if e not in c.slot_of]
            cnt.accesses += len(need)
            cnt.hits += len(hits)
            cnt.misses += len(pending)
            cnt.demand_bytes += len(pending) * expert_bytes
            layer_acc[l] += len(need)
            layer_miss[l] += len(pending)
            miss_step[s] += len(pending)
            for e in need:
                c.freq[e] += 1
            protected = set(need)
            order = hits + pending  # fixed before any copy, as in the engine

            def issue_copies():
                while pending:
                    slot = victim(c, protected, l, s)
                    if slot is None:
                        return
                    c.load(slot, pending.pop(0))

            issue_copies()
            for e in order:
                if e in pending:
                    issue_copies()
                    assert e not in pending, "no evictable slot"
                tick += 1  # LayerCache.compute
                c.last_use[c.slot_of[e]] = tick
                protected.discard(e)
                if pending:
                    issue_copies()
            # --- OffloadEngine.decide: gate, cache budget, prefetch into the next layer ---
            if cfg.prefetch_budget and l + 1 < n_layers:
                vals, top, positive, smax = candidates[s][l]
                cnt.prefetch_decisions += 1
                nc = caches[l + 1]
                predicted = [e for v, e in zip(vals, top) if v > 0]
                gate = smax if cfg.prefetch_gate_max else vals
                experts = [e for v, g, e in zip(vals, gate, top) if v > 0 and g >= cfg.prefetch_min_score]
                chosen = set(experts)
                cnt.prefetch_gate_cut += sum(1 for e in predicted if e not in chosen and e not in nc.slot_of)
                protected_pf = set(experts) | (set(positive) if cfg.prefetch_cache_guard else set())
                issued = cnt.prefetch_issued
                for i, e in enumerate(experts):
                    if e in nc.slot_of:
                        continue
                    slot = victim(nc, protected_pf, l + 1, s)
                    if slot is None:
                        cnt.prefetch_cache_cut += sum(1 for x in experts[i:] if x not in nc.slot_of)
                        break
                    if nc.expert_of[slot] >= 0:
                        nc.evicted_by_prefetch.add(nc.expert_of[slot])
                    nc.load(slot, e)
                    nc.prefetched.add(slot)
                    tick += 1
                    nc.last_use[slot] = tick
                    cnt.prefetch_issued += 1
                    cnt.prefetch_bytes += expert_bytes
                if cnt.prefetch_issued == issued and any(e not in nc.slot_of for e in predicted):
                    cnt.prefetch_idle += 1

    out = asdict(cnt)
    out["miss_rate"] = cnt.misses / max(cnt.accesses, 1)
    out["prefetch_accuracy"] = cnt.prefetch_used / cnt.prefetch_issued if cnt.prefetch_issued else None
    if domains is not None:
        per_step_acc = np.array([sum(len(x) for x in needed[s]) for s in range(steps)])
        for d in sorted(set(domains.tolist())):
            sel = domains == d
            out[f"miss_rate_{d}"] = int(miss_step[sel].sum()) / max(int(per_step_acc[sel].sum()), 1)
    out["miss_rate_per_layer"] = [m / max(a, 1) for m, a in zip(layer_miss, layer_acc)]
    out["misses_per_step"] = miss_step
    return out
