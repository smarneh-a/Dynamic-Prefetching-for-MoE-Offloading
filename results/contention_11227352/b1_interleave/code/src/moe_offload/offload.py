"""Exact expert offloading for OLMoE (transformers 4.57.x, one nn.Module per expert).

Expert weights live in host memory (pinned on CUDA). Each MoE layer owns a fixed number
of GPU slots. A selected expert that is not in a slot is copied in on demand, evicting
another expert chosen by the policy (LRU or LFU). Optionally, experts predicted for the
next layer are prefetched while the current layer computes.

Exactness: routing, expert math and the order in which expert outputs are summed are the
same as ``OlmoeSparseMoeBlock.forward``, so outputs are bit-identical to the resident
model on the same device and dtype. Experts may be *computed* in a different order
(cached experts first, so copies overlap with compute), but each expert's output is
independent of the others, and the outputs are accumulated in ascending expert order
exactly as in the original loop.

Streams (CUDA only): copies run on a dedicated copy stream. Per slot, a "ready" event
(recorded after the copy) gates compute, and a "free" event (recorded after the last
compute that read the slot) gates the next copy into it.

Prefetch: each expert of the next layer is scored by its mean predicted probability over
the batch's tokens (the next layer's router applied to this layer's MoE input), so a gate
threshold means the same at every batch size. A prefetch never evicts another candidate.
With ``prefetch_oracle`` the scores come from the true routing instead (``set_oracle``):
the upper bound for any predictor. With ``preload``, every expert is copied in before
the run (the no-copy baseline).

Transfer budget (``prefetch_transfer_fraction`` > 0): before prefetching for layer l+1, the
engine estimates how many experts the PCIe link can still carry before layer l+1 needs it:
fraction x (measured time between consecutive MoE layers) x (measured copy bandwidth),
minus the bytes of copies still queued, divided by the expert size. Bandwidth comes from
CUDA events around the engine's own copies, so competing traffic on the link lowers it.
Prefetch abstains when nothing fits. Routing is never touched, so outputs stay exact.
"""
from __future__ import annotations

import collections
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from moe_offload.config import OffloadConfig

LINK_EMA = 0.3  # weight of the newest sample in the window and bandwidth moving averages


@dataclass
class Counters:
    accesses: int = 0         # (layer, expert) uses
    hits: int = 0             # expert already in a slot (including prefetched ones)
    misses: int = 0           # expert copied on demand
    demand_bytes: int = 0
    prefetch_issued: int = 0
    prefetch_bytes: int = 0
    prefetch_used: int = 0    # prefetched expert selected at the layer it was fetched for
    prefetch_wasted: int = 0  # prefetched expert not selected there
    prefetch_wasted_bytes: int = 0
    prefetch_induced_misses: int = 0  # demand misses on experts that this prefetch evicted
    prefetch_abstained: int = 0       # layer decisions where the transfer budget allowed no copy
    prefetch_budget_cut: int = 0      # candidate copies dropped by the transfer budget

    def snapshot(self) -> dict:
        return asdict(self)


class LayerCache:
    """GPU slots for one MoE layer, plus the bookkeeping the eviction policies need."""

    def __init__(self, engine: "OffloadEngine", layer: int, n_slots: int):
        self.engine, self.layer, self.n_slots = engine, layer, n_slots
        e = engine
        self.slots = torch.empty((n_slots, 3, e.numel), dtype=e.dtype, device=e.device)
        self.expert_of = [-1] * n_slots
        self.slot_of: dict[int, int] = {}
        self.last_use = [0] * n_slots
        self.freq = [0] * e.n_experts       # accesses over the whole run (LFU)
        self.prefetched: set[int] = set()  # slots filled by prefetch, not yet checked
        self.evicted_by_prefetch: set[int] = set()  # experts those prefetches evicted
        if e.cuda:
            self.ready = [torch.cuda.Event() for _ in range(n_slots)]
            self.free = [torch.cuda.Event() for _ in range(n_slots)]

    def victim(self, protected: set[int]) -> int | None:
        """Empty slot if any, else the policy's choice among unprotected experts."""
        best, best_key = None, None
        lfu = self.engine.cfg.policy == "lfu"
        for s in range(self.n_slots):
            ex = self.expert_of[s]
            if ex < 0:
                return s
            if ex in protected:
                continue
            key = (self.freq[ex], self.last_use[s]) if lfu else (self.last_use[s],)
            if best_key is None or key < best_key:
                best, best_key = s, key
        return best

    def load(self, s: int, expert: int) -> None:
        old = self.expert_of[s]
        if old >= 0:
            del self.slot_of[old]
        self.prefetched.discard(s)
        self.expert_of[s], self.slot_of[expert] = expert, s
        src = self.engine.host[self.layer, expert]
        e = self.engine
        if e.cuda:
            cs = e.copy_stream
            with torch.cuda.stream(cs):
                cs.wait_event(self.free[s])  # no-op if never recorded
                if e.track_link:  # time the transfer itself (after any wait), for the bandwidth estimate
                    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t0.record(cs)
                self.slots[s].copy_(src, non_blocking=True)
                self.ready[s].record(cs)
                if e.track_link:
                    t1.record(cs)
                    e.inflight.append((t0, t1, e.expert_bytes))
        else:
            self.slots[s].copy_(src)

    def compute(self, expert: int, x: torch.Tensor, act) -> torch.Tensor:
        """Same ops as OlmoeMLP.forward, with the weights read from the expert's slot."""
        s = self.slot_of[expert]
        e = self.engine
        if e.cuda:
            torch.cuda.current_stream().wait_event(self.ready[s])
        w = self.slots[s]
        gate_w = w[0].view(e.inter, e.hidden)
        up_w = w[1].view(e.inter, e.hidden)
        down_w = w[2].view(e.hidden, e.inter)
        out = F.linear(act(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)
        if e.cuda:
            self.free[s].record(torch.cuda.current_stream())
        e.tick += 1
        self.last_use[s] = e.tick
        return out

    def settle_prefetch(self, needed: set[int]) -> None:
        """Score the prefetches made for this layer access, then clear them."""
        c, nbytes = self.engine.counters, self.engine.expert_bytes
        for s in self.prefetched:
            if self.expert_of[s] in needed:
                c.prefetch_used += 1
            else:
                c.prefetch_wasted += 1
                c.prefetch_wasted_bytes += nbytes
        # needed now but evicted by the prefetch: a demand miss the prefetch caused
        c.prefetch_induced_misses += sum(1 for e in self.evicted_by_prefetch
                                         if e in needed and e not in self.slot_of)
        self.prefetched.clear()
        self.evicted_by_prefetch.clear()


class OffloadedMoeBlock(nn.Module):
    """Drop-in replacement for OlmoeSparseMoeBlock whose experts live in the engine."""

    def __init__(self, orig: nn.Module, engine: "OffloadEngine", layer: int):
        super().__init__()
        self.gate = orig.gate
        self.num_experts = orig.num_experts
        self.top_k = orig.top_k
        self.norm_topk_prob = orig.norm_topk_prob
        self.act_fn = orig.experts[0].act_fn
        self.layer = layer
        object.__setattr__(self, "engine", engine)  # not a submodule

    def forward(self, hidden_states: torch.Tensor):
        if self.layer == 0:
            self.engine.step += 1  # a new forward pass (one decode step)
        if self.engine.measuring:  # off by default, so default runs take the plain code path
            self.engine.mark_layer(self.layer)
        # --- routing: identical to OlmoeSparseMoeBlock.forward ---
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits = self.gate(hidden_states)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)
        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )
        expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

        # Rows of expert_mask.nonzero() are (expert, k-slot, token) in row-major order, so
        # each expert's rows equal torch.where(expert_mask[expert]) in the original loop.
        nz = expert_mask.nonzero()  # waits for the GPU (data-dependent output size)
        counts = torch.bincount(nz[:, 0], minlength=self.num_experts)
        score = self.engine.predict(self.layer, hidden_states)  # GPU tensor or None
        if score is None:
            counts, candidates = counts.tolist(), []
        else:
            # The counts and the top-scored experts reach the host in one transfer (one
            # wait). float32 holds these integers exactly.
            vals, top = score.topk(self.engine.cfg.prefetch_budget)  # highest score first
            packed = torch.cat([counts.to(vals.dtype), top.to(vals.dtype), vals]).tolist()
            n, b = self.num_experts, top.numel()
            counts = [int(x) for x in packed[:n]]
            candidates = self.engine.candidates(packed[n + b:], [int(x) for x in packed[n:n + b]])
        groups = torch.split(nz, counts)

        # --- expert computation through the cache ---
        needed = [e for e in range(self.num_experts) if counts[e]]
        outputs = self.engine.run_layer(self.layer, needed, lambda e: self._expert_input(
            e, groups[e], hidden_states, routing_weights, hidden_dim), self.act_fn)
        if candidates:
            # issued after this layer's demand copies, so the allowance counts them as queued
            limit = self.engine.transfer_allowance() if self.engine.cfg.prefetch_transfer_fraction else None
            self.engine.prefetch(self.layer + 1, candidates, max_copies=limit)

        # --- accumulate in ascending expert order, as in the original loop ---
        for e in needed:
            top_x = groups[e][:, 2]
            final_hidden_states.index_add_(0, top_x, outputs[e].to(hidden_states.dtype))
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits

    @staticmethod
    def _expert_input(e, rows, hidden_states, routing_weights, hidden_dim):
        idx, top_x = rows[:, 1], rows[:, 2]
        current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
        return current_state, routing_weights[top_x, idx, None]


class OffloadEngine:
    """Moves every OLMoE expert to host memory and serves them through per-layer caches."""

    def __init__(self, model: nn.Module, cfg: OffloadConfig, device: str | torch.device):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        layers = model.model.layers
        first = layers[0].mlp
        self.n_layers = len(layers)
        self.n_experts = first.num_experts
        self.top_k = first.top_k
        ex = first.experts[0]
        self.inter, self.hidden = ex.gate_proj.weight.shape
        self.dtype = ex.gate_proj.weight.dtype
        self.numel = self.inter * self.hidden
        self.expert_bytes = 3 * self.numel * self.dtype.itemsize

        # Host store: (layer, expert, [gate, up, down], numel), pinned for async copies.
        self.host = torch.empty((self.n_layers, self.n_experts, 3, self.numel),
                                dtype=self.dtype, pin_memory=self.cuda)
        self.blocks: list[OffloadedMoeBlock] = []
        with torch.no_grad():
            for l, layer in enumerate(layers):
                for e, mlp in enumerate(layer.mlp.experts):
                    self.host[l, e, 0].copy_(mlp.gate_proj.weight.reshape(-1))
                    self.host[l, e, 1].copy_(mlp.up_proj.weight.reshape(-1))
                    self.host[l, e, 2].copy_(mlp.down_proj.weight.reshape(-1))
                block = OffloadedMoeBlock(layer.mlp, self, l)
                layer.mlp = block  # drops the module's experts
                self.blocks.append(block)
        model.to(self.device)  # attention, norms, embeddings, routers
        self.copy_stream = torch.cuda.Stream(self.device) if self.cuda else None
        self.caches: list[LayerCache] = []
        self.oracle: torch.Tensor | None = None  # (steps, layers, experts), see set_oracle
        # link measurement (see the module docstring)
        self.track_link_always = False  # time copies in every config (run_offload --track-link)
        self.track_link = False         # timing copies now: always, or for transfer-budget configs
        self.measuring = False          # timing MoE layers now: when tracking or for transfer-budget configs
        self.link_bw_prior = 12.3e9     # bytes/s used until the first copy has been timed
        self.link_probe = None          # tests: callable returning (window_s, bytes_per_s, pending_bytes)
        self.inflight: collections.deque = collections.deque()  # (start event, end event, bytes)
        self.bw_est: float | None = None   # bytes/s, moving average over timed copies
        self.win_est: float | None = None  # seconds between consecutive MoE layers, moving average
        self.bw_samples: list[float] = []
        self.win_samples: list[float] = []
        self.decisions: list[tuple] = []   # (window_s, bytes_per_s, pending_bytes, allowed) per decision
        self._last_t: float | None = None
        self._last_layer: int | None = None
        self.configure(cfg)

    def set_oracle(self, routing: torch.Tensor) -> None:
        """Give oracle prefetch the true routing of the workload, (steps, layers, batch,
        top_k) as saved in the resident reference. An expert's oracle score is the
        fraction of the step's tokens that select it. Kept on the GPU so that reading
        it adds no host transfer."""
        steps, n_layers, batch, k = routing.shape
        if n_layers != self.n_layers:
            raise ValueError(f"routing has {n_layers} layers, the model {self.n_layers}")
        idx = routing.long().reshape(steps, n_layers, batch * k)
        counts = torch.zeros(steps, n_layers, self.n_experts).scatter_add_(2, idx, torch.ones(idx.shape))
        self.oracle = (counts / batch).to(self.device)

    # --- setup ---
    def configure(self, cfg: OffloadConfig) -> None:
        """(Re)build the caches for a new config; all slots start empty."""
        cfg.validate(self.n_experts)
        self.synchronize()
        self.cfg = cfg
        self.track_link = self.cuda and (self.track_link_always or cfg.prefetch_transfer_fraction > 0)
        self.measuring = self.track_link or cfg.prefetch_transfer_fraction > 0
        self.inflight.clear()
        self.bw_est = self.win_est = None  # each config measures the link afresh (from its warm-up on)
        self.caches = []  # free old slots before allocating new ones
        if self.cuda:
            torch.cuda.empty_cache()
        self.caches = [LayerCache(self, l, cfg.slots_per_layer) for l in range(self.n_layers)]
        self.reset()

    def reset(self) -> None:
        """Empty every slot and zero the counters (cache memory is kept). With
        ``cfg.preload``, every expert is then copied in, outside the counters."""
        self.synchronize()
        for c in self.caches:
            c.expert_of = [-1] * c.n_slots
            c.slot_of.clear()
            c.last_use = [0] * c.n_slots
            c.freq = [0] * self.n_experts
            c.prefetched.clear()
            c.evicted_by_prefetch.clear()
        self.tick = 0
        self.step = 0  # forward passes since the reset; indexes the oracle routing
        if self.cfg.preload:  # validate() ensured one slot per expert
            for c in self.caches:
                for e in range(self.n_experts):
                    c.load(e, e)
            self.synchronize()
        # the link estimates carry over (they describe the link, not the cache); the
        # per-run samples start empty
        if self.track_link:
            self._drain()
        self.inflight.clear()
        self.bw_samples, self.win_samples, self.decisions = [], [], []
        self._last_layer = None
        self.counters = Counters()

    def synchronize(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)

    # --- link measurement and the transfer budget ---
    def mark_layer(self, layer: int) -> None:
        """Called on entry to every MoE block: measures the time between consecutive MoE
        layers (the window a prefetch for the next layer has) and folds finished copies
        into the bandwidth estimate."""
        now = time.perf_counter()
        if self._last_layer is not None and layer == self._last_layer + 1:
            w = now - self._last_t
            self.win_est = w if self.win_est is None else (1 - LINK_EMA) * self.win_est + LINK_EMA * w
            self.win_samples.append(w)
        self._last_t, self._last_layer = now, layer
        if self.track_link:
            self._drain()

    def _drain(self) -> int:
        """Fold finished copies into the bandwidth estimate; return the bytes still queued.
        The copy stream runs in order, so the first unfinished copy ends the scan."""
        while self.inflight and self.inflight[0][1].query():
            t0, t1, nbytes = self.inflight.popleft()
            ms = t0.elapsed_time(t1)
            if ms > 0:
                bw = nbytes / (ms / 1e3)
                self.bw_est = bw if self.bw_est is None else (1 - LINK_EMA) * self.bw_est + LINK_EMA * bw
                self.bw_samples.append(bw)
        return sum(n for _, _, n in self.inflight)

    def transfer_allowance(self) -> int:
        """Prefetch copies the link can carry before the next layer needs it, in experts:
        (fraction x window x bandwidth - bytes still queued) / expert size, capped by the
        prefetch budget. 0 means abstain."""
        if self.link_probe is not None:
            window, bw, pending = self.link_probe()
        else:
            pending = self._drain() if self.track_link else 0
            window, bw = self.win_est, self.bw_est or self.link_bw_prior
        if window is None:  # no layer interval measured yet: no basis to hold back
            allowed = self.cfg.prefetch_budget
        else:
            room = self.cfg.prefetch_transfer_fraction * window * bw - pending
            allowed = max(0, min(self.cfg.prefetch_budget, int(room // self.expert_bytes)))
        self.decisions.append((window, bw, pending, allowed))
        return allowed

    def link_stats(self) -> dict:
        """Per-run summary: bandwidth of the timed copies, window between MoE layers, and
        the transfer-budget decisions."""
        self.synchronize()
        if self.track_link:
            self._drain()

        def q(xs, p):
            xs = sorted(xs)
            return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else None

        bw = [b / 1e9 for b in self.bw_samples]
        win = [w * 1e3 for w in self.win_samples]
        allowed = [d[3] for d in self.decisions]
        return {"copies_timed": len(bw), "bw_gbps_p10": q(bw, 10), "bw_gbps_p50": q(bw, 50),
                "bw_gbps_p90": q(bw, 90), "window_ms_p50": q(win, 50), "window_ms_mean": sum(win) / len(win) if win else None,
                "decisions": len(allowed), "allowed_mean": sum(allowed) / len(allowed) if allowed else None,
                "abstain_share": sum(1 for a in allowed if a == 0) / len(allowed) if allowed else None}

    @property
    def gpu_cache_bytes(self) -> int:
        return self.n_layers * self.cfg.slots_per_layer * self.expert_bytes

    # --- per-layer work ---
    def run_layer(self, layer: int, needed: list[int], expert_input, act) -> dict[int, torch.Tensor]:
        cache, c = self.caches[layer], self.counters
        needed_set = set(needed)
        cache.settle_prefetch(needed_set)
        hits = [e for e in needed if e in cache.slot_of]
        pending = [e for e in needed if e not in cache.slot_of]
        c.accesses += len(needed)
        c.hits += len(hits)
        c.misses += len(pending)
        c.demand_bytes += len(pending) * self.expert_bytes
        for e in needed:
            cache.freq[e] += 1
        # Cached experts compute first so the misses' copies overlap with them. An expert
        # that is still needed in this layer is never evicted.
        protected = set(needed)
        order = hits + pending

        def issue_copies():
            while pending:
                s = cache.victim(protected)
                if s is None:
                    return
                cache.load(s, pending.pop(0))

        issue_copies()
        outputs = {}
        for e in order:
            if e in pending:  # a slot frees up once an earlier expert has computed
                issue_copies()
                assert e not in pending, "no evictable slot"  # impossible with >= 1 slot
            x, w = expert_input(e)
            outputs[e] = cache.compute(e, x, act) * w
            protected.discard(e)
            if pending:
                issue_copies()
        return outputs

    # --- prefetch ---
    def predict(self, layer: int, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Per-expert score for the next layer: its router applied to this layer's MoE
        input, giving each expert's predicted probability averaged over the tokens (0 for
        a token that does not have it in its predicted top-k). Scores lie in [0, 1] at
        every batch size, so a gate threshold means the same for every batch."""
        if not self.cfg.prefetch_budget or layer + 1 >= self.n_layers:
            return None
        if self.cfg.prefetch_oracle:
            if self.oracle is None:
                raise RuntimeError("prefetch_oracle needs engine.set_oracle(routing) first")
            if self.step > len(self.oracle):
                raise RuntimeError(f"oracle routing has {len(self.oracle)} steps; this is step {self.step}")
            return self.oracle[self.step - 1, layer + 1]
        nxt = self.blocks[layer + 1].gate
        probs = F.softmax(nxt(hidden_states), dim=1, dtype=torch.float)
        v, i = probs.topk(self.cfg.prefetch_topk, dim=-1)
        # one_hot and a sum, not index_add_: the deterministic CUDA index_add_ is slow
        picked = F.one_hot(i, self.n_experts).to(v.dtype)  # (tokens, top-k, experts)
        return (picked * v.unsqueeze(-1)).sum(dim=(0, 1)) / probs.shape[0]

    def candidates(self, scores: list[float], experts: list[int]) -> list[int]:
        """Experts to prefetch, from the top-`prefetch_budget` predictions (highest score
        first): stop at the first one below the gate threshold or with no predicted use."""
        out = []
        for v, e in zip(scores, experts):
            if v <= 0 or v < self.cfg.prefetch_min_score:
                break
            out.append(e)
        return out

    def prefetch(self, layer: int, experts: list[int], max_copies: int | None = None) -> None:
        """Queued after this layer's demand copies, so it never delays them (the next
        layer's demand copies do queue behind it). A candidate that is already cached
        is kept: no candidate is evicted to make room for another. ``max_copies`` is the
        transfer budget: candidates are taken most confident first, and those beyond it
        are dropped (counted as budget cuts; an abstention if none was copied)."""
        cache, c = self.caches[layer], self.counters
        protected = set(experts)
        copies = 0
        for i, e in enumerate(experts):
            if e in cache.slot_of:
                continue
            if max_copies is not None and copies >= max_copies:
                c.prefetch_budget_cut += sum(1 for x in experts[i:] if x not in cache.slot_of)
                if copies == 0:
                    c.prefetch_abstained += 1
                break
            s = cache.victim(protected)
            if s is None:
                break
            if cache.expert_of[s] >= 0:
                cache.evicted_by_prefetch.add(cache.expert_of[s])
            cache.load(s, e)
            cache.prefetched.add(s)
            self.tick += 1
            cache.last_use[s] = self.tick
            copies += 1
            c.prefetch_issued += 1
            c.prefetch_bytes += self.expert_bytes
