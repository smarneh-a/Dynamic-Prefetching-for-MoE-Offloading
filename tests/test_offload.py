"""Exactness and accounting tests for the offload engine on a tiny random OLMoE (CPU).

The offloaded model must give bit-identical logits and identical routing to the resident
model, for every cache size, policy and prefetch setting.
"""
import copy

import numpy as np
import pytest
import torch
from transformers import OlmoeConfig, OlmoeForCausalLM

from moe_offload.config import OffloadConfig, WorkloadConfig
from moe_offload.offload import OffloadEngine
from moe_offload.runner import run_workload, summarize
from moe_offload.simulate import simulate

# top_k must be >= 3: with two addends per token, float addition is commutative, so a
# wrong accumulation order would go unnoticed (checked by deliberately reversing it).
N_EXPERTS, TOP_K, N_LAYERS, VOCAB = 8, 3, 3, 128


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = OlmoeConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=32, num_hidden_layers=N_LAYERS,
                      num_attention_heads=4, num_key_value_heads=4, num_experts=N_EXPERTS,
                      num_experts_per_tok=TOP_K, max_position_embeddings=64, pad_token_id=0)
    return OlmoeForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def prompts():
    g = torch.Generator().manual_seed(1)
    return {d: torch.randint(1, VOCAB, (4, 12), generator=g).tolist() for d in ("wikitext", "fineweb")}


WORKLOAD = WorkloadConfig(batch_size=2, n_prompts=4, n_tokens=12, order="interleave")


@pytest.fixture(scope="module")
def reference(model, prompts):
    _, trace = run_workload(model, prompts, WORKLOAD, "cpu")
    return trace


def offloaded(model, cfg):
    m = copy.deepcopy(model)
    return m, OffloadEngine(m, cfg, "cpu")


CONFIGS = [
    OffloadConfig(slots_per_layer=1, policy="lru"),          # fewer slots than top_k: constant eviction
    OffloadConfig(slots_per_layer=TOP_K, policy="lru"),
    OffloadConfig(slots_per_layer=3, policy="lfu"),
    OffloadConfig(slots_per_layer=N_EXPERTS, policy="lru"),  # everything fits
    OffloadConfig(slots_per_layer=4, policy="lru", prefetch_budget=2),
    OffloadConfig(slots_per_layer=4, policy="lfu", prefetch_budget=4, prefetch_topk=4),
    # mean scores here are ~0.07 (one of the 2 tokens predicts the expert) or ~0.14 (both)
    OffloadConfig(slots_per_layer=4, policy="lru", prefetch_budget=3, prefetch_topk=TOP_K, prefetch_min_score=0.1),
    OffloadConfig(slots_per_layer=N_EXPERTS, preload=True),  # no-copy baseline
    # cache budget: with 2 tokens x top-3 of 8 experts most cached experts are predicted
    OffloadConfig(slots_per_layer=4, policy="lru", prefetch_budget=3, prefetch_cache_guard=True),
    OffloadConfig(slots_per_layer=6, policy="lfu", prefetch_budget=3, prefetch_topk=TOP_K, prefetch_min_score=0.1,
                  prefetch_cache_guard=True),
    # max gate: highest per-token score against the threshold (mean ~0.07 or ~0.14, max ~0.14-0.3)
    OffloadConfig(slots_per_layer=4, policy="lru", prefetch_budget=3, prefetch_topk=TOP_K, prefetch_min_score=0.2,
                  prefetch_gate_max=True),
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.name)
def test_offload_is_bit_identical(model, prompts, reference, cfg):
    m, engine = offloaded(model, cfg)
    rows, trace = run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)
    s = summarize(rows)
    assert s["exact_match"], s
    assert s["max_abs_diff_first_steps"] == 0.0
    assert torch.equal(trace["routing"], reference["routing"])


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.name)
def test_counters_are_consistent(model, prompts, cfg):
    m, engine = offloaded(model, cfg)
    rows, _ = run_workload(m, prompts, WORKLOAD, "cpu", engine=engine)
    s = summarize(rows)
    assert s["hits"] + s["misses"] == s["accesses"]
    # every prefetch is scored at the layer access that follows it in the same step
    assert s["prefetch_used"] + s["prefetch_wasted"] == s["prefetch_issued"]
    assert s["demand_bytes"] == s["misses"] * engine.expert_bytes
    assert 0 <= s["prefetch_induced_misses"] <= s["misses"]
    if not cfg.prefetch_budget:
        assert s["prefetch_issued"] == 0 == s["prefetch_induced_misses"] == s["prefetch_decisions"]
    else:  # one decision per layer but the last, per step
        assert s["prefetch_decisions"] == len(rows) * (N_LAYERS - 1)
        assert 0 <= s["prefetch_idle"] <= s["prefetch_decisions"]
    if not cfg.prefetch_cache_guard:
        assert s["prefetch_cache_cut"] == 0
    if not cfg.prefetch_min_score:
        assert s["prefetch_gate_cut"] == 0


def test_all_experts_fit_only_compulsory_misses(model, prompts):
    m, engine = offloaded(model, OffloadConfig(slots_per_layer=N_EXPERTS))
    rows, trace = run_workload(m, prompts, WORKLOAD, "cpu", engine=engine)
    used = {(l, int(e)) for step in trace["routing"] for l in range(N_LAYERS) for e in step[l].flatten()}
    assert summarize(rows)["misses"] == len(used)


def test_full_sequence_forward_matches(model, prompts):
    """Prefill-style forward (many tokens per layer, no KV cache) is exact too."""
    ids = torch.tensor(prompts["wikitext"])
    with torch.inference_mode():
        ref = model(input_ids=ids, use_cache=False).logits
        m, _ = offloaded(model, OffloadConfig(slots_per_layer=3, prefetch_budget=2))
        out = m(input_ids=ids, use_cache=False).logits
    assert torch.equal(ref, out)


def test_reconfigure_reuses_loaded_model(model, prompts, reference):
    m, engine = offloaded(model, OffloadConfig(slots_per_layer=2))
    for cfg in (OffloadConfig(slots_per_layer=5, policy="lfu"), OffloadConfig(slots_per_layer=1)):
        engine.configure(cfg)
        rows, _ = run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)
        assert summarize(rows)["exact_match"]


def test_preload_has_no_misses(model, prompts):
    m, engine = offloaded(model, OffloadConfig(slots_per_layer=N_EXPERTS, preload=True))
    s = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine)[0])
    assert s["misses"] == 0 == s["demand_bytes"] and s["hits"] == s["accesses"] > 0
    engine.reset()  # loads every expert again, outside the counters
    assert all(len(c.slot_of) == N_EXPERTS for c in engine.caches) and engine.counters.accesses == 0


def test_prefetch_keeps_cached_candidates(model):
    """Fetching a new candidate must not evict a candidate that is already cached (it was
    then copied straight back in). A needed expert that the prefetch evicted counts as a
    prefetch-induced miss."""
    _, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=2))
    cache = engine.caches[1]
    for s, e in enumerate((0, 1, 2, 3)):
        cache.load(s, e)
    cache.last_use = [2, 1, 3, 4]  # expert 1 is the least recently used
    engine.prefetch(1, [5, 1])     # 5 is new, 1 is already cached
    assert engine.counters.prefetch_issued == 1  # was 2: 1 evicted for 5, then fetched again
    assert set(cache.slot_of) == {1, 2, 3, 5}    # 0 was the LRU among the non-candidates
    cache.settle_prefetch({0, 5})
    c = engine.counters
    assert (c.prefetch_used, c.prefetch_wasted, c.prefetch_induced_misses) == (1, 0, 1)


def test_prediction_score_is_a_mean_over_tokens(model):
    """Scores are the old summed scores divided by the token count: in [0, 1], and the
    same when every token is repeated, so one gate threshold fits every batch size."""
    _, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=2, prefetch_topk=TOP_K))
    h = torch.randn(5, 64, generator=torch.Generator().manual_seed(2))
    with torch.inference_mode():
        score = engine.predict(0, h)
        repeated = engine.predict(0, torch.cat([h, h]))
        v, i = torch.softmax(engine.blocks[1].gate(h), dim=1, dtype=torch.float).topk(TOP_K, dim=-1)
        summed = torch.zeros(N_EXPERTS).index_add_(0, i.flatten(), v.flatten())
    assert torch.allclose(score, summed / h.shape[0], rtol=0, atol=1e-6)
    assert torch.allclose(score, repeated, rtol=0, atol=1e-6)
    assert 0 <= score.min() and score.max() <= 1
    assert engine.predict(N_LAYERS - 1, h) is None  # no next layer


def test_trace_predictions_are_the_engine_scores(model, prompts, reference):
    """Recording the predictor's probabilities changes nothing in the run, and they are
    bit-identical from the resident model and from the engine, so a simulator replaying
    the trace sees exactly what the engine saw."""
    rows, trace = run_workload(model, prompts, WORKLOAD, "cpu", reference=reference, record_predictions=True)
    assert summarize(rows)["exact_match"]
    probs = trace["pred_probs"]
    assert probs.shape == (len(rows), N_LAYERS - 1, WORKLOAD.batch_size, N_EXPERTS)
    assert torch.allclose(probs.sum(-1), torch.ones(()), atol=1e-5)
    m, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=2, prefetch_topk=TOP_K))
    _, engine_trace = run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, record_predictions=True)
    assert torch.equal(engine_trace["pred_probs"], probs)
    assert "pred_probs" not in run_workload(model, prompts, WORKLOAD, "cpu")[1]


def test_oracle_prefetch_is_exact_and_never_wasted(model, prompts, reference):
    """Oracle prefetch fetches only experts the next layer really uses: nothing wasted."""
    s = {}
    for budget, oracle in ((0, False), (3, True)):
        m, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=budget, prefetch_oracle=oracle))
        if oracle:
            engine.set_oracle(reference["routing"])
        s[oracle] = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)[0])
        assert s[oracle]["exact_match"]
    o = s[True]
    assert o["prefetch_issued"] > 0 and o["prefetch_wasted"] == 0 and o["prefetch_used"] == o["prefetch_issued"]
    assert o["miss_rate"] < s[False]["miss_rate"]


def test_oracle_without_routing_fails_clearly(model, prompts):
    m, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_oracle=True))
    with pytest.raises(RuntimeError, match="set_oracle"):
        run_workload(m, prompts, WORKLOAD, "cpu", engine=engine)


def test_prefetch_gate_filters_candidates(model, prompts):
    issued = []
    for gate in (0.0, 0.1, 1.1):  # scores are at most 1
        m, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_topk=TOP_K,
                                                   prefetch_min_score=gate))
        rows, _ = run_workload(m, prompts, WORKLOAD, "cpu", engine=engine)
        issued.append(summarize(rows)["prefetch_issued"])
    assert issued[0] > issued[1] > 0 == issued[2]


def test_prefetch_reduces_misses(model, prompts):
    rates = []
    for budget in (0, 3):
        m, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=budget))
        rows, _ = run_workload(m, prompts, WORKLOAD, "cpu", engine=engine)
        rates.append(summarize(rows)["miss_rate"])
    assert rates[1] < rates[0]


# --- the cache simulator replays the engine exactly ---

COUNTER_FIELDS = ("accesses", "hits", "misses", "demand_bytes", "prefetch_issued", "prefetch_bytes",
                  "prefetch_used", "prefetch_wasted", "prefetch_wasted_bytes", "prefetch_induced_misses",
                  "prefetch_decisions", "prefetch_gate_cut", "prefetch_cache_cut", "prefetch_idle")
SIM_CONFIGS = CONFIGS + [
    OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_oracle=True),
    OffloadConfig(slots_per_layer=3, policy="lfu", prefetch_budget=2, prefetch_topk=TOP_K, prefetch_min_score=0.1),
    OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_oracle=True, prefetch_cache_guard=True),
    OffloadConfig(slots_per_layer=N_EXPERTS, prefetch_budget=3, prefetch_cache_guard=True),  # empty slots only
    OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_oracle=True, prefetch_min_score=0.5,
                  prefetch_gate_max=True),
    OffloadConfig(slots_per_layer=5, prefetch_budget=3, prefetch_min_score=0.15, prefetch_gate_max=True,
                  prefetch_cache_guard=True),
]


@pytest.mark.parametrize("cfg", SIM_CONFIGS, ids=lambda c: c.name)
def test_simulator_reproduces_engine_counters(model, prompts, reference, cfg):
    m, engine = offloaded(model, cfg)
    if cfg.prefetch_oracle:
        engine.set_oracle(reference["routing"])
    rows, trace = run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, record_predictions=True)
    s = summarize(rows)
    sim = simulate(trace["routing"].numpy(), cfg, n_experts=N_EXPERTS, pred_probs=trace["pred_probs"].numpy(),
                   domains=np.array(trace["domains"]), expert_bytes=engine.expert_bytes)
    assert {k: sim[k] for k in COUNTER_FIELDS} == {k: s[k] for k in COUNTER_FIELDS}
    assert (sim["miss_rate_wikitext"], sim["miss_rate_fineweb"]) == (s["miss_rate_wikitext"], s["miss_rate_fineweb"])
    assert sum(sim["misses_per_step"]) == s["misses"] == sum(r["misses"] for r in rows)


def test_belady_bounds_lru_and_lfu():
    """Belady never misses more than LRU or LFU when every needed expert fits, and with all
    experts fitting it has only the compulsory misses."""
    rng = np.random.default_rng(0)
    n_experts, k, batch = 16, 3, 2
    for trial in range(5):
        # skewed, temporally correlated routing: draw from a slowly drifting hot set
        hot = rng.permutation(n_experts)
        steps = []
        for t in range(150):
            if t % 10 == 0:
                hot = np.roll(hot, 1)
            steps.append([[rng.choice(hot[:8], size=k, replace=False) for _ in range(batch)] for _ in range(2)])
        routing = np.array(steps, dtype=np.uint8)  # (steps, layers, batch, k)
        for slots in range(k * batch, n_experts + 1):
            misses = {p: simulate(routing, OffloadConfig(slots_per_layer=slots), n_experts=n_experts, policy=p)["misses"]
                      for p in ("lru", "lfu", "belady")}
            assert misses["belady"] <= min(misses["lru"], misses["lfu"]), (trial, slots, misses)
        compulsory = len({(l, int(e)) for st in routing for l in range(2) for e in st[l].flatten()})
        assert simulate(routing, OffloadConfig(slots_per_layer=n_experts), n_experts=n_experts,
                        policy="belady")["misses"] == compulsory


# --- transfer-budgeted uncertainty gate (link measurements injected through link_probe) ---

GATED = dict(slots_per_layer=4, prefetch_budget=3, prefetch_topk=TOP_K, prefetch_min_score=0.1)


def budgeted(model, probe):
    m, engine = offloaded(model, OffloadConfig(**GATED, prefetch_transfer_fraction=1.0))
    engine.link_probe = probe(engine)
    return m, engine


def test_transfer_budget_with_room_equals_the_gate_alone(model, prompts, reference):
    m, engine = budgeted(model, lambda e: lambda: (1.0, 1e15, 0))
    s = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)[0])
    m2, e2 = offloaded(model, OffloadConfig(**GATED))
    s2 = summarize(run_workload(m2, prompts, WORKLOAD, "cpu", engine=e2)[0])
    assert s["exact_match"]
    assert {k: s[k] for k in COUNTER_FIELDS} == {k: s2[k] for k in COUNTER_FIELDS}
    assert s["prefetch_abstained"] == s["prefetch_budget_cut"] == 0 and len(engine.decisions) > 0


def test_transfer_budget_abstains_when_the_link_is_full(model, prompts, reference):
    """Queued bytes exceed what the window can carry: every decision abstains, which is
    the same as not prefetching, and outputs stay exact."""
    m, engine = budgeted(model, lambda e: lambda: (1e-3, 1e9, 10**12))
    s = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)[0])
    m0, e0 = offloaded(model, OffloadConfig(slots_per_layer=4))
    s0 = summarize(run_workload(m0, prompts, WORKLOAD, "cpu", engine=e0)[0])
    assert s["exact_match"]
    assert s["prefetch_issued"] == 0 and s["prefetch_abstained"] > 0
    assert s["prefetch_budget_cut"] >= s["prefetch_abstained"]
    assert s["misses"] == s0["misses"]
    assert engine.link_stats()["abstain_share"] == 1.0


def test_transfer_budget_caps_copies_per_layer(model, prompts, reference):
    """Room for 1.5 experts: at most one copy per decision, the rest counted as cut."""
    m, engine = budgeted(model, lambda e: lambda: (1.0, 1.5 * e.expert_bytes, 0))
    s = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)[0])
    assert s["exact_match"]
    assert {d[3] for d in engine.decisions} == {1}
    assert 0 < s["prefetch_issued"] <= len(engine.decisions) and s["prefetch_budget_cut"] > 0


def test_transfer_allowance_arithmetic(model):
    _, engine = offloaded(model, OffloadConfig(slots_per_layer=8, prefetch_budget=8, prefetch_transfer_fraction=0.5))
    eb = engine.expert_bytes
    for (window, bw, pending), want in (((1.0, 10 * eb, 0), 5),        # 0.5 x 10 experts
                                        ((1.0, 10 * eb, 2 * eb), 3),   # minus 2 queued
                                        ((1.0, 100 * eb, 0), 8),       # capped by the budget
                                        ((1.0, 10 * eb, 9 * eb), 0)):  # queue exceeds the room
        engine.link_probe = lambda: (window, bw, pending)
        assert engine.transfer_allowance() == want


def test_simulator_refuses_transfer_budget(reference):
    with pytest.raises(ValueError, match="measured timing"):
        simulate(reference["routing"].numpy(), OffloadConfig(**GATED, prefetch_transfer_fraction=1.0),
                 n_experts=N_EXPERTS)


def test_demand_aware_allowance_arithmetic(model):
    """The demand-aware budget also subtracts the next layer's expected demand bytes; the
    plain budget ignores them."""
    base = dict(slots_per_layer=8, prefetch_budget=8, prefetch_transfer_fraction=1.0)
    _, plain = offloaded(model, OffloadConfig(**base))
    _, aware = offloaded(model, OffloadConfig(**base, prefetch_transfer_demand=True))
    eb = plain.expert_bytes
    for probe, want_plain, want_aware in (((1.0, 10 * eb, 0, 4 * eb), 8, 6),        # 10 - 4
                                          ((1.0, 10 * eb, 2 * eb, 4 * eb), 8, 4),   # 10 - 2 queued - 4
                                          ((1.0, 10 * eb, 2 * eb, 9 * eb), 8, 0),   # demand fills the link
                                          ((1.0, 20 * eb, 0, 4 * eb), 8, 8)):       # 16, capped by the budget
        plain.link_probe = aware.link_probe = lambda: probe
        assert plain.transfer_allowance(1) == want_plain
        assert aware.transfer_allowance(1) == want_aware
    # without a demand value from the probe, the engine's own estimate for that layer is used
    aware.link_probe = lambda: (1.0, 10 * eb, 0)
    aware.demand_est[2] = 7 * eb
    assert aware.transfer_allowance(2) == 3 and aware.transfer_allowance(1) == 8  # layer 1 not seen yet


def test_demand_aware_budget_abstains_when_demand_fills_the_link(model, prompts, reference):
    m, engine = offloaded(model, OffloadConfig(**GATED, prefetch_transfer_fraction=1.0, prefetch_transfer_demand=True))
    eb = engine.expert_bytes
    engine.link_probe = lambda: (1.0, 10 * eb, 0, 10**15)
    s = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)[0])
    m0, e0 = offloaded(model, OffloadConfig(slots_per_layer=4))
    s0 = summarize(run_workload(m0, prompts, WORKLOAD, "cpu", engine=e0)[0])
    assert s["exact_match"]
    assert s["prefetch_issued"] == 0 and s["misses"] == s0["misses"]
    assert engine.link_stats()["abstain_share"] == 1.0
    # the plain budget ignores the same demand: identical to the plain budget without it
    runs = []
    for probe in ((1.0, 10 * eb, 0, 10**15), (1.0, 10 * eb, 0)):
        mp, ep = budgeted(model, lambda e, p=probe: lambda: p)
        runs.append(summarize(run_workload(mp, prompts, WORKLOAD, "cpu", engine=ep)[0]))
    assert {k: runs[0][k] for k in COUNTER_FIELDS} == {k: runs[1][k] for k in COUNTER_FIELDS}
    assert runs[0]["prefetch_issued"] > 0


def test_demand_estimate_follows_the_misses(model, prompts, reference):
    """With room to spare the demand-aware budget changes nothing; it still tracks each
    layer's demand (at most one copy per needed expert) and records it per decision."""
    m, engine = offloaded(model, OffloadConfig(**GATED, prefetch_transfer_fraction=1.0, prefetch_transfer_demand=True))
    engine.link_probe = lambda: (1.0, 1e15, 0)
    s = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)[0])
    m2, e2 = offloaded(model, OffloadConfig(**GATED))
    s2 = summarize(run_workload(m2, prompts, WORKLOAD, "cpu", engine=e2)[0])
    assert s["exact_match"]
    assert {k: s[k] for k in COUNTER_FIELDS} == {k: s2[k] for k in COUNTER_FIELDS}
    most = min(N_EXPERTS, WORKLOAD.batch_size * TOP_K) * engine.expert_bytes
    assert all(d is not None and 0 <= d <= most for d in engine.demand_est)
    assert any(d[4] > 0 for d in engine.decisions)
    # the plain budget keeps no demand estimate
    mp, ep = budgeted(model, lambda e: lambda: (1.0, 1e15, 0))
    run_workload(mp, prompts, WORKLOAD, "cpu", engine=ep)
    assert ep.demand_est == [None] * N_LAYERS and all(d[4] == 0 for d in ep.decisions)


def test_simulator_refuses_demand_aware_budget(reference):
    with pytest.raises(ValueError, match="measured timing"):
        simulate(reference["routing"].numpy(),
                 OffloadConfig(**GATED, prefetch_transfer_fraction=1.0, prefetch_transfer_demand=True),
                 n_experts=N_EXPERTS)


def test_default_runs_take_the_plain_path(model, prompts):
    """With the transfer budget off and no link tracking, nothing is timed or recorded."""
    m, engine = offloaded(model, OffloadConfig(**GATED))
    run_workload(m, prompts, WORKLOAD, "cpu", engine=engine)
    assert not engine.measuring and engine.win_samples == [] and engine.decisions == []


# --- cache budget and decision accounting (5 Dec) ---

def _filled(model, cfg):
    _, engine = offloaded(model, cfg)
    cache = engine.caches[1]
    for s, e in enumerate((0, 1, 2, 3)):
        cache.load(s, e)
    cache.last_use = [1, 2, 3, 4]  # expert 0 is the least recently used
    return engine, cache


def test_cache_budget_never_evicts_a_kept_expert(model):
    """With the cache budget a prefetch may only replace an expert outside `keep`; a
    candidate that finds no such slot is dropped with the rest (cache cut)."""
    engine, cache = _filled(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_cache_guard=True))
    engine.prefetch(1, [5, 6, 7], keep={0, 2, 3, 5, 6, 7})  # only expert 1 may be replaced
    c = engine.counters
    assert set(cache.slot_of) == {0, 2, 3, 5}
    assert (c.prefetch_issued, c.prefetch_cache_cut, c.prefetch_budget_cut) == (1, 2, 0)
    # without the cache budget the least recently used experts go, and nothing is cut
    plain, pc = _filled(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3))
    plain.prefetch(1, [5, 6, 7])
    assert set(pc.slot_of) == {3, 5, 6, 7} and plain.counters.prefetch_cache_cut == 0


def test_cache_budget_with_the_oracle_causes_no_induced_misses(model, prompts, reference):
    """With the true routing as the score, the cache budget keeps every expert the next
    layer needs, so a prefetch can no longer evict one."""
    s = {}
    for guard in (False, True):
        m, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_oracle=True,
                                                   prefetch_cache_guard=guard))
        engine.set_oracle(reference["routing"])
        s[guard] = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)[0])
        assert s[guard]["exact_match"]
    assert s[True]["prefetch_induced_misses"] == 0 < s[False]["prefetch_induced_misses"]
    assert s[True]["prefetch_cache_cut"] > 0 and s[True]["prefetch_wasted"] == 0


def test_gate_cuts_and_idle_decisions_are_counted(model, prompts):
    """A gate above every score cuts each missing predicted expert and leaves every such
    decision idle; with no gate and no budgets a missing predicted expert is always copied."""
    m, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_topk=TOP_K,
                                               prefetch_min_score=1.1))
    s = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine)[0])
    assert s["prefetch_issued"] == 0 and s["prefetch_gate_cut"] > 0
    assert 0 < s["prefetch_idle"] <= s["prefetch_decisions"] and s["prefetch_idle_share"] > 0
    m0, e0 = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_topk=TOP_K))
    s0 = summarize(run_workload(m0, prompts, WORKLOAD, "cpu", engine=e0)[0])
    assert s0["prefetch_gate_cut"] == 0 == s0["prefetch_idle"] and s0["prefetch_issued"] > 0


def test_transfer_budget_abstentions_are_idle_decisions(model, prompts, reference):
    m, engine = budgeted(model, lambda e: lambda: (1e-3, 1e9, 10**12))
    s = summarize(run_workload(m, prompts, WORKLOAD, "cpu", engine=engine, reference=reference)[0])
    assert s["prefetch_issued"] == 0 and s["prefetch_idle"] >= s["prefetch_abstained"] > 0


def test_workload_over_three_domains_is_exact(model):
    from moe_offload.runner import schedule
    g = torch.Generator().manual_seed(3)
    doms = ("wikitext", "code", "fineweb")
    p = {d: torch.randint(1, VOCAB, (2, 6), generator=g).tolist() for d in doms}
    w = WorkloadConfig(batch_size=1, n_prompts=2, n_tokens=6, order="interleave", domains=doms)
    assert [d for d, _ in schedule(p, w)] == list(doms) * 2
    wb = WorkloadConfig(batch_size=1, n_prompts=2, n_tokens=6, order="blocked", domains=("code", "wikitext"))
    assert [d for d, _ in schedule(p, wb)] == ["code", "code", "wikitext", "wikitext"]
    _, ref = run_workload(model, p, w, "cpu")
    m, engine = offloaded(model, OffloadConfig(slots_per_layer=3, prefetch_budget=2, prefetch_cache_guard=True))
    s = summarize(run_workload(m, p, w, "cpu", engine=engine, reference=ref)[0])
    assert s["exact_match"] and {f"miss_rate_{d}" for d in doms} <= set(s)


def test_default_schedule_is_the_one_of_jobs_a_to_f(prompts):
    """Same batches in the same order as the two-domain scheduler of jobs A-F."""
    from moe_offload.runner import schedule
    for order in ("interleave", "blocked"):
        w = WorkloadConfig(batch_size=2, n_prompts=4, n_tokens=5, order=order)
        per = {d: [x[:5] for x in prompts[d][:4]] for d in ("wikitext", "fineweb")}
        bat = {d: [per[d][0:2], per[d][2:4]] for d in per}
        if order == "blocked":
            want = [(d, b) for d in ("wikitext", "fineweb") for b in bat[d]]
        else:
            want = [x for wb, fb in zip(bat["wikitext"], bat["fineweb"]) for x in (("wikitext", wb), ("fineweb", fb))]
        assert schedule(prompts, w) == want


# --- max gate (5 Dec) ---

def test_max_gate_equals_the_mean_gate_at_batch_one(model, prompts, reference):
    w1 = WorkloadConfig(batch_size=1, n_prompts=4, n_tokens=12, order="interleave")
    _, ref1 = run_workload(model, prompts, w1, "cpu")
    out = []
    for gmax in (False, True):
        m, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_topk=TOP_K,
                                                   prefetch_min_score=0.3, prefetch_gate_max=gmax))
        s = summarize(run_workload(m, prompts, w1, "cpu", engine=engine, reference=ref1)[0])
        assert s["exact_match"]
        out.append({k: s[k] for k in COUNTER_FIELDS})
    assert out[0] == out[1] and out[0]["prefetch_gate_cut"] > 0


def test_max_gate_keeps_what_one_token_predicts_confidently(model):
    """Candidates are still ranked by the mean; the max gate keeps a candidate if any
    token's score reaches the threshold, so it never keeps fewer than the mean gate."""
    _, engine = offloaded(model, OffloadConfig(slots_per_layer=4, prefetch_budget=3, prefetch_topk=TOP_K,
                                               prefetch_min_score=0.2, prefetch_gate_max=True))
    scores, experts, maxes = [0.3, 0.12, 0.08], [4, 1, 6], [0.3, 0.24, 0.16]
    assert engine.candidates(scores, experts) == [4]                # mean gate
    assert engine.candidates(scores, experts, maxes) == [4, 1]      # max gate
    assert engine.candidates([0.3, 0.0], [4, 1], [0.3, 0.9]) == [4]  # no predicted use: never a candidate
    h = torch.randn(5, 64, generator=torch.Generator().manual_seed(4))
    with torch.inference_mode():
        mean = engine.predict(0, h)
        v, i = torch.softmax(engine.blocks[1].gate(h), dim=1, dtype=torch.float).topk(TOP_K, dim=-1)
        want = torch.zeros(5, N_EXPERTS).scatter_(1, i, v).amax(dim=0)
    assert torch.equal(engine.score_max, want) and bool((engine.score_max >= mean).all())
