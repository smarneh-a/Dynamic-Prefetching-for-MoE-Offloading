import pytest

from moe_offload.config import OffloadConfig, RunConfig, WorkloadConfig


def test_default_config_is_valid():
    RunConfig().validate()
    RunConfig(mode="resident", offload=None).validate()


@pytest.mark.parametrize("cfg", [
    OffloadConfig(slots_per_layer=0),
    OffloadConfig(slots_per_layer=65),
    OffloadConfig(policy="fifo"),
    OffloadConfig(slots_per_layer=4, prefetch_budget=5),
    OffloadConfig(prefetch_topk=0),
    OffloadConfig(prefetch_min_score=-1),
    OffloadConfig(slots_per_layer=16, preload=True),  # preload needs one slot per expert
    OffloadConfig(prefetch_oracle=True),               # oracle needs a prefetch budget
])
def test_bad_offload_config_rejected(cfg):
    with pytest.raises(ValueError):
        cfg.validate(n_experts=64)


@pytest.mark.parametrize("w", [
    WorkloadConfig(batch_size=3, n_prompts=8),
    WorkloadConfig(order="random"),
    WorkloadConfig(n_tokens=0),
])
def test_bad_workload_rejected(w):
    with pytest.raises(ValueError):
        w.validate()


def test_workload_checks_available_data():
    with pytest.raises(ValueError):
        WorkloadConfig(n_prompts=64).validate(prompts_per_domain=32)
    with pytest.raises(ValueError):
        WorkloadConfig(n_tokens=300).validate(prompt_len=256)


def test_offload_mode_needs_offload_config():
    with pytest.raises(ValueError):
        RunConfig(mode="offload", offload=None).validate()


def test_run_names_are_distinct():
    a = RunConfig(offload=OffloadConfig(policy="lru"))
    b = RunConfig(offload=OffloadConfig(policy="lfu"))
    c = RunConfig(offload=OffloadConfig(prefetch_budget=8, prefetch_min_score=0.3))
    d = RunConfig(offload=OffloadConfig(slots_per_layer=64, preload=True))
    e = RunConfig(deterministic=False)
    f = RunConfig(offload=OffloadConfig(prefetch_budget=8, prefetch_oracle=True))
    assert len({a.name, b.name, c.name, d.name, e.name, f.name}) == 6


def test_names_of_earlier_runs_unchanged():
    """Earlier result files are found (and skipped on resubmission) by these names."""
    assert RunConfig(mode="resident", offload=None).name == "resident_float16_b1_interleave"
    assert RunConfig(offload=OffloadConfig(slots_per_layer=8)).name == "offload_float16_b1_interleave_lru_s8_pf0"
    assert RunConfig(offload=OffloadConfig(prefetch_budget=8)).name == "offload_float16_b1_interleave_lru_s16_pf8_k8_g0"


def test_preload_with_every_slot_is_valid():
    OffloadConfig(slots_per_layer=64, preload=True).validate(n_experts=64)


def test_transfer_budget_config():
    c = OffloadConfig(prefetch_budget=8, prefetch_min_score=0.03, prefetch_transfer_fraction=1.0)
    c.validate(n_experts=64)
    assert c.name == "lru_s16_pf8_k8_g0.03_tb1"
    for bad in (OffloadConfig(prefetch_transfer_fraction=1.0),                     # needs a budget
                OffloadConfig(prefetch_budget=8, prefetch_transfer_fraction=-1)):  # negative
        with pytest.raises(ValueError):
            bad.validate(n_experts=64)


def test_demand_aware_transfer_budget_config():
    c = OffloadConfig(prefetch_budget=8, prefetch_min_score=0.03, prefetch_transfer_fraction=1.0,
                      prefetch_transfer_demand=True)
    c.validate(n_experts=64)
    assert c.name == "lru_s16_pf8_k8_g0.03_tb1d"
    # job E's names are unchanged with the option off
    assert OffloadConfig(prefetch_budget=8, prefetch_transfer_fraction=1.0).name == "lru_s16_pf8_k8_g0_tb1"
    with pytest.raises(ValueError):  # needs the transfer budget
        OffloadConfig(prefetch_budget=8, prefetch_transfer_demand=True).validate(n_experts=64)


def test_cache_budget_config():
    c = OffloadConfig(prefetch_budget=8, prefetch_min_score=0.03, prefetch_transfer_fraction=1.0,
                      prefetch_transfer_demand=True, prefetch_cache_guard=True)
    c.validate(n_experts=64)
    assert c.name == "lru_s16_pf8_k8_g0.03_tb1d_cg"
    assert OffloadConfig(prefetch_budget=8, prefetch_cache_guard=True).name == "lru_s16_pf8_k8_g0_cg"
    with pytest.raises(ValueError):  # needs prefetch
        OffloadConfig(prefetch_cache_guard=True).validate(n_experts=64)


def test_default_domains_leave_names_and_metadata_unchanged():
    """References and results made before 5 Dec store the workload without domains."""
    w = WorkloadConfig()
    assert w.meta() == {"batch_size": 1, "n_prompts": 8, "n_tokens": 128, "order": "interleave"}
    assert "domains" not in RunConfig().to_dict()["workload"]
    assert RunConfig(workload=WorkloadConfig(domains=("wikitext", "fineweb"))).name == RunConfig().name


def test_other_domains_are_named_and_recorded():
    w = WorkloadConfig(order="blocked", domains=("wikitext", "code"))
    w.validate()
    assert w.meta()["domains"] == ["wikitext", "code"]
    assert RunConfig(workload=w, offload=OffloadConfig()).name == \
        "offload_float16_b1_blocked_wikitext-code_lru_s16_pf0"
    for bad in (("wikitext", "wikitext"), ()):
        with pytest.raises(ValueError):
            WorkloadConfig(domains=bad).validate()


def test_max_gate_config():
    c = OffloadConfig(prefetch_budget=8, prefetch_min_score=0.03, prefetch_gate_max=True,
                      prefetch_transfer_fraction=1.0, prefetch_transfer_demand=True, prefetch_cache_guard=True)
    c.validate(n_experts=64)
    assert c.name == "lru_s16_pf8_k8_g0.03max_tb1d_cg"
    with pytest.raises(ValueError):
        OffloadConfig(prefetch_gate_max=True).validate(n_experts=64)
