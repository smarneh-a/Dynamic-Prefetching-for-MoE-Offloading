"""Single source of truth for one experiment run.

Every script takes a RunConfig, so a run is reproducible from its arguments alone, and
every result file stores the config that produced it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

# Pretrained model used for all experiments, pinned to an exact Hub commit.
OLMOE_ID = "allenai/OLMoE-1B-7B-0924"
OLMOE_REVISION = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"

POLICIES = ("lru", "lfu")
ORDERS = ("interleave", "blocked")
DEFAULT_DOMAINS = ("wikitext", "fineweb")  # prompt sets of jobs A-F (data/prompts/<domain>.jsonl)
DTYPES = ("float32", "float16", "bfloat16")


@dataclass(frozen=True)
class OffloadConfig:
    """How the expert cache behaves. Slots are per MoE layer."""

    slots_per_layer: int = 16
    policy: str = "lru"              # eviction rule: "lru" or "lfu"
    prefetch_budget: int = 0         # experts prefetched for the next layer per step; 0 = off
    prefetch_topk: int = 8           # predicted experts per token considered for prefetch
    # gate: skip candidates whose score (predicted probability averaged over the batch's
    # tokens, in [0, 1]) is lower; 0 = always prefetch
    prefetch_min_score: float = 0.0
    # gate on the highest per-token score instead of the batch mean (5 Dec). Candidates are
    # still the top-`prefetch_budget` by mean; the gate then keeps those that at least one
    # token predicts with probability >= prefetch_min_score. Identical at batch 1, where the
    # thresholds were calibrated; at larger batches the mean divides a confident token's
    # prediction by the batch size, so the mean gate drops experts that will be used.
    prefetch_gate_max: bool = False
    # upper bound for any predictor: prefetch the experts the next layer really uses (read
    # from the resident reference's routing) instead of the predicted ones
    prefetch_oracle: bool = False
    # transfer budget: > 0 limits each layer's prefetch copies to what the PCIe link can
    # carry before the next layer needs it, measured online: fraction x window x bandwidth
    # minus bytes still queued. 0 = off (only the fixed budget and the gate apply)
    prefetch_transfer_fraction: float = 0.0
    # demand-aware transfer budget (needs the transfer budget): also subtract the next
    # layer's expected demand copies (moving average of that layer's recent demand bytes),
    # so prefetch only uses link time the demand copies leave free. Without it, a saturated
    # link stretches the window to its own transfer time and the budget never says no.
    prefetch_transfer_demand: bool = False
    # cache budget (5 Dec): a prefetch may only fill an empty slot or replace an expert that
    # no token is predicted to use at that layer (score 0); a candidate that finds no such
    # slot is dropped (a "cache cut"). Without it a prefetch can evict an expert the same
    # step needs, which is how prefetch hurts once a step's experts outnumber the slots.
    prefetch_cache_guard: bool = False
    preload: bool = False            # copy every expert in before the run: the no-copy baseline

    def validate(self, n_experts: int) -> None:
        if not 1 <= self.slots_per_layer <= n_experts:
            raise ValueError(f"slots_per_layer must be in [1, {n_experts}], got {self.slots_per_layer}")
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {self.policy!r}")
        if not 0 <= self.prefetch_budget <= self.slots_per_layer:
            raise ValueError("prefetch_budget must be in [0, slots_per_layer]")
        if not 1 <= self.prefetch_topk <= n_experts:
            raise ValueError(f"prefetch_topk must be in [1, {n_experts}]")
        if self.prefetch_min_score < 0:
            raise ValueError("prefetch_min_score must be >= 0")
        if self.preload and self.slots_per_layer != n_experts:
            raise ValueError(f"preload needs one slot per expert (slots_per_layer = {n_experts})")
        if self.prefetch_oracle and not self.prefetch_budget:
            raise ValueError("prefetch_oracle needs prefetch_budget >= 1")
        if self.prefetch_transfer_fraction < 0:
            raise ValueError("prefetch_transfer_fraction must be >= 0")
        if self.prefetch_transfer_fraction and not self.prefetch_budget:
            raise ValueError("prefetch_transfer_fraction needs prefetch_budget >= 1")
        if self.prefetch_transfer_demand and not self.prefetch_transfer_fraction:
            raise ValueError("prefetch_transfer_demand needs prefetch_transfer_fraction > 0")
        if self.prefetch_cache_guard and not self.prefetch_budget:
            raise ValueError("prefetch_cache_guard needs prefetch_budget >= 1")
        if self.prefetch_gate_max and not self.prefetch_budget:
            raise ValueError("prefetch_gate_max needs prefetch_budget >= 1")

    @property
    def name(self) -> str:
        s = f"{self.policy}_s{self.slots_per_layer}_pf{self.prefetch_budget}"
        if self.prefetch_budget:
            s += f"_k{self.prefetch_topk}_g{self.prefetch_min_score:g}"
            if self.prefetch_gate_max:
                s += "max"  # e.g. _g0.03max
        if self.prefetch_oracle:
            s += "_oracle"
        if self.prefetch_transfer_fraction:
            s += f"_tb{self.prefetch_transfer_fraction:g}"
        if self.prefetch_transfer_demand:
            s += "d"  # e.g. _tb1d
        if self.prefetch_cache_guard:
            s += "_cg"
        if self.preload:
            s += "_preload"
        return s


@dataclass(frozen=True)
class WorkloadConfig:
    """Teacher-forced decoding: each step feeds the next stored token of every prompt in
    the batch, so all runs see exactly the same inputs."""

    batch_size: int = 1
    n_prompts: int = 8        # per domain
    n_tokens: int = 128       # decode steps per prompt (<= stored prompt length)
    order: str = "interleave"  # "interleave": W,F,W,F batches; "blocked": all W then all F
    # prompt sets, in stream order (interleave cycles through them, blocked runs them one
    # after another). Left out of names and reference metadata when it is the default, so
    # results and references made before 5 Dec keep matching.
    domains: tuple[str, ...] = DEFAULT_DOMAINS

    def validate(self, prompts_per_domain: int | None = None, prompt_len: int | None = None) -> None:
        if self.batch_size < 1 or self.n_prompts < 1 or self.n_tokens < 1:
            raise ValueError("batch_size, n_prompts and n_tokens must be positive")
        if self.n_prompts % self.batch_size:
            raise ValueError("n_prompts must be a multiple of batch_size")
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        if not self.domains or len(set(self.domains)) != len(self.domains):
            raise ValueError(f"domains must be distinct and non-empty, got {self.domains}")
        if prompts_per_domain is not None and self.n_prompts > prompts_per_domain:
            raise ValueError(f"only {prompts_per_domain} prompts per domain available")
        if prompt_len is not None and self.n_tokens > prompt_len:
            raise ValueError(f"prompts have only {prompt_len} tokens")

    def meta(self) -> dict:
        """The workload as stored in result files and reference metadata: without
        ``domains`` when it is the default, i.e. exactly as before 5 Dec."""
        d = {k: v for k, v in self.__dict__.items() if k != "domains"}
        if tuple(self.domains) != DEFAULT_DOMAINS:
            d["domains"] = list(self.domains)
        return d


@dataclass(frozen=True)
class RunConfig:
    mode: str = "offload"      # "resident" (whole model on GPU, the reference) or "offload"
    dtype: str = "float16"
    attn: str = "sdpa"
    seed: int = 0
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    offload: OffloadConfig | None = field(default_factory=OffloadConfig)
    deterministic: bool = True  # torch.use_deterministic_algorithms; off adds "_nodet" to the name

    def validate(self, n_experts: int = 64) -> None:
        if self.mode not in ("resident", "offload"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.dtype not in DTYPES:
            raise ValueError(f"unknown dtype {self.dtype}")
        if self.mode == "offload":
            if self.offload is None:
                raise ValueError("offload mode needs an OffloadConfig")
            self.offload.validate(n_experts)
        self.workload.validate()

    @property
    def name(self) -> str:
        w = self.workload
        head = f"{self.mode}_{self.dtype}_b{w.batch_size}_{w.order}"
        if tuple(w.domains) != DEFAULT_DOMAINS:
            head += "_" + "-".join(w.domains)  # e.g. _interleave_wikitext-code
        head += "" if self.deterministic else "_nodet"
        return head if self.mode == "resident" else f"{head}_{self.offload.name}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["workload"] = self.workload.meta()
        return d

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
