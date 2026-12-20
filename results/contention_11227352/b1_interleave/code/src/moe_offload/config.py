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
    # upper bound for any predictor: prefetch the experts the next layer really uses (read
    # from the resident reference's routing) instead of the predicted ones
    prefetch_oracle: bool = False
    # transfer budget: > 0 limits each layer's prefetch copies to what the PCIe link can
    # carry before the next layer needs it, measured online: fraction x window x bandwidth
    # minus bytes still queued. 0 = off (only the fixed budget and the gate apply)
    prefetch_transfer_fraction: float = 0.0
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

    @property
    def name(self) -> str:
        s = f"{self.policy}_s{self.slots_per_layer}_pf{self.prefetch_budget}"
        if self.prefetch_budget:
            s += f"_k{self.prefetch_topk}_g{self.prefetch_min_score:g}"
        if self.prefetch_oracle:
            s += "_oracle"
        if self.prefetch_transfer_fraction:
            s += f"_tb{self.prefetch_transfer_fraction:g}"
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

    def validate(self, prompts_per_domain: int | None = None, prompt_len: int | None = None) -> None:
        if self.batch_size < 1 or self.n_prompts < 1 or self.n_tokens < 1:
            raise ValueError("batch_size, n_prompts and n_tokens must be positive")
        if self.n_prompts % self.batch_size:
            raise ValueError("n_prompts must be a multiple of batch_size")
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        if prompts_per_domain is not None and self.n_prompts > prompts_per_domain:
            raise ValueError(f"only {prompts_per_domain} prompts per domain available")
        if prompt_len is not None and self.n_tokens > prompt_len:
            raise ValueError(f"prompts have only {prompt_len} tokens")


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
        head = f"{self.mode}_{self.dtype}_b{w.batch_size}_{w.order}" + ("" if self.deterministic else "_nodet")
        return head if self.mode == "resident" else f"{head}_{self.offload.name}"

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
