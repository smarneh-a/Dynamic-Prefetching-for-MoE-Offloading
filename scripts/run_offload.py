"""Run OLMoE resident (the reference) or through the offload engine on the fixed prompts.

Resident reference (whole model on the GPU), saving hashes and routing for later checks:
    python scripts/run_offload.py --mode resident --dtype float16 --batch-size 1 \
        --out-dir results/X --save-reference results/X/ref_float16_b1.pt

Offload grid (model loaded once; every combination of the comma-separated lists):
    python scripts/run_offload.py --mode offload --dtype float16 --batch-size 1 \
        --slots 8,16,32 --policy lru,lfu --prefetch-budget 0,8 \
        --out-dir results/X --reference results/X/ref_float16_b1.pt

No-copy baseline (every expert copied to the GPU before the run):
    python scripts/run_offload.py --mode offload --slots 64 --preload ...

--no-deterministic turns off torch.use_deterministic_algorithms (default on) and adds
"_nodet" to the run names; it can still be checked against a deterministic reference.

--prefetch-oracle prefetches the experts the next layer really uses, read from the
--reference routing (the upper bound for any predictor).

--save-trace writes the routing and the predictor's next-layer probabilities of every step
(.npz, the cache simulator's input). Offload mode then needs exactly one configuration.
Recording adds one small matmul per layer, so that run's latency is flagged.

--domains picks the prompt sets (data/prompts/<domain>.jsonl) and their stream order, e.g.
--domains wikitext,code; the default wikitext,fineweb gives the names and reference
metadata of the runs before 5 Dec. --cache-guard 1 turns on the cache budget (a prefetch
may only replace an expert no token is predicted to use); a list such as 0,1 runs both.

Each configuration writes <out-dir>/<name>.csv (one row per decode step) and
<out-dir>/<name>.json (config, summary, environment). The JSON is written last, so a
configuration whose JSON exists is complete and is skipped on resubmission.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

from moe_offload.config import DEFAULT_DOMAINS, OLMOE_ID, OLMOE_REVISION, OffloadConfig, RunConfig, WorkloadConfig
from moe_offload.offload import OffloadEngine
from moe_offload.runner import load_prompts, run_workload, summarize, warmup

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def ints(s): return [int(x) for x in s.split(",")]
def floats(s): return [float(x) for x in s.split(",")]
def strs(s): return s.split(",")


REPO = Path(__file__).resolve().parents[1]


def code_version() -> dict:
    """Fingerprint of the code a run executes: a SHA-256 of each engine source file and of
    this script, one combined hash, and the git commit if the folder is a git checkout
    (the cluster copy is not; there the hashes identify the version)."""
    files = sorted((REPO / "src" / "moe_offload").glob("*.py")) + [Path(__file__).resolve()]
    total, per_file = hashlib.sha256(), {}
    for p in files:
        data, rel = p.read_bytes(), p.relative_to(REPO).as_posix()
        per_file[rel] = hashlib.sha256(data).hexdigest()[:16]
        total.update(rel.encode() + b"\0" + data)
    git = dirty = None
    try:
        run = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, timeout=10)  # noqa: E731
        git = run("rev-parse", "--short", "HEAD").stdout.strip() or None
        if git:
            dirty = bool(run("status", "--porcelain", "--untracked-files=no").stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"hash": total.hexdigest()[:16], "files": per_file, "git": git, "git_dirty": dirty}


def environment() -> dict:
    env = {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
           "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "code": code_version()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1), cuda=torch.version.cuda)
    return env


def write_results(out_dir: Path, cfg: RunConfig, rows: list[dict], extra: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{cfg.name}.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    result = {"name": cfg.name, "config": cfg.to_dict(), "summary": summarize(rows), **extra}
    (out_dir / f"{cfg.name}.json").write_text(json.dumps(result, indent=2))
    return result


def save_trace(path: Path, trace: dict, meta: dict, model) -> None:
    """Routing trace for the cache simulator: per step, every layer's selected experts and,
    if recorded, the predictor's next-layer probabilities."""
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {**meta, "n_experts": model.config.num_experts, "top_k": model.config.num_experts_per_tok}
    arrays = {"routing": trace["routing"].numpy(), "domains": np.array(trace["domains"]),
              "batch": np.array(trace["batch"]), "pos": np.array(trace["pos"]), "meta": np.array(json.dumps(info))}
    if "pred_probs" in trace:
        arrays["pred_probs"] = trace["pred_probs"].numpy()  # (steps, layers - 1, batch, experts)
    np.savez_compressed(path, **arrays)
    print(f"routing trace: {path}", flush=True)


def report(result: dict) -> None:
    s = result["summary"]
    line = f"{result['name']:55s} p50 {s['latency_ms_p50']:8.2f} ms  p95 {s['latency_ms_p95']:8.2f} ms"
    if "miss_rate" in s:
        line += f"  miss {s['miss_rate']:.3f}"
        if s["prefetch_accuracy"] is not None:
            line += f"  pf_acc {s['prefetch_accuracy']:.3f}"
    if "exact_match" in s:
        line += f"  exact {'YES' if s['exact_match'] else 'NO'}"
        if not s["exact_match"]:
            line += f" (logits {s['steps_logits_match']}/{s['steps']}, routing {s['steps_routing_match']}/{s['steps']})"
    print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["resident", "offload"], required=True)
    ap.add_argument("--model", default=OLMOE_ID, help="Hub id or local path (local paths are for testing)")
    ap.add_argument("--revision", default=OLMOE_REVISION)
    ap.add_argument("--dtype", choices=list(DTYPES), default="float16")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    ap.add_argument("--prompts", type=Path, default=Path("data/prompts"))
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--n-prompts", type=int, default=8, help="per domain")
    ap.add_argument("--n-tokens", type=int, default=128)
    ap.add_argument("--order", choices=["interleave", "blocked"], default="interleave")
    ap.add_argument("--domains", type=strs, default=list(DEFAULT_DOMAINS),
                    help="prompt sets in stream order (data/prompts/<domain>.jsonl), e.g. wikitext,code")
    ap.add_argument("--slots", type=ints, default=[16])
    ap.add_argument("--policy", type=strs, default=["lru"])
    ap.add_argument("--prefetch-budget", type=ints, default=[0])
    ap.add_argument("--prefetch-topk", type=ints, default=[8])
    ap.add_argument("--prefetch-min-score", type=floats, default=[0.0])
    ap.add_argument("--prefetch-oracle", action="store_true",
                    help="offload mode: prefetch the true next-layer experts from the --reference routing")
    ap.add_argument("--transfer-fraction", type=floats, default=[0.0],
                    help="transfer budget: share of the measured window x bandwidth prefetch may use; 0 = off")
    ap.add_argument("--transfer-demand", type=ints, default=[0],
                    help="1 = demand-aware transfer budget (also subtract the next layer's expected demand "
                         "copies); a list such as 0,1 runs both; needs --transfer-fraction > 0")
    ap.add_argument("--cache-guard", type=ints, default=[0],
                    help="1 = cache budget (a prefetch may only replace an expert that no token is predicted to "
                         "use); a list such as 0,1 runs both")
    ap.add_argument("--gate-max", type=ints, default=[0],
                    help="1 = gate on the highest per-token score instead of the batch mean (same at batch 1); "
                         "a list such as 0,1 runs both")
    ap.add_argument("--track-link", action="store_true",
                    help="time every expert copy (CUDA events) and report the measured bandwidth, in every config")
    ap.add_argument("--link-bw-prior", type=float, default=12.3,
                    help="GB/s assumed until the first copy has been timed")
    ap.add_argument("--preload", action="store_true",
                    help="offload mode: copy every expert to the GPU before each run (needs --slots = number of experts)")
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                    help="torch.use_deterministic_algorithms (default on)")
    ap.add_argument("--reference", type=Path, help="reference file to check exact match against")
    ap.add_argument("--save-reference", type=Path, help="resident mode: write hashes and routing here")
    ap.add_argument("--save-trace", type=Path, help="write the routing trace with predictor probabilities (.npz) here")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="rerun configurations that already have results")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(args.deterministic, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    workload = WorkloadConfig(batch_size=args.batch_size, n_prompts=args.n_prompts,
                              n_tokens=args.n_tokens, order=args.order, domains=tuple(args.domains))
    workload.validate()
    prompts = load_prompts(args.prompts, workload.domains)
    workload.validate(prompts_per_domain=min(len(p) for p in prompts.values()),
                      prompt_len=min(len(x) for p in prompts.values() for x in p))
    meta = {"model": args.model, "revision": args.revision, "dtype": args.dtype, "attn": args.attn,
            "workload": workload.meta()}

    reference = None
    if args.reference:
        reference = torch.load(args.reference, weights_only=False)
        if reference["meta"] != meta:
            raise SystemExit(f"reference {args.reference} was made with {reference['meta']}, this run is {meta}")

    env = environment()
    print(f"device {device}  {env.get('gpu', '')}  torch {env['torch']}  transformers {env['transformers']}  "
          f"code {env['code']['hash']} (git {env['code']['git']})", flush=True)
    t0 = time.perf_counter()
    env.update(model=args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision if not Path(args.model).exists() else None,
        dtype=DTYPES[args.dtype], attn_implementation=args.attn,
        device_map={"": device if args.mode == "resident" else "cpu"})
    model.eval()
    vocab = model.config.vocab_size

    if args.mode == "resident":
        cfg = RunConfig(mode="resident", dtype=args.dtype, attn=args.attn, workload=workload, offload=None,
                        deterministic=args.deterministic)
        print(f"model loaded in {time.perf_counter() - t0:.0f} s", flush=True)
        warmup(model, device, vocab)
        rows, trace = run_workload(model, prompts, workload, device, reference=reference,
                                   record_predictions=bool(args.save_trace))
        extra = {"env": env, "reference": str(args.reference) if args.reference else None,
                 "trace_predictions": bool(args.save_trace)}
        if device.type == "cuda":
            extra["gpu_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        report(write_results(args.out_dir, cfg, rows, extra))
        if args.save_reference:
            args.save_reference.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"meta": meta, **{k: v for k, v in trace.items() if k != "pred_probs"}}, args.save_reference)
            print(f"reference: {args.save_reference}")
        if args.save_trace:
            save_trace(args.save_trace, trace, meta, model)
        return

    grid = []
    for slots, pol, budget, topk, gate, frac, dem, guard, gmax in itertools.product(
            args.slots, args.policy, args.prefetch_budget, args.prefetch_topk, args.prefetch_min_score,
            args.transfer_fraction, args.transfer_demand, args.cache_guard, args.gate_max):
        if budget == 0 and (topk, gate, frac, dem, guard, gmax) != (
                args.prefetch_topk[0], args.prefetch_min_score[0], args.transfer_fraction[0],
                args.transfer_demand[0], args.cache_guard[0], args.gate_max[0]):
            continue  # prefetch settings are irrelevant without prefetch
        if dem and not frac:
            continue  # the demand-aware variant only exists with a transfer budget
        if gmax and not gate:
            continue  # without a threshold the max gate is the same as no gate
        oc = OffloadConfig(slots_per_layer=slots, policy=pol, prefetch_budget=budget, prefetch_topk=topk,
                           prefetch_min_score=gate, prefetch_gate_max=bool(gmax and budget),
                           prefetch_oracle=args.prefetch_oracle,
                           prefetch_transfer_fraction=frac if budget else 0.0,
                           prefetch_transfer_demand=bool(dem and budget),
                           prefetch_cache_guard=bool(guard and budget), preload=args.preload)
        try:
            oc.validate(model.config.num_experts)
        except ValueError as e:
            print(f"skip {oc.name}: {e}")
            continue
        grid.append(RunConfig(mode="offload", dtype=args.dtype, attn=args.attn, workload=workload, offload=oc,
                              deterministic=args.deterministic))
    if args.save_trace and len(grid) != 1:
        raise SystemExit(f"--save-trace in offload mode needs exactly one configuration, got {len(grid)}")
    if args.prefetch_oracle and reference is None:
        raise SystemExit("--prefetch-oracle needs --reference: its routing is the oracle")
    todo = [c for c in grid if args.force or not (args.out_dir / f"{c.name}.json").exists()]
    print(f"{len(grid)} configurations, {len(grid) - len(todo)} already done", flush=True)
    if not todo:
        return

    engine = OffloadEngine(model, todo[0].offload, device)
    engine.track_link_always = args.track_link
    engine.link_bw_prior = args.link_bw_prior * 1e9
    if args.prefetch_oracle:
        engine.set_oracle(reference["routing"])
    print(f"engine ready in {time.perf_counter() - t0:.0f} s; expert {engine.expert_bytes / 2**20:.2f} MiB, "
          f"{engine.n_layers} layers x {engine.n_experts} experts on host", flush=True)
    for cfg in todo:
        engine.configure(cfg.offload)
        warmup(model, device, vocab)
        engine.reset()  # measured run starts with an empty cache
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rows, trace = run_workload(model, prompts, workload, device, engine=engine, reference=reference,
                                   record_predictions=bool(args.save_trace))
        if args.save_trace:
            save_trace(args.save_trace, trace, meta, model)
        extra = {"env": env, "reference": str(args.reference) if args.reference else None,
                 "trace_predictions": bool(args.save_trace),
                 "expert_bytes": engine.expert_bytes, "gpu_cache_gb": engine.gpu_cache_bytes / 2**30}
        if engine.track_link:
            extra["link"] = engine.link_stats()
        if device.type == "cuda":
            extra["gpu_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        report(write_results(args.out_dir, cfg, rows, extra))


if __name__ == "__main__":
    main()
