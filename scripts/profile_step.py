"""Where does a decode step's time go? Resident model vs offload engine.

The check job showed a ~130 ms floor per fp16 decode step that is neither expert copies
nor GPU math. This script measures:

1. Per-operation overhead on this node: one tiny GPU op (launch) and one GPU->CPU sync.
2. A/B timings (median ms per decode step, no profiler) for: the resident HF model, the
   engine with all 64 experts cached, and the engine with 8 slots; each with deterministic
   algorithms on/off and torch CPU threads at the default vs SLURM_CPUS_PER_TASK.
3. torch.profiler on a few steps of each model: top ops by CPU and by GPU time, GPU busy
   time vs wall time (wall >> busy means the step is CPU-bound), and CPU time inside
   attention vs MoE regions. Chrome traces open in https://ui.perfetto.dev.

    python scripts/profile_step.py --out-dir results/profile_<jobid>
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, DynamicCache

from moe_offload.config import OLMOE_ID, OLMOE_REVISION, OffloadConfig
from moe_offload.offload import OffloadEngine
from moe_offload.runner import load_prompts

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def shell(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def environment() -> dict:
    env = {"torch_threads_default": torch.get_num_threads(), "os_cpu_count": os.cpu_count(),
           "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
           "torch": torch.__version__, "python": shell("python -VV")}
    if hasattr(os, "sched_getaffinity"):
        env["cpus_usable"] = len(os.sched_getaffinity(0))
    if DEV.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(0)
        env["nvidia_smi_gpu"] = shell("nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,utilization.gpu,"
                                      "power.draw,pstate --format=csv")
        env["nvidia_smi_apps"] = shell("nvidia-smi --query-compute-apps=pid,used_memory --format=csv")
    env["lscpu"] = shell("lscpu | grep -E 'Model name|MHz|^CPU\\(s\\)|Thread|NUMA node'")
    env["load"] = shell("cat /proc/loadavg")
    return env


def op_overhead(n: int = 2000) -> dict:
    """Cost of a tiny kernel launch and of a GPU->CPU sync, in microseconds."""
    if DEV.type != "cuda":
        return {}
    x = torch.zeros(1, device=DEV)
    for _ in range(100):
        x.add_(1)
    sync()
    t0 = time.perf_counter()
    for _ in range(n):
        x.add_(1)
    t_enqueue = time.perf_counter() - t0
    sync()
    t_total = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n // 4):
        x.add_(1).item()
    t_sync = time.perf_counter() - t0
    y = torch.randn(1024, 2048, device=DEV, dtype=torch.float16)
    w = torch.randn(2048, 2048, device=DEV, dtype=torch.float16)
    t0 = time.perf_counter()
    for _ in range(n):
        torch.nn.functional.linear(y[:1], w)
    t_linear = time.perf_counter() - t0
    sync()
    res = {"launch_us": t_enqueue / n * 1e6, "launch_plus_run_us": t_total / n * 1e6,
           "add_then_item_us": t_sync / (n // 4) * 1e6, "linear_1x2048_enqueue_us": t_linear / n * 1e6}
    print("per-op overhead:", {k: round(v, 1) for k, v in res.items()}, flush=True)
    return res


class Regions:
    """Profiler ranges around each layer's attention and MoE block."""

    def __init__(self, model):
        self.stack, self.handles = [], []
        for layer in model.model.layers:
            for name in ("self_attn", "mlp"):
                mod = getattr(layer, name)
                self.handles.append(mod.register_forward_pre_hook(self._pre(name)))
                self.handles.append(mod.register_forward_hook(self._post))

    def _pre(self, name):
        def fn(module, args):
            rf = record_function(f"region::{name}")
            rf.__enter__()
            self.stack.append(rf)
        return fn

    def _post(self, module, args, out):
        self.stack.pop().__exit__(None, None, None)

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.inference_mode()
def decode(model, ids, n_steps, warm, engine=None):
    """Median and all per-step wall times over n_steps after `warm` unmeasured steps."""
    cache = DynamicCache()
    lat = []
    for pos in range(warm + n_steps):
        sync()
        t0 = time.perf_counter()
        model(input_ids=ids[:, pos:pos + 1], past_key_values=cache, use_cache=True)
        sync()
        lat.append((time.perf_counter() - t0) * 1e3)
    return lat[warm:]


def ab_timings(label, model, ids, args, engine=None) -> list[dict]:
    rows = []
    n_slurm = int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None
    thread_opts = [torch.get_num_threads()] + ([n_slurm] if n_slurm and n_slurm != torch.get_num_threads() else [])
    default_threads = torch.get_num_threads()
    for det in (True, False):
        for threads in thread_opts:
            torch.use_deterministic_algorithms(det, warn_only=True)
            torch.set_num_threads(threads)
            if engine:
                engine.reset()
            lat = decode(model, ids, args.steps, args.warm)
            row = {"model": label, "deterministic": det, "threads": threads,
                   "median_ms": statistics.median(lat), "min_ms": min(lat), "max_ms": max(lat)}
            if engine:
                row["miss_rate"] = engine.counters.misses / max(engine.counters.accesses, 1)
            rows.append(row)
            print(f"  {label:22s} det={det!s:5s} threads={threads:3d}  median {row['median_ms']:7.1f} ms  "
                  f"(min {row['min_ms']:.1f}, max {row['max_ms']:.1f})", flush=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(default_threads)
    return rows


def _attr(ev, *names):
    for n in names:
        if hasattr(ev, n):
            return getattr(ev, n)
    return 0


@torch.inference_mode()
def profile_model(label, model, ids, args, out_dir: Path, engine=None) -> dict:
    if engine:
        engine.reset()
    cache = DynamicCache()
    for pos in range(args.warm):  # fill the KV cache and the expert cache first
        model(input_ids=ids[:, pos:pos + 1], past_key_values=cache, use_cache=True)
    sync()
    regions = Regions(model)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if DEV.type == "cuda" else [])
    t0 = time.perf_counter()
    with profile(activities=acts) as prof:
        for pos in range(args.warm, args.warm + args.profile_steps):
            with record_function("decode_step"):
                model(input_ids=ids[:, pos:pos + 1], past_key_values=cache, use_cache=True)
        sync()
    wall_ms = (time.perf_counter() - t0) * 1e3 / args.profile_steps
    regions.remove()

    avg = prof.key_averages()
    # GPU-side entries only (kernels, memcpy, memset); CPU ops also report their kernels'
    # time, so summing everything would count each kernel twice.
    dev = [e for e in avg if getattr(e, "device_type", None) == DeviceType.CUDA]
    is_copy = lambda e: "Memcpy" in e.key or "Memset" in e.key  # noqa: E731
    gpu_time = lambda e: _attr(e, "self_device_time_total", "self_cuda_time_total")  # noqa: E731
    kernel_us = sum(gpu_time(e) for e in dev if not is_copy(e))
    copy_us = sum(gpu_time(e) for e in dev if is_copy(e))
    region = {e.key: _attr(e, "cpu_time_total") / 1e3 / args.profile_steps for e in avg if e.key.startswith("region::")}
    n_ops = sum(e.count for e in avg if e.key.startswith("aten::")) / args.profile_steps  # includes nested calls
    sort_gpu = "self_device_time_total" if hasattr(avg[0], "self_device_time_total") else "self_cuda_time_total"
    tables = {"by_cpu": avg.table(sort_by="self_cpu_time_total", row_limit=30),
              "by_gpu": avg.table(sort_by=sort_gpu, row_limit=20) if DEV.type == "cuda" else ""}
    (out_dir / f"ops_{label}.txt").write_text(f"== {label}: by self CPU time\n{tables['by_cpu']}\n\n"
                                              f"== {label}: by self GPU time\n{tables['by_gpu']}\n")
    prof.export_chrome_trace(str(out_dir / f"trace_{label}.json"))
    res = {"model": label, "wall_ms_per_step_profiled": wall_ms,
           "gpu_kernel_ms_per_step": kernel_us / 1e3 / args.profile_steps,
           "gpu_copy_ms_per_step": copy_us / 1e3 / args.profile_steps,
           "aten_ops_per_step": n_ops,
           "cpu_ms_per_step_in_regions": region}
    res["gpu_busy_fraction"] = res["gpu_kernel_ms_per_step"] / wall_ms if wall_ms else None
    print(f"  {label:22s} wall {wall_ms:7.1f} ms/step (profiled)  GPU kernels {res['gpu_kernel_ms_per_step']:6.1f} ms  "
          f"copies {res['gpu_copy_ms_per_step']:6.1f} ms  "
          f"busy {res['gpu_busy_fraction'] or 0:.0%}  aten ops/step {n_ops:.0f}  regions(ms) "
          f"{ {k.split('::')[1]: round(v, 1) for k, v in region.items()} }", flush=True)
    print(tables["by_cpu"].split("\n", 3)[-1][:4000], flush=True)
    return res


def load(args, device_map):
    path_given = Path(args.model).exists()
    m = AutoModelForCausalLM.from_pretrained(args.model, revision=None if path_given else args.revision,
                                             dtype=torch.float16 if DEV.type == "cuda" else torch.float32,
                                             attn_implementation="sdpa", device_map=device_map)
    return m.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=OLMOE_ID)
    ap.add_argument("--revision", default=OLMOE_REVISION)
    ap.add_argument("--prompts", type=Path, default=Path("data/prompts"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--warm", type=int, default=8, help="unmeasured steps before timing")
    ap.add_argument("--steps", type=int, default=40, help="timed steps per A/B variant")
    ap.add_argument("--profile-steps", type=int, default=5)
    ap.add_argument("--small-slots", type=int, default=8)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    out = {"env": environment(), "op_overhead": op_overhead(), "ab": [], "profile": []}
    print(json.dumps(out["env"], indent=1), flush=True)
    prompt = load_prompts(args.prompts)["wikitext"][0]
    n_pos = args.warm + max(args.steps, args.profile_steps)
    if n_pos > len(prompt):
        raise SystemExit(f"prompt has {len(prompt)} tokens, need {n_pos}")
    ids = torch.tensor([prompt], device=DEV)

    print("== resident model", flush=True)
    model = load(args, {"": DEV})
    out["ab"] += ab_timings("resident", model, ids, args)
    out["profile"].append(profile_model("resident", model, ids, args, args.out_dir))
    del model
    torch.cuda.empty_cache() if DEV.type == "cuda" else None

    print("== offload engine", flush=True)
    model = load(args, {"": "cpu"})
    n_exp = model.config.num_experts
    engine = OffloadEngine(model, OffloadConfig(slots_per_layer=n_exp), DEV)
    for slots in (n_exp, args.small_slots):
        engine.configure(OffloadConfig(slots_per_layer=slots))
        label = f"engine_s{slots}"
        out["ab"] += ab_timings(label, model, ids, args, engine=engine)
        out["profile"].append(profile_model(label, model, ids, args, args.out_dir, engine=engine))

    (args.out_dir / "profile.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out_dir}/profile.json, ops_*.txt, trace_*.json")


if __name__ == "__main__":
    main()
