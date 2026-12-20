"""Record hardware and software details for a result file.

Works on CPU-only machines (GPU fields become null). Run on the HPC node
inside the Slurm job so the record reflects the node that produced the results.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
from pathlib import Path


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def gather() -> dict:
    info: dict = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_total_mem_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            )
    except ImportError:
        info["torch"] = None

    smi = _run(
        ["nvidia-smi", "--query-gpu=name,driver_version,pcie.link.gen.max,pcie.link.width.max",
         "--format=csv,noheader"]
    )
    info["nvidia_smi"] = smi
    info["host_mem_total_gb"] = _host_mem_gb()
    return info


def _host_mem_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1e6, 2)
    except OSError:
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(gather(), indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
