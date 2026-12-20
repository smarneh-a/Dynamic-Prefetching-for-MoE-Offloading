"""scripts/nearest_gpu.py on real `nvidia-smi topo -m` output from the cluster (the header is
underlined with escape codes even when piped) and on a mixed PIX/SYS topology."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "nearest_gpu.py"
sys.path.insert(0, str(SCRIPT.parent))
from nearest_gpu import parse_topo  # noqa: E402

# gpu-11-3, job 11227352 (node_state_neighbor.txt), byte for byte
GPU11 = (
    "\t\x1b[4mGPU0\tGPU1\tGPU2\tGPU3\tNIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
    "GPU0\t X \tPIX\tPIX\tPIX\tPIX\t0-25\t0\t\tN/A\n"
    "GPU1\tPIX\t X \tPIX\tPIX\tPIX\t0-25\t0\t\tN/A\n"
    "GPU2\tPIX\tPIX\t X \tPIX\tPIX\t0-25\t0\t\tN/A\n"
    "GPU3\tPIX\tPIX\tPIX\t X \tPIX\t0-25\t0\t\tN/A\n"
    "NIC0\tPIX\tPIX\tPIX\tPIX\t X \t\t\t\t\n"
    "\nLegend:\n\n  X    = Self\n"
    "  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)\n"
    "  PIX  = Connection traversing at most a single PCIe bridge\n"
    "\nNIC Legend:\n\n  NIC0: mlx5_0\n"
)
# gpu-10-1, job 10817340 (clusterinfo log)
GPU10 = (
    "\t\x1b[4mGPU0\tGPU1\tNIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
    "GPU0\t X \tNODE\tNODE\t0\t0\t\tN/A\n"
    "GPU1\tNODE\t X \tNODE\t\t1\t\tN/A\n"
    "NIC0\tNODE\tNODE\t X \t\t\t\t\n"
)
# two PCIe switches on two sockets, with the same escape codes
MIXED = (
    "\t\x1b[4mGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
    "GPU0\t X \tPIX\tSYS\tSYS\t0-25\t0\t\tN/A\n"
    "GPU1\tPIX\t X \tSYS\tSYS\t0-25\t0\t\tN/A\n"
    "GPU2\tSYS\tSYS\t X \tPIX\t26-51\t1\t\tN/A\n"
    "GPU3\tSYS\tSYS\tPIX\t X \t26-51\t1\t\tN/A\n"
)
ONE_GPU = "\t\x1b[4mGPU0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\nGPU0\t X \t0-25\t0\t\tN/A\n"


def run(topo: str, visible: str | None, tmp_path) -> subprocess.CompletedProcess:
    f = tmp_path / "topo.txt"
    f.write_text(topo, newline="")
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    return subprocess.run([sys.executable, str(SCRIPT), "--topo-file", str(f), "--explain"],
                          capture_output=True, text=True, env=env)


def test_parses_the_cluster_output():
    topo = parse_topo(GPU11)
    assert sorted(topo) == [0, 1, 2, 3]  # NIC0 is not a GPU; "GPU NUMA ID" is not a column
    assert topo[0] == {0: "X", 1: "PIX", 2: "PIX", 3: "PIX"}
    assert parse_topo(GPU10) == {0: {0: "X", 1: "NODE"}, 1: {0: "NODE", 1: "X"}}


@pytest.mark.parametrize("topo, visible, expected", [
    (GPU11, "0,1,2,3", "1"),   # job E's case: all PIX, first other GPU
    (GPU10, "0,1", "1"),       # 2-GPU node
    (MIXED, "0,1,2,3", "1"),   # PIX neighbour before the SYS ones
    (MIXED, "0,2,1", "2"),     # nearest is physical GPU 1 = visible index 2
    (MIXED, "2,0,3", "2"),     # our GPU is physical 2; its PIX partner 3 = visible index 2
    (MIXED, None, "1"),        # no CUDA_VISIBLE_DEVICES: all GPUs visible
])
def test_picks_the_nearest_visible_gpu(topo, visible, expected, tmp_path):
    r = run(topo, visible, tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == expected


def test_single_gpu_exits_with_error(tmp_path):
    r = run(ONE_GPU, "0", tmp_path)
    assert r.returncode == 1
    assert "no other visible GPU" in r.stderr
