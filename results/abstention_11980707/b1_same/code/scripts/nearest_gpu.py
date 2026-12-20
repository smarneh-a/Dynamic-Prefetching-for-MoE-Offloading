"""Print the visible GPU index that shares the most PCIe path with visible GPU 0, from
`nvidia-smi topo -m` (PIX: same PCIe switch > PXB > PHB > NODE: same CPU socket > SYS).
Experiment E puts its competing traffic there.

    python scripts/nearest_gpu.py            # e.g. prints 1
    python scripts/nearest_gpu.py --explain  # also prints the link type to each GPU
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

RANK = {"NV": 0, "PIX": 1, "PXB": 2, "PHB": 3, "NODE": 4, "SYS": 5}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")  # nvidia-smi underlines the header even when piped
GPU_COL = re.compile(r"GPU\d+$")


def link_rank(code: str) -> int:
    if code.startswith("NV"):
        return RANK["NV"]
    return RANK.get(code, 9)


def parse_topo(text: str) -> dict[int, dict[int, str]]:
    """{gpu: {other gpu: link code}} for physical GPU indices. The header is the first line
    that starts with GPU0 and is not GPU0's own row (whose next field is its "X")."""
    lines = [ANSI.sub("", l).rstrip() for l in text.splitlines()]
    lines = [l for l in lines if l.strip()]
    header = next(l for l in lines if l.split()[0] == "GPU0" and (len(l.split()) < 2 or l.split()[1] != "X"))
    cols = []  # GPU columns come first; later ones (NIC0, CPU Affinity, ..., GPU NUMA ID) are not links
    for c in header.split():
        if not GPU_COL.match(c):
            break
        cols.append(c)
    out = {}
    for l in lines:
        if l is header:
            continue
        parts = l.split()
        if parts and GPU_COL.match(parts[0]) and len(parts) > len(cols):
            g = int(parts[0][3:])
            out[g] = {int(c[3:]): parts[1 + i] for i, c in enumerate(cols)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topo-file", help="read the matrix from a file instead of running nvidia-smi (tests)")
    ap.add_argument("--explain", action="store_true")
    args = ap.parse_args()
    if args.topo_file:
        text = open(args.topo_file).read()
    else:
        text = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
    visible = [int(x) for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip().isdigit()]
    topo = parse_topo(text)
    if not visible:
        visible = sorted(topo)
    me = visible[0]
    others = [(link_rank(topo[me][g]), i, g) for i, g in enumerate(visible) if g != me and g in topo.get(me, {})]
    if not others:
        print("no other visible GPU", file=sys.stderr)
        sys.exit(1)
    if args.explain:
        for _, i, g in sorted(others):
            print(f"visible {i} (GPU{g}): {topo[me][g]}", file=sys.stderr)
    print(min(others)[1])


if __name__ == "__main__":
    main()
