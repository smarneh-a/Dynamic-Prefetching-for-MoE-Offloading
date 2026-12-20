"""Host<->GPU copy bandwidth and copy/compute overlap on this node (input to the cost model).

Measures, with CUDA events:
- host-to-device and device-to-host bandwidth for pinned and pageable host memory, at the
  size of one OLMoE expert in fp16 and fp32 and at larger sizes;
- overlap: an expert-sized copy stream running next to a matmul stream, compared with
  running each alone. overlap = (t_copy + t_mm - t_both) / min(t_copy, t_mm), 1 = perfect.

    python scripts/bench_pcie.py --out results/pcie.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

EXPERT_NUMEL = 3 * 1024 * 2048  # OLMoE expert: gate, up, down projections
SIZES = {"expert_fp16": EXPERT_NUMEL * 2, "expert_fp32": EXPERT_NUMEL * 4,
         "64MiB": 64 * 2**20, "256MiB": 256 * 2**20, "1GiB": 2**30}


def time_ms(fn, reps: int, stream=None) -> float:
    stream = stream or torch.cuda.current_stream()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record(stream)
    for _ in range(reps):
        fn()
    end.record(stream)
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def bandwidth() -> list[dict]:
    rows = []
    for name, nbytes in SIZES.items():
        reps = max(5, min(200, (4 * 2**30) // nbytes))
        dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        for pinned in (True, False):
            host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pinned)
            h2d = time_ms(lambda: dev.copy_(host, non_blocking=pinned), reps)
            d2h = time_ms(lambda: host.copy_(dev, non_blocking=pinned), reps)
            rows.append({"size": name, "bytes": nbytes, "pinned": pinned,
                         "h2d_ms": h2d, "h2d_gbps": nbytes / h2d / 1e6,
                         "d2h_ms": d2h, "d2h_gbps": nbytes / d2h / 1e6})
            print(f"{name:12s} pinned={pinned!s:5s}  H2D {nbytes / h2d / 1e6:6.2f} GB/s ({h2d:7.3f} ms)  "
                  f"D2H {nbytes / d2h / 1e6:6.2f} GB/s", flush=True)
            del host
    return rows


def overlap(dtype: torch.dtype) -> dict:
    """Copy 8 experts while the compute stream runs matmuls of roughly the same duration."""
    numel = EXPERT_NUMEL
    host = torch.empty((8, numel), dtype=dtype, pin_memory=True)
    dev = torch.empty((8, numel), dtype=dtype, device="cuda")
    copy_stream = torch.cuda.Stream()

    def copies():
        with torch.cuda.stream(copy_stream):
            for i in range(8):
                dev[i].copy_(host[i], non_blocking=True)

    t_copy = time_ms(copies, 10, copy_stream)
    a = torch.randn(4096, 4096, device="cuda", dtype=dtype)
    n_mm = 1
    while True:  # size the compute work to about the copy time
        t_mm = time_ms(lambda: [a @ a for _ in range(n_mm)], 10)
        if t_mm >= t_copy or n_mm > 1000:
            break
        n_mm *= 2

    cur = torch.cuda.current_stream()

    def both():  # each repetition: copies and matmuls start together, next starts when both end
        copy_stream.wait_stream(cur)
        copies()
        for _ in range(n_mm):
            a @ a
        cur.wait_stream(copy_stream)
    both()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        both()
    end.record()
    torch.cuda.synchronize()
    t_both = start.elapsed_time(end) / 10
    ov = (t_copy + t_mm - t_both) / min(t_copy, t_mm)
    print(f"overlap {str(dtype):14s} copy {t_copy:.2f} ms, matmul {t_mm:.2f} ms, both {t_both:.2f} ms -> {ov:.2f}")
    return {"dtype": str(dtype), "copy_ms_8_experts": t_copy, "matmul_ms": t_mm, "both_ms": t_both, "overlap": ov}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "bandwidth": bandwidth(), "overlap": [overlap(torch.float16), overlap(torch.float32)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
