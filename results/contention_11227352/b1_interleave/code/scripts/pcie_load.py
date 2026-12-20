"""Competing PCIe traffic for experiment E: copies pinned host memory to one GPU, nonstop
or for a share (--duty) of every period, and logs the bandwidth it gets.

    python scripts/pcie_load.py --device 1 --duty 1.0 --seconds 20000

Prints "ready" once copying, the achieved GB/s every 10 s, and a summary when stopped
(SIGTERM/SIGINT, or after --seconds).
"""
from __future__ import annotations

import argparse
import signal
import time

import torch

stop = False


def on_signal(signum, frame):
    global stop
    stop = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, required=True, help="GPU index among the visible devices")
    ap.add_argument("--duty", type=float, default=1.0, help="share of each period spent copying (0-1]")
    ap.add_argument("--period-ms", type=float, default=100.0)
    ap.add_argument("--chunk-mb", type=int, default=64, help="size of each copy")
    ap.add_argument("--seconds", type=float, default=3600.0, help="stop after this long at the latest")
    args = ap.parse_args()
    if not 0 < args.duty <= 1:
        raise SystemExit("--duty must be in (0, 1]")
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    dev = torch.device("cuda", args.device)
    nbytes = args.chunk_mb * 2**20
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    stream = torch.cuda.Stream(dev)
    period, busy = args.period_ms / 1e3, args.duty * args.period_ms / 1e3
    start = last = time.perf_counter()
    total = window = 0
    ready = False
    while not stop and time.perf_counter() - start < args.seconds:
        t0 = time.perf_counter()
        while not stop and time.perf_counter() - t0 < busy:
            with torch.cuda.stream(stream):
                buf.copy_(host, non_blocking=True)
            stream.synchronize()
            total += nbytes
            window += nbytes
            if not ready:
                print(f"ready: copying {args.chunk_mb} MB chunks to cuda:{args.device}, duty {args.duty}", flush=True)
                ready = True
        rest = period - (time.perf_counter() - t0)
        if rest > 0 and not stop:
            time.sleep(rest)
        now = time.perf_counter()
        if now - last >= 10:
            print(f"{now - start:8.0f} s  {window / (now - last) / 1e9:6.2f} GB/s", flush=True)
            last, window = now, 0
    elapsed = time.perf_counter() - start
    print(f"stopped after {elapsed:.0f} s: {total / 2**30:.1f} GiB copied, {total / elapsed / 1e9:.2f} GB/s average",
          flush=True)


if __name__ == "__main__":
    main()
