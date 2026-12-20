"""Competing PCIe traffic for experiments E and G: copies pinned host memory to one GPU,
nonstop, for a share (--duty) of every period, or in bursts (--on-s / --off-s), and logs
the bandwidth it gets.

    python scripts/pcie_load.py --device 1 --duty 1.0 --seconds 20000
    python scripts/pcie_load.py --device 1 --on-s 20 --off-s 20 --seconds 20000   # bursts

Prints "ready" once copying, the achieved GB/s every 10 s, and a summary when stopped
(SIGTERM/SIGINT, or after --seconds). In burst mode it also prints one line per switch,
"phase on <epoch s>" / "phase off <epoch s>" (time.time(), the clock of the runner's
t_wall column), so decode steps can be assigned to bursts afterwards; with --phase-log
the same lines also go to a file.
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
    ap.add_argument("--on-s", type=float, default=0.0, help="burst mode: seconds of nonstop copying per burst")
    ap.add_argument("--off-s", type=float, default=0.0, help="burst mode: seconds of silence between bursts")
    ap.add_argument("--phase-log", help="burst mode: also write the phase switches to this file")
    ap.add_argument("--chunk-mb", type=int, default=64, help="size of each copy")
    ap.add_argument("--seconds", type=float, default=3600.0, help="stop after this long at the latest")
    args = ap.parse_args()
    if not 0 < args.duty <= 1:
        raise SystemExit("--duty must be in (0, 1]")
    burst = args.on_s > 0
    if burst and args.off_s <= 0:
        raise SystemExit("burst mode needs --on-s > 0 and --off-s > 0")
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    dev = torch.device("cuda", args.device)
    nbytes = args.chunk_mb * 2**20
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    stream = torch.cuda.Stream(dev)
    if burst:  # copy nonstop for on_s, then pause for off_s
        period, busy = args.on_s + args.off_s, args.on_s
    else:
        period, busy = args.period_ms / 1e3, args.duty * args.period_ms / 1e3
    phase_file = open(args.phase_log, "a") if (burst and args.phase_log) else None

    def phase(name: str) -> None:
        line = f"phase {name} {time.time():.3f}"
        print(line, flush=True)
        if phase_file:
            phase_file.write(line + "\n")
            phase_file.flush()

    start = last = time.perf_counter()
    total = window = 0
    ready = False
    while not stop and time.perf_counter() - start < args.seconds:
        t0 = time.perf_counter()
        if burst:
            phase("on")
        while not stop and time.perf_counter() - t0 < busy:
            with torch.cuda.stream(stream):
                buf.copy_(host, non_blocking=True)
            stream.synchronize()
            total += nbytes
            window += nbytes
            if not ready:
                mode = f"bursts {args.on_s:g} s on / {args.off_s:g} s off" if burst else f"duty {args.duty}"
                print(f"ready: copying {args.chunk_mb} MB chunks to cuda:{args.device}, {mode}", flush=True)
                ready = True
        if burst and not stop:
            phase("off")
        rest = period - (time.perf_counter() - t0)
        while rest > 0 and not stop:  # sleep in short pieces so a stop signal ends the pause
            time.sleep(min(rest, 0.5))
            rest = period - (time.perf_counter() - t0)
        now = time.perf_counter()
        if now - last >= 10:
            print(f"{now - start:8.0f} s  {window / (now - last) / 1e9:6.2f} GB/s", flush=True)
            last, window = now, 0
    elapsed = time.perf_counter() - start
    print(f"stopped after {elapsed:.0f} s: {total / 2**30:.1f} GiB copied, {total / elapsed / 1e9:.2f} GB/s average",
          flush=True)
    if phase_file:
        phase_file.close()


if __name__ == "__main__":
    main()
