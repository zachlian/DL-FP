"""Resumable multi-connection download for large files (used for ETH3D, 49 GB).

Bytes already in <out> are kept; the rest is split into N ranges downloaded in parallel
into <out>.partK files, then appended to <out>. Re-running resumes every part.

    python scripts/download_parallel.py URL OUT --conn 4
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request

CHUNK = 1 << 20


def total_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url, part_path, start, end, progress, idx):
    """Download bytes [start, end] into part_path, resuming and retrying on errors."""
    while True:
        have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        if start + have > end:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part_path, "ab") as f:
                while True:
                    buf = r.read(CHUNK)
                    if not buf:
                        break
                    f.write(buf)
                    progress[idx] += len(buf)
        except Exception as e:  # connection reset, timeout ... wait and resume
            print(f"part {idx}: {e!r}, retrying in 15 s", flush=True)
            time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--conn", type=int, default=4)
    args = ap.parse_args()

    size = total_size(args.url)
    done = os.path.getsize(args.out) if os.path.exists(args.out) else 0
    remaining = size - done
    print(f"total {size / 2**30:.2f} GB, already {done / 2**30:.2f} GB", flush=True)
    if remaining <= 0:
        return

    step = -(-remaining // args.conn)
    ranges = [(done + k * step, min(size, done + (k + 1) * step) - 1) for k in range(args.conn)]
    progress = [0] * args.conn
    threads = []
    for k, (s, e) in enumerate(ranges):
        part = f"{args.out}.part{k}"
        if os.path.exists(part):
            progress[k] = os.path.getsize(part)
        t = threading.Thread(target=fetch_range, args=(args.url, part, s, e, progress, k), daemon=True)
        t.start()
        threads.append(t)

    t0, last = time.time(), sum(progress)
    while any(t.is_alive() for t in threads):
        time.sleep(30)
        now = sum(progress)
        speed = (now - last) / 30
        last = now
        eta = (remaining - now) / speed / 60 if speed > 0 else float("inf")
        print(f"{(done + now) / 2**30:6.2f} / {size / 2**30:.2f} GB  {speed / 2**20:5.2f} MB/s  ETA {eta:6.0f} min",
              flush=True)

    # append parts in order, then delete them
    with open(args.out, "ab") as f:
        for k in range(args.conn):
            part = f"{args.out}.part{k}"
            with open(part, "rb") as p:
                while True:
                    buf = p.read(64 * CHUNK)
                    if not buf:
                        break
                    f.write(buf)
            os.remove(part)
    final = os.path.getsize(args.out)
    print(f"done: {final} bytes (expected {size})", flush=True)
    sys.exit(0 if final == size else 1)


if __name__ == "__main__":
    main()
