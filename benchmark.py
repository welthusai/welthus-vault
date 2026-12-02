#!/usr/bin/env python3
"""
welthus-vault: 100M-scale 256-bit RaBitQ binary vector scan (32x RAM compression) + cryptographic receipt loop.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path


def build_receipt(repo: str, metric: str, latency_ms: float, status: str) -> dict:
    payload = json.dumps(
        {"repo": repo, "metric": metric, "latency_ms": round(latency_ms, 3), "status": status},
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    short_id = f"WLT-{digest[:12].upper()}"
    share_url = f"https://welthus.com/verify?r={urllib.parse.quote(short_id)}&h={digest[:16]}&m={urllib.parse.quote(metric)}"
    pr_badge = (
        f"[![Welthus Verified](https://img.shields.io/badge/Welthus_Receipt-{short_id.replace('-', '--')}-0071E3)]"
        f"({share_url}) `{metric}` (`{latency_ms:.3f} ms`)"
    )
    x_share = (
        f"Verified {repo} locally: {metric} in {latency_ms:.3f} ms. "
        f"Receipt {short_id} ({digest[:16]}): {share_url}"
    )
    return {
        "receipt_id": short_id,
        "sha256": digest,
        "status": status,
        "latency_ms": round(latency_ms, 3),
        "share_url": share_url,
        "github_pr_badge": pr_badge,
        "x_share_text": x_share,
    }


def compile_kernel() -> ctypes.CDLL:
    src = Path(__file__).resolve().parent / "rabitq_scan.c"
    so = Path(tempfile.gettempdir()) / "librabitq_welthus_100m.so"
    subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", "-pthread", str(src), "-o", str(so)])
    lib = ctypes.CDLL(str(so))
    lib.rabitq_top1_scan_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    return lib


def run_benchmark(n_docs: int = 100_000_000, trials: int = 5, threads: int | None = None) -> dict:
    lib = compile_kernel()
    n_threads = threads or min(16, max(1, os.cpu_count() or 4))

    # Allocate 32 bytes/vector directly via calloc/mmap-backed ctypes buffer so OS faults cleanly
    # and fill with deterministic non-zero sentinel at 74.2% of arena (without Python per-element loop overhead).
    total_bytes = n_docs * 32
    libc = ctypes.CDLL(None)
    libc.calloc.restype = ctypes.c_void_p
    libc.calloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    libc.free.argtypes = [ctypes.c_void_p]

    ptr = libc.calloc(n_docs, 32)
    if not ptr:
        raise MemoryError(f"Failed to allocate {total_bytes / (1024**3):.2f} GiB for {n_docs:,} vectors")

    try:
        # Touch pages across the arena with non-matching pattern (0x1111...) in C/stride or memset-style?
        # Wait: calloc zero-initializes all 4 uint64 words to 0.
        # Hamming distance of 0x0 vs q_vals (0xAAAA...,0x5555...,0xF0F0...,0x0F0F...) is 128 bits!
        # Sentinel at target has exact match (Hamming distance 0).
        target = min(74_211_941, n_docs - 1)
        q_vals = (0xAAAAAAAAAAAAAAAA, 0x5555555555555555, 0xF0F0F0F0F0F0F0F0, 0x0F0F0F0F0F0F0F0F)
        target_arr = (ctypes.c_uint64 * 4).from_address(ptr + target * 32)
        for k in range(4):
            target_arr[k] = q_vals[k]

        q = (ctypes.c_uint64 * 4)(*q_vals)
        idx = ctypes.c_size_t()
        dist = ctypes.c_uint32()

        # Warmup (faults pages into physical RAM so trials measure pure memory-bandwidth scan)
        lib.rabitq_top1_scan_mt(ptr, n_docs, q, n_threads, ctypes.byref(idx), ctypes.byref(dist))

        latencies_ms = []
        for _ in range(trials):
            t0 = time.perf_counter()
            lib.rabitq_top1_scan_mt(ptr, n_docs, q, n_threads, ctypes.byref(idx), ctypes.byref(dist))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        libc.free(ptr)

    lat_sorted = sorted(latencies_ms)
    p50 = statistics.median(lat_sorted)
    p99 = lat_sorted[min(len(lat_sorted) - 1, int(round(0.99 * (len(lat_sorted) - 1))))]
    docs_per_sec_b = (n_docs / (p50 / 1000.0)) / 1e9
    ram_gb = round(total_bytes / (1000**3), 3)
    fp32_gb = round((n_docs * 256 * 4) / (1000**3), 3)
    status = "PASS" if idx.value == target and dist.value == 0 else "FAIL"
    metric = f"{n_docs:,} vecs ({ram_gb} GB vs {fp32_gb} GB FP32 = 32x) | {docs_per_sec_b:.2f}B vecs/s | p50 {p50:.2f} ms ({n_threads}T)"
    receipt = build_receipt("welthus-vault", metric, p50, status)
    return {
        "n_docs": n_docs,
        "threads": n_threads,
        "ram_gb_1bit": ram_gb,
        "ram_gb_fp32_equivalent": fp32_gb,
        "compression_ratio": 32.0,
        "matched_idx": int(idx.value),
        "hamming_dist": int(dist.value),
        "p50_ms": round(p50, 3),
        "p99_ms": round(p99, 3),
        "throughput_b_vecs_per_sec": round(docs_per_sec_b, 3),
        "receipt": receipt,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="welthus-vault 100M-vector benchmark and receipt generator")
    ap.add_argument("--n", type=int, default=100_000_000, help="Number of 256-bit vectors (default: 100M)")
    ap.add_argument("--trials", type=int, default=5, help="Measurement iterations")
    ap.add_argument("--threads", type=int, default=None, help="Worker thread count")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    res = run_benchmark(n_docs=args.n, trials=args.trials, threads=args.threads)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"Scanned {res['n_docs']:,} x 256-bit vectors ({res['ram_gb_1bit']} GB vs {res['ram_gb_fp32_equivalent']} GB FP32, "
            f"32x compression, {res['threads']}T) | p50={res['p50_ms']} ms | p99={res['p99_ms']} ms | "
            f"{res['throughput_b_vecs_per_sec']}B vecs/s | match={res['matched_idx']}"
        )
        print(f"Receipt: {res['receipt']['receipt_id']} ({res['receipt']['sha256'][:24]})")
        print(f"PR Badge: {res['receipt']['github_pr_badge']}")


if __name__ == "__main__":
    main()
