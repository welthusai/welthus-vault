# welthus-vault

1-bit RaBitQ asymmetric vector retrieval in zero-dependency C11 (`pthreads` + hardware `POPCNT`) and Python, with reproducible ANN-Benchmarks `SIFT1M` and 100M-vector memory benchmarks.

## Reproducible SIFT1M Head-to-Head vs FAISS HNSW

Evaluated on official ANN-Benchmarks `SIFT1M` (`1,000,000 x 128-D float32`, `1,000` queries against exact L2 groundtruth, isolated subprocess RSS measurement). Raw proof artifact: [`results/ANN_BENCHMARKS_SIFT1M_PROOF.json`](results/ANN_BENCHMARKS_SIFT1M_PROOF.json).

```bash
python3 benchmarks/run_ann_benchmarks_sift1m_rabitq_vs_faiss.py
```

| Engine | Index Memory (1M x 128-D) | Build Time | Recall@10 | p50 Latency | Notes |
|---|---:|---:|---:|---:|---|
| FAISS `IndexHNSWFlat` (`M=32`, `efSearch=64`) | `784.88 MiB` RSS | `773.08 s` | `97.03%` | `0.274 ms` | Graph index (`768 B/vec`) |
| FAISS `IndexHNSWFlat` (`M=32`, `efSearch=128`) | `784.88 MiB` RSS | `773.08 s` | `99.19%` | `0.506 ms` | Graph index (`768 B/vec`) |
| Welthus RaBitQ (`rerank_k=0`, pure 1-bit) | `22.89 MiB` (`62.45 MiB` RSS) | `1.69 s` | `24.04%` | `21.747 ms` | Pure 1-bit scan (`24 B/vec` w/ metadata) |
| Welthus RaBitQ (`rerank_k=500`) | `22.89 MiB` (`62.45 MiB` RSS) | `1.69 s` | `92.33%` | `21.226 ms` | `34.29x` smaller index vs FAISS |
| Welthus RaBitQ (`rerank_k=1000`) | `22.89 MiB` (`62.45 MiB` RSS) | `1.69 s` | `96.96%` | `20.765 ms` | `34.29x` smaller index vs FAISS |
| Welthus RaBitQ (`rerank_k=2000`) | `22.89 MiB` (`62.45 MiB` RSS) | `1.69 s` | `99.07%` | `18.945 ms` | Matches `ef128` recall at `34.3x` less index RAM |

### 100M-Vector Memory Compression Proof (128-D)

| Scale | Welthus 1-Bit Codes | Process RSS (with scan buffer) | FAISS HNSW `M=32` Est. | Compression vs FAISS HNSW | C11 Scan Latency |
|---|---:|---:|---:|---:|---:|
| `10,000,000` vectors | `152.59 MiB` | `229.67 MiB` | `7,324.22 MiB` | `48.0x` | `10.23 ms` (`977.5M vecs/s`) |
| `100,000,000` vectors | `1,525.88 MiB` | `1,811.02 MiB` (`1.81 GB`) | `73,242.19 MiB` (`73.2 GB`) | `48.0x` | `128.14 ms` (`780.4M vecs/s`) |

## One-Liner 100M-Vector 256-Bit Kernel Benchmark + Receipt

```bash
python3 benchmark.py --n 100000000
```

Every run allocates `N` 256-bit vectors (`32 B/vec`), compiles `rabitq_scan.c` (`-O3 -pthread`), verifies an exact deterministic match (`Hamming distance = 0`), and emits a SHA-256 verification receipt.

## Known Limitations

- Pure 1-bit scan without exact FP32 reranking (`rerank_k=0`) reaches `24.04%` Recall@10 on SIFT1M; achieving `96.96%` to `99.07%` Recall@10 requires pairing the 1-bit pre-filter with top-k FP32 rescoring (`rerank_k=1000..2000`) over resident or memory-mapped vectors.
- Graph HNSW (`FAISS`) achieves lower single-query p50 latency (`0.27 ms` to `0.51 ms`) than exhaustive linear 1-bit scans (`18.9 ms` to `21.7 ms` at 1M), trading `34.3x` to `48.0x` higher index memory footprint and `457x` slower build time (`773 s` vs `1.69 s`) for sub-millisecond graph traversal.

## Verification Receipt

```bash
python3 benchmark.py --n 100000000 --json
```
