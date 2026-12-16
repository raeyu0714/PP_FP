# GPU4 R14 capped out-of-core benchmark — 2026-12-16

Source commit: `29f63c6b61a7c83be52180e6640c5bcd71431365`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, bundled CPU backend. NumPy 2.5.5 was supplied via `PYTHONPATH`. Each cap ran in a separate allocation; each built successfully, passed both CTest tests and exited 0. No course judge was submitted.

```bash
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" \
  PPFP_OOC_BYTES=67108864 WALLTIME=00:05:00 bash scripts/bench.sh ooc R14
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" \
  PPFP_OOC_BYTES=33554432 WALLTIME=00:05:00 bash scripts/bench.sh ooc R14
```

R14 is 256³ with 10 steps. One warmup and five rotated measured trials per mode. Both smoke suites (10 case/mode combinations each) and all 20 benchmark trials passed FP64 validation; GPU-resident and GPU-OOC FP32 outputs shared a SHA-256 digest within each case and across trials. Slab counts, allocated device bytes, transfer bytes and work coverage were checked by the benchmark.

| OOC cap | GPU resident median solver | GPU-OOC median solver | GPU resident median process | GPU-OOC median process | OOC slabs / step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 MiB | 1.961522 ms | 298.895671 ms | 343.691519 ms | 688.983578 ms | 5 |
| 32 MiB | 1.949272 ms | 302.956108 ms | 353.090780 ms | 703.345380 ms | 9 |

The GPU-resident solver time excludes one-time upload and download; OOC solver time includes per-step streaming and waits. Process wall time includes startup, input/output and setup. The caps restrict requested device slab buffers, not total GPU or host memory. This is a serial, single-stream pageable baseline, not an optimized pipeline. R14 fits in GPU memory; these forced splits do **not** establish performance on a genuinely larger-than-GPU-memory input. GPU-resident uses this repository's kernel, not the upstream optimized multi-step dispatcher.

Raw logs and per-trial CSVs:

- 64 MiB: `20261216_124355_ooc_0eApuJ/`
- 32 MiB: `20261216_124417_ooc_82tjdD/`
