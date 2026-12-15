# GPU4 benchmark — 2026-12-15

Source commit: `1dc0534c7e196fb8d22dc11f2dbfda9256a61b7c` (this results commit only adds benchmark artifacts).

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, bundled CPU backend. Each case was run in a separate Slurm allocation, with one warmup and five measured trials per mode. NumPy 2.5.5 was supplied via `PYTHONPATH` to accelerate reference validation. Each allocation built the project, passed the scheduler test, and passed all 20 smoke case/mode combinations. Each benchmark trial returned AC against the FP64 reference. Run exit status was 0 for each allocation.

Commands (from the checkout; one case per invocation):

```bash
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" bash scripts/bench.sh all R14
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" bash scripts/bench.sh all A01
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" bash scripts/bench.sh all A05
```

Median solver `TIME_MS` in milliseconds:

| Case | CPU | GPU resident | Hybrid fixed | Hybrid adaptive |
| --- | ---: | ---: | ---: | ---: |
| R14 (256×256×256, 10 steps) | 317.428015 | 1.919903 | 321.548354 | 289.178839 |
| A01 (1024×1024×32, 10 steps) | 1197.703351 | 3.581195 | 675.704532 | 794.313212 |
| A05 (1024×32×1024, 10 steps) | 1173.906497 | 3.630535 | 654.575426 | 787.001081 |

GPU-resident timing excludes the one-time upload/download, whereas hybrid timing includes per-step staging and transfers. These solver timings are therefore not end-to-end comparisons; process wall times and component metrics are available in the CSV files. The GPU-only baseline is the repository's one-step resident CUDA kernel, not the upstream optimized multi-step dispatcher.

Raw logs and per-trial CSVs:

- R14: `20261215_142123_all_iWIcnX/`
- A01: `20261215_141913_all_l0S81a/`
- A05: `20261215_142007_all_bBxNxj/`

Earlier attempts exceeded GPU4's allocation limits or timed out with the non-NumPy validator; they are not included in these completed runs. No course judge was submitted.
