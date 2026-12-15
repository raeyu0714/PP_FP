# GPU4 resident halo depth sweep — 2026-12-15

Source commit: `51c99efa1228da1291e8e14722c3215b944bf3af`. The results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, bundled CPU backend. Each shape ran in a separate Slurm allocation, with one warmup and five measured trials per mode. NumPy 2.5.5 was supplied via `PYTHONPATH` to accelerate reference validation. Each allocation built the project, passed the scheduler test, and passed all 15 smoke case/mode combinations. Each benchmark trial returned AC against the FP64 reference, with halo-byte and work-coverage checks. Each allocation exited 0.

Commands (from the checkout; one case per invocation):

```bash
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" bash scripts/bench.sh halo Z128
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" bash scripts/bench.sh halo R14
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" bash scripts/bench.sh halo Z512
```

Median solver `TIME_MS`, milliseconds (ten steps, 256×256 XY, default CPU split):

| Case | GPU resident | Halo sync | Halo overlap | Sync / overlap |
| --- | ---: | ---: | ---: | ---: |
| Z128 | 0.989976 | 16.579321 | 16.233049 | 1.0213× |
| R14 (Z256) | 1.906262 | 32.944061 | 32.657350 | 1.0088× |
| Z512 | 3.625045 | 65.637242 | 65.850263 | 0.9968× |

Overlap reduced observed host halo wait in this run, but the end-to-end solver speed difference was small and Z512 overlap was slightly slower. CPU interior dominated the hybrid timings. These are one set of measurements, not evidence that the small differences are stable. GPU and halo solver times exclude one-time initialization and final gather; process wall times and component metrics are in the CSV files. Component times overlap and must not be summed as elapsed wall time. GPU-only is this repository's resident kernel, not the upstream optimized multi-step dispatcher.

Raw logs and per-trial CSVs:

- Z128: `20261215_143713_halo_22NWZm/`
- R14: `20261215_143735_halo_F2aGqk/`
- Z512: `20261215_143757_halo_ukHI5U/`

No course judge was submitted.
