# GPU4 single CPU point paired benchmark — 2026-12-15

Source commit: `2aac4b2bb21ca779871415139a4554bea092f628`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, bundled CPU backend. Each case ran in a separate Slurm allocation, using NumPy 2.5.5 for validation. Each allocation built the project, passed the scheduler test, passed all ten smoke case/mode combinations, and passed the independent R14 10-step FP64 check for GPU and hybrid-point. Each exited 0.

Commands (from the checkout):

```bash
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" bash scripts/bench.sh point R14
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" bash scripts/bench.sh point P512
```

Three alternating pairs per case; target GPU solver time 12 seconds per trial. GPU-only and hybrid-point use identical calibrated step counts within each case. The paired speed ratio is GPU solver time / hybrid-point solver time; greater than one favors hybrid.

| Case | Steps | Median ratio | Range | Median GPU minus hybrid |
| --- | ---: | ---: | ---: | ---: |
| R14 (256³) | 68,485 | 0.941237× | 0.939228–0.943138× | −747.2615 ms |
| P512 (512³) | 8,524 | 1.009113× | 1.008442–1.010411× | +108.3045 ms |

**Correctness limitation:** Long-run rows are `TIMED_ONLY`, not FP64-validated. The benchmark checks output size for both modes and point ownership and transfer counts for hybrid-point, but does not compare long-run numerical values to a reference. The independent 10-step FP64 check was on R14 only, not P512. Accordingly, the small P512 timing advantage is not evidence of an independently validated correct long-run speedup.

Solver times exclude one-time initialization and final gather; process times and individual metrics are in the CSVs. The GPU-only baseline is the repository's resident kernel, not the upstream optimized multi-step dispatcher.

Raw logs and per-trial CSVs:

- R14: `20261215_153402_point_WYzYIj/`
- P512: `20261215_153531_point_P3RUIY/`

No course judge was submitted.
