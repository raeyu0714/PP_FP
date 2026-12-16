# GPU4 A05 direct halo DMA retest — 2026-12-16

Source commit: `83fdc5251c155058bee7285c2123477f1703c196`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, bundled CPU backend. NumPy 2.5.5 was supplied via `PYTHONPATH`. The allocation built successfully, passed the scheduler test, and exited 0. No course judge was submitted.

```bash
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" \
  WALLTIME=00:05:00 bash scripts/bench.sh halo-opt A05
```

All 20 four-mode smoke case/mode combinations passed, including the formerly failing `odd/halo-direct` case. A05 used 100 steps, two CPU planes, one warmup, and five rotated measured trials per mode. All 20 measured trials passed FP64 validation and halo work/traffic checks; direct reported zero timed pack and commit cost.

| Mode | Median solver TIME_MS | Median process wall time |
| --- | ---: | ---: |
| GPU resident | 35.093927 ms | 522.798628 ms |
| halo-overlap | 38.173997 ms | 685.598351 ms |
| halo-early | 36.131363 ms | 684.539164 ms |
| halo-direct | 36.045873 ms | 686.272495 ms |

Median paired halo-overlap/halo-early ratio was 1.0565× (range 1.0533–1.0734×). Median paired halo-early/halo-direct ratio was 1.0020× (range 0.9886–1.0051×), insufficient to establish a stable direct-mode advantage in this run. GPU-only was faster than all three halo variants in this comparison.

Solver times exclude one-time initialization and final gather. Direct page registration and unregistration are outside solver timing and included in process wall time. Process wall time includes additional program overhead such as input/output and allocations; it should not be interpreted as registration cost alone. Component metrics overlap and must not be added as wall time. GPU-only is this repository's resident kernel, not the upstream optimized multi-step dispatcher.

Raw logs and per-trial CSVs: `20261216_104451_halo-opt_rE5FKe/`.
