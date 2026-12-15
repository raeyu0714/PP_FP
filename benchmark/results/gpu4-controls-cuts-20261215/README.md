# GPU4 P512 point controls and resident cut sweep — 2026-12-15

Source commit: `cbce13a86c3c48402c40551555ae36e87765461e`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, bundled CPU backend. NumPy 2.5.5 was supplied via `PYTHONPATH`. Each case ran in a separate Slurm allocation, built successfully, passed the scheduler and smoke tests, and exited 0. No course judge was submitted.

```bash
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" POINT_SECONDS=6 WALLTIME=00:05:00 bash scripts/bench.sh point-controls P512
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" WALLTIME=00:05:00 bash scripts/bench.sh cuts R14
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" WALLTIME=00:05:00 bash scripts/bench.sh cuts A01
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" WALLTIME=00:05:00 bash scripts/bench.sh cuts A05
```

## P512 point controls

Four modes, five balanced-order pairs, calibrated 4,262 steps with target GPU time of six seconds per trial. Median of paired first/second solver time ratios (greater than one means the second mode is faster):

| Pair | Median | Range |
| --- | ---: | ---: |
| GPU / GPU-point-batched | 1.004429× | 1.003296–1.004681× |
| GPU-point-batched / GPU-point-matched | 0.990203× | 0.990180–0.991285× |
| GPU-point-matched / hybrid-point | 0.993887× | 0.993275–0.994046× |
| GPU / hybrid-point | 0.988583× | 0.987546–0.989589× |

P512's 10-step independent FP64 check passed for all four modes. All 20 long-run results passed comparison against a same-step-count stock GPU FP32 anchor (`FP32_CLOSE`), which is **not** an independent FP64 verification of the long trajectory. In this run hybrid was slower than stock GPU; this does not establish a cause for the different result seen in the earlier commit, whose setup differs.

## Resident cut sweep

100 steps, one warmup, five rotated measured trials per mode. All 60 measured runs passed the FP64 reference and work-coverage checks. Median solver `TIME_MS` in milliseconds:

| Case | GPU | 1 CPU plane | 2 CPU planes | 4 CPU planes |
| --- | ---: | ---: | ---: | ---: |
| R14 | 17.505611 | 22.247194 | 25.354345 | 44.199005 |
| A01 | 34.462748 | 562.646153 | 941.654876 | 1692.288079 |
| A05 | 35.391033 | 38.156533 | 38.150822 | 44.450545 |

Solver times exclude one-time initialization and final gather; process times and overlapping component metrics are in the CSVs. Do not sum component metrics as wall time. GPU-only is this repository's resident kernel, not the upstream optimized multi-step dispatcher.

Raw logs and per-trial CSVs:

- R14 cuts: `20261215_172242_cuts_uoZVjg/`
- A01 cuts: `20261215_172315_cuts_eV5Lu1/`
- A05 cuts: `20261215_172452_cuts_p5MwYk/`
- P512 point controls: `20261215_172606_point-controls_3Rozsh/`

An initial P512 attempt failed while writing the reference due to the user's home quota; it is not included in the completed runs. Space was recovered by removing temporary directories left by earlier timed-out jobs, while preserving their logs.
