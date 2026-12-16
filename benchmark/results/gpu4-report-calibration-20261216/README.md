# GPU4 fixed report calibration screen — 2026-12-16

Source commit: `c2e92e6fb668886c376625b60a63b7c5369e3e5a`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Two separate Slurm allocations requested 96 GiB RAM and `/tmp` tmpfs scratch; both built successfully, passed both CTest tests and exited 0. No course judge was submitted.

```bash
CPUS=2 TEAM_MEM=96G TEAM_SCRATCH=/tmp bash scripts/bench.sh team report
```

Each allocation passed 32 full-FP64 small smoke rows, then ran a warmup pair and **one scored pair**. Both cases use ten steps, T=2 and a 32,598,130,688-byte device-buffer cap. Larger outputs passed sampled FP64 at selected interior, boundary, and seam points—not full-grid verification.

| Dataset | Mode | READY_MS | Solver TIME_MS | Process wall ms |
| --- | --- | ---: | ---: | ---: |
| FIT30 (1024×1024×1935) | GPU resident | 3955.466 | 133.874 | 22388.055 |
| FIT30 | Hybrid, 1 CPU plane | 4068.990 | 146.381 | 22199.768 |
| EDGE31 (1024×1024×2007) | GPU team tail | 5926.934 | 1432.080 | 26065.984 |
| EDGE31 | Hybrid, 65 CPU planes | 5853.841 | 1180.991 | 24598.280 |

GPU/Hybrid READY_MS was 0.9721× for FIT30 and 1.0125× for EDGE31. One scored pair per case is an initial calibration screen, not proof of a stable difference or a validated deployed scheduler. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes CUDA context creation, file I/O and offline tuning; process wall includes startup and file I/O. Non-loop ready time is not pure transfer time.

FIT30 is the resident-fit negative control; EDGE31's specified full FP32 U/V double-buffer layout exceeds CUDA-reported total VRAM. This does not prove all GPU algorithms require that memory. Per the repository's calibration/held-out protocol, OVER34 was **not run**, and no held-out result or continuous crossover interval is claimed.

Raw plans, logs and CSVs:

- FIT30: `20261216_162842_team_report_fit_p1_TsiYxc/`
- EDGE31: `20261216_163054_team_report_edge_p1_3jDyAV/`
