# GPU4 locked 10-step physical overflow screen — 2026-12-16

Source commit: `e1003eb6649f30807a3ad1c3fa00659d4b389984`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Two separate Slurm allocations requested 96 GiB RAM and `/tmp` tmpfs scratch; both built successfully, passed both CTest tests and exited 0. No course judge was submitted.

```bash
CPUS=2 TEAM_MEM=96G TEAM_SCRATCH=/tmp bash scripts/bench.sh team ten
```

Each allocation first passed 32 full-FP64 small smoke rows, then ran a warmup pair and one scored pair; the second allocation reversed scored order. Fixed workload: 1024×1024×2007, 10 steps, T=2 for both modes, 65 CPU planes for hybrid, and a 32,598,130,688-byte device-buffer cap. The 33,671,872,512-byte full FP32 U/V double-buffer layout exceeds CUDA-reported total VRAM of 33,670,758,400 bytes. This is overflow of this specified layout, not proof that all GPU algorithms require that much memory.

| Allocation | Mode | READY_MS | Solver TIME_MS | Process wall ms |
| --- | --- | ---: | ---: | ---: |
| 424953 | GPU team tail | 6383.070 | 1724.377 | 25957.950 |
| 424953 | Hybrid team | 5570.757 | 1019.572 | 24665.514 |
| 424968 | GPU team tail | 6096.428 | 1400.676 | 25105.303 |
| 424968 | Hybrid team | 5689.137 | 1026.535 | 24638.661 |

Paired GPU-tail/Hybrid READY_MS was 1.1458× and 1.0716× respectively. Hybrid was faster in both scored pairs, but **two pairs are only an initial screen**, not sufficient to establish stable acceleration or generalize across workloads. Both large outputs in each allocation passed sampled FP64 at selected interior, boundary, and seam points—not full-grid validation. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes CUDA context creation, file I/O and offline tuning; process wall includes startup and file I/O. Non-loop ready time is not pure transfer time. Phase metrics and order are preserved in CSV and logs.

Raw plans, logs and CSVs:

- Pair 1: `20261216_153030_team_ten_p1_R21DGi/`
- Pair 2: `20261216_153254_team_ten_p2_txZOfm/`
