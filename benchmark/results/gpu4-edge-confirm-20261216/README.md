# GPU4 EDGE31 confirmation pairs — 2026-12-16

Source commit: `5831de8ed4a399af0c2eb1a55e41bfd668c363f4`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Two separate Slurm allocations requested 96 GiB RAM and `/tmp` tmpfs scratch; both built successfully, passed both CTest tests and exited 0. No course judge was submitted.

```bash
CPUS=2 TEAM_MEM=96G TEAM_SCRATCH=/tmp bash scripts/bench.sh team report edge-confirm
```

Each allocation passed 32 full-FP64 small smoke rows, then ran a warmup pair and one scored pair. The fixed workload is EDGE31, 1024×1024×2007, 10 steps, T=2 for both modes, 65 CPU planes for hybrid, and a 32,598,130,688-byte device-buffer cap. The 33,671,872,512-byte full FP32 U/V double-buffer layout exceeds CUDA-reported total VRAM of 33,670,758,400 bytes; this does not prove all GPU algorithms require that memory.

| Pair | Scored order | GPU tail READY_MS | Hybrid READY_MS | GPU tail / Hybrid |
| --- | --- | ---: | ---: | ---: |
| 4 | Hybrid, GPU tail | 5849.924283 | 5725.707565 | 1.021695× |
| 5 | GPU tail, Hybrid | 5873.437312 | 5667.432136 | 1.036349× |

Large outputs passed **SAMPLE_FP64** checks at selected interior, boundary, and seam points—not full-grid verification. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes CUDA context creation, file I/O and offline tuning. Process wall includes startup and file I/O; non-loop ready time is not pure transfer time.

Together with the two earlier fixed ten-step pairs in [`gpu4-physical-ten-20261216`](../gpu4-physical-ten-20261216/) and the EDGE31 calibration pair in [`gpu4-report-calibration-20261216`](../gpu4-report-calibration-20261216/), the five paired GPU-tail/Hybrid READY_MS ratios have median 1.036349× and range 1.012486–1.145817×; all five favored hybrid. These runs span different source commits and allocations. The finding is specific to this workload and the tested GPU-tail implementation, not a general GPU-versus-hybrid claim. OVER34 remains held out and was not measured here.

Raw plans, logs and CSVs:

- Pair 4: `20261216_170451_team_report_edge_confirm_p4_8jVVeK/`
- Pair 5: `20261216_170724_team_report_edge_confirm_p5_Fy9LeV/`
