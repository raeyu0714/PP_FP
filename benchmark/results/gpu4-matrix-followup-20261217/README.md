# GPU4 matrix follow-up — 2026-12-17

Source commit: `e004e6c3c0eb4f00d62758abe8b4a4e8ab1d521d`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Each mode used an independent five-minute Slurm allocation requesting 96 GiB RAM. All 36 planned jobs ran, built successfully, passed both CTest tests and exited 0; the matrix reports 36 PASS, no timeout/unavailable/missing rows and no comparison errors. No course judge was submitted.

```bash
PYTHONPATH="$HOME/pp-fp-runs/numpy-site" CPUS=2 TEAM_MEM=96G \
  TEAM_MATRIX_WALLTIME=00:05:00 bash scripts/bench.sh team matrix followup
```

This completes four F30 GPU-resident/Hybrid jobs, eight same-shape 12-step O64 FP64 spot-check jobs, and 24 original 32-step O64 confirmation jobs (three rotated sets per shape). The earlier ten-case screen was not included in these three confirmation sets. Modes ran in separate allocations; the matrix sets `OMP_PROC_BIND=false` for all modes.

## O64 32-step confirmation

Ratios below are medians of three per-set paired READY_MS ratios. Greater than one means dynamic is faster. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes input generation, CUDA context creation and file I/O. Loop and process scopes are separate in `matrix.csv`.

| Shape | GPU tail / dynamic | Fixed33 / dynamic | Per-set GPU tail / dynamic | Per-set fixed33 / dynamic |
| --- | ---: | ---: | --- | --- |
| O64A | 1.13890× | 1.02091× | 1.13890, 1.13771, 1.13979 | 1.02091, 1.02718, 1.01846 |
| O64B | 1.19872× | 1.02799× | 1.25227, 1.19872, 1.19827 | 1.02432, 1.02799, 1.04739 |

Dynamic was faster in READY_MS than the GPU tail and fixed33 in all three sets for each shape. This remains a comparison of the tested fixed input, implementations, cap and allocation environment—not a claim about all GPU algorithms or workloads. All dynamic and fixed33 runs recorded mixed CPU/GPU work.

## Resident controls and correctness scope

F30AH: resident 4415.888 ms, Hybrid 5096.724 ms. F30BH: resident 4413.606 ms, Hybrid 5250.854 ms. Each is one 24-step paired screen.

O64AS and O64BS use the O64A/B geometries but 12 steps; all four modes passed independent **sampled FP64 spots** and common-site parity checks. These short checks do not prove the 32-step trajectory. The 32-step O64 runs and 24-step F30 runs check finite values and physical boundaries at selected points plus cross-mode common-site parity, **not FP64 or full-grid correctness**. All jobs also passed a small FP64 spot gate.

Raw 36-job ledger, aggregate CSV/JSON, comparison and individual logs: `20261217_134525_team_matrix_followup_Pxj7WD/`.
