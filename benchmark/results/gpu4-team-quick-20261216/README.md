# GPU4 team matched-budget quick sweep — 2026-12-16

Source commit: `ec558e419ff750f294593de97041eb95c8d5e08f`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Six separate Slurm allocations built successfully, passed both CTest tests and exited 0; all recorded smoke and measured rows passed full FP64 validation. No course judge was submitted.

```bash
# Run one allocation per Z value. 228 and 256 were repeated in new allocations.
CPUS=2 WALLTIME=00:05:00 TEAM_Z=<128|224|228|256> \
  TEAM_SCRATCH="$HOME/pp-fp-runs/team-scratch" bash scripts/bench.sh team quick
```

Each performance case uses seeded nonuniform input, 256×256 XY, 10 steps, a 224 MiB emulated working-buffer cap, one warmup, and five rotated measured trials per mode. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes CUDA context creation, disk I/O, and offline tuning. Time values below are medians, in milliseconds. Ratios are medians of paired eligible GPU READY_MS / hybrid READY_MS, not ratios of printed medians.

| Z | Allocation | Eligible GPU control READY_MS | Hybrid READY_MS | Paired ratio | Hybrid CPU planes |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 | 424731 | resident 17.588 | 22.430 | 0.7813× | 1 |
| 224 | 424733 | resident 29.639 | 34.449 | 0.8752× | 1 |
| 228 | 424734 | tail 71.020 | 39.589 | 1.7947× | 5 |
| 228 repeat | 424736 | tail 70.600 | 38.350 | 1.8409× | 5 |
| 256 | 424735 | tail 101.962 | 77.996 | 1.3073× | 33 |
| 256 repeat | 424737 | tail 100.796 | 74.282 | 1.3561× | 33 |

For budget-spill cases the tail control and hybrid stay within the same cap; resident GPU is an **above-budget reference**, not an eligible competitor. Resident GPU READY_MS was 30.611 and 29.952 ms for Z=228, and 34.478 and 33.034 ms for Z=256, respectively—faster than hybrid but above the emulated cap. All measured paired ratios favored hybrid over the eligible GPU-tail implementation on both spill sizes and their independent repeats. Results are specific to the tested implementations, cap, shapes, backends, and allocation; they do not prove an advantage over all GPU algorithms, a physical GPU-memory overflow, or a continuous crossover interval. Large mode was not run.

Raw logs and per-trial CSVs:

- Z=128: `20261216_143030_team_quick_TDAp3P/`
- Z=224: `20261216_143054_team_quick_VEPnf9/`
- Z=228: `20261216_143118_team_quick_NcFyY1/`; repeat `20261216_143235_team_quick_5j1DwF/`
- Z=256: `20261216_143145_team_quick_Qbgwxu/`; repeat `20261216_143302_team_quick_1dBEMM/`
