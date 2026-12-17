# GPU4 ten-case matrix screen — 2026-12-17

Source commit: `58ac0d0f16821b36bc9592bc3527e3d718d5258f`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Each mode used an independent five-minute Slurm allocation requesting 96 GiB RAM. All 30 jobs built successfully, passed both CTest tests and exited 0; the matrix reports 30 PASS, no timeout/unavailable/missing rows and no comparison errors. No course judge was submitted.

The initial unmodified launcher attempted only S1 resident and returned exit 0 despite a 30-row plan; the remaining S1 mode was marked MISSING and other unattempted cases were absent. This is preserved in the initial campaign. The likely cause is `srun` consuming the shell loop's stdin; that diagnosis is not independently proven. The complete screen was run without editing the repository, using an exported shell function to set `srun --input=none`:

```bash
function srun { command srun --input=none "$@"; }
export -f srun
PYTHONPATH="$HOME/pp-fp-runs/numpy-site" CPUS=2 TEAM_MEM=96G \
  TEAM_MATRIX_CONFIRM=1 TEAM_MATRIX_WALLTIME=00:05:00 bash scripts/bench.sh team matrix all
```

This is **one measurement per mode**, including O64A/O64B; it is not the default three-repetition 64 GiB confirmation. READY_MS includes setup, allocations, transfers, synchronization and teardown, but excludes input generation, CUDA context creation and file I/O. Per-job loop and process times are in `matrix.csv` and `matrix.json`.

| Overflow case | GPU tail READY_MS | Static hybrid | Fixed33 | Dynamic |
| --- | ---: | ---: | ---: | ---: |
| O34A | 11117.722 | 12077.708 | 10661.457 | 10539.264 |
| O34B | 12946.542 | 12424.306 | 12174.784 | 12059.888 |
| O48 | 33466.506 | 39489.680 | 32369.752 | 31529.605 |
| O64A | 138661.667 | 151181.793 | 124057.713 | 121427.374 |
| O64B | 181282.765 | 155192.467 | 156006.985 | 152726.183 |

Dynamic had the lowest READY_MS of the four in each single screen; this is not evidence of a stable advantage. Fixed33 and dynamic both recorded mixed CPU/GPU spill work. All modes ran in separate allocations; the matrix sets `OMP_PROC_BIND=false` for all modes. GPU-resident was faster than CPU-only on S1, S2, M1, F30A and F30B; see the CSV for individual times.

At 12 steps, S1 and the O34/O48 cases use sampled independent FP64 checks, not full-grid verification. Cases with more than 20 steps (S2, M1, F30A, F30B, O64A and O64B) use finite/physical-boundary spot checks and cross-mode common-site comparisons, **not FP64 validation of the measured trajectory**. Small smoke gates use FP64 spots. Results are specific to these shapes, fixed input, tested implementations and budget; actual physical overflow refers to the specified FP32 U/V double-buffer layout, not every possible GPU implementation.

- Complete 30-job screen: `20261217_120330_team_matrix_all_XEf8Jx/`
- Incomplete original launcher attempt: `20261217_120254_team_matrix_all_a4L6Bs/`

The latter is preserved as diagnostic evidence, not a passed full matrix.
