# GPU4 O64B profiling diagnostics — 2026-12-17

Source commit: `0836c733a73dbe4209217dbbff651af601062451`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, 96 GiB host RAM requested. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Build and both CTest tests passed. No course judge was submitted.

```bash
CPUS=2 TEAM_MEM=96G PROFILE_WALLTIME=00:05:00 bash scripts/team_profile.sh all
# The first Nsight Systems attempt failed due to /tmp/nvidia permissions; rerun
# using the same binary and a user-owned temporary directory:
TMPDIR="$HOME/pp-fp-runs/profile-tmp" TEAM_MEM=96G PROFILE_WALLTIME=00:05:00 \
  PROFILE_BIN="$HOME/pp-fp-runs/0836c73/build-gpu4/profile-20261217_155205_team_profile_GrIdOR/ppfp" \
  bash scripts/team_profile.sh trace
```

## Timing screen

O64B geometry, 12 steps, two CPU cores; one process per mode in separate allocations. These are single diagnostic observations, not a statistically established speedup. All three reported `fp64_spots`, which is sampled validation—not full-grid verification.

| Mode | READY_MS | Solver TIME_MS | CPU plane-step updates |
| --- | ---: | ---: | ---: |
| GPU tail | 84776.439435 | 66393.925776 | 0 |
| Fixed33 | 68975.598054 | 52539.526762 | 4320 |
| Dynamic | 69399.602026 | 52039.759279 | 4956 |

## Profiler and allocation status

- Initial Nsight Systems tail and dynamic jobs failed because `/tmp/nvidia` was not writable. Both trace jobs succeeded when rerun with a user-owned `TMPDIR`; their `.nsys-rep`, SQLite and generated CSV reports are retained.
- Nsight Compute produced a readable `kernel.ncu-repz`, but the script checked only for `.ncu-rep` and marked the job failed. Importing the actual report succeeded. Its reduced-Z, 2 GiB-cap kernel probe reported 74.80% DRAM throughput and 63.30% SM throughput; this profiler result is not the performance of the full O64B workload.
- All three requested 4-core jobs were rejected before allocation: GPU4's account policy allows at most two CPUs per GPU. No 4-core result or CPU thread-scaling claim is available.
- Nsight runs use four steps, while timing runs use twelve; profiler timings must not be directly compared with benchmark results. Component and trace timings may overlap.

Raw logs, job ledger, single-run timings and Compute report: `20261217_155205_team_profile_GrIdOR/`. Successful Systems rerun and traces: `20261217_155911_team_profile_nW2KYa/`. The binary profile files are retained as generated; local paths inside logs are provenance, not portable references.
