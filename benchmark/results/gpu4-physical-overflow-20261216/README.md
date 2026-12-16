# GPU4 physical VRAM overflow probe — 2026-12-16

Source commit: `5c9bbda09171df8b073a546bdddf508f71dc84e7`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Three separate Slurm allocations built successfully, passed both CTest tests and exited 0; their mandatory small smoke rows passed full FP64 validation. No course judge was submitted.

The account's `pp26s` QoS limits allocations to five minutes. Home quota was insufficient for the large files; the measured runs requested 96 GiB RAM and used `/tmp` tmpfs for scratch. The default 10-step, five-pair physical suite was **not run**.

```bash
# Live plan and mandatory smoke only
CPUS=2 WALLTIME=00:05:00 TEAM_PLAN_ONLY=1 \
  TEAM_SCRATCH="$HOME/pp-fp-runs/team-scratch" bash scripts/bench.sh team physical
# One-pair probe, then a separate three-pair measurement
CPUS=2 TEAM_MEM=96G WALLTIME=00:05:00 TEAM_Z=2007 TEAM_STEPS=2 \
  TRIALS=1 TEAM_SCRATCH=/tmp CASE_TIMEOUT=200 bash scripts/bench.sh team physical
CPUS=2 TEAM_MEM=96G WALLTIME=00:05:00 TEAM_Z=2007 TEAM_STEPS=2 \
  TRIALS=3 TEAM_SCRATCH=/tmp CASE_TIMEOUT=200 bash scripts/bench.sh team physical
```

The live plan recorded 33,670,758,400 bytes CUDA-reported total VRAM and 33,138,802,688 bytes free after context initialization. The first 1024×1024×Z FP32 U/V double-buffer layout strictly larger than total reported VRAM was Z=2007 (33,671,872,512 bytes). The common device-buffer cap was 32,598,130,688 bytes, or 1,943 planes. This is physical overflow of the specified full ping-pong layout, not proof that every GPU algorithm requires that much VRAM.

For the three-pair 1024×1024×2007, two-step run:

| Mode | Median READY_MS | Median solver TIME_MS | Median process wall time |
| --- | ---: | ---: | ---: |
| GPU team tail, T=2 | 4,836.176 ms | 288.462 ms | 23,601.916 ms |
| Hybrid team, T=2, 65 CPU planes | 4,914.542 ms | 214.660 ms | 23,712.582 ms |

Median paired GPU-tail/Hybrid READY_MS was 0.9754× (range 0.9524–0.9909×), so GPU tail was faster on all three paired measurements. A separate one-pair probe selected tail T=1 and yielded 0.9977×. Tail T=1 and T=2 were screened before scored trials in each allocation; the selected T differed between allocations. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes context creation, disk I/O, and offline tuning. Process time includes startup and file I/O. Overlapping component times are not additive.

Large outputs passed **SAMPLE_FP64** checks at selected interior, boundary, and seam points, not full-grid verification. Three pairs at two steps do not establish the performance of the default ten-step/five-pair workload. Plan-only Z=1935 and Z=2304 were **not measured**; no continuous crossover interval is implied.

Raw plans, logs and CSVs:

- Live plan only: `20261216_145204_team_physical_bCVQHW/`
- One-pair probe: `20261216_145258_team_physical_kGAazC/`
- Three-pair measurement: `20261216_145620_team_physical_NuXTeK/`
