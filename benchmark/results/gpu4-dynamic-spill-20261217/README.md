# GPU4 48 GiB dynamic spill screen — 2026-12-17

Source commit: `30a4c32910aba7f010a19ef690697873b0af1443`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Each mode used a separate Slurm allocation requesting 96 GiB RAM. All nine jobs built successfully, passed both CTest tests and exited 0. No course judge was submitted.

```bash
# One matched set, then two more matched sets with the second set rotated.
CPUS=2 TEAM_MEM=96G bash scripts/bench.sh team dynamic
CPUS=2 TEAM_MEM=96G TEAM_ALLOCATIONS=2 bash scripts/bench.sh team dynamic
```

Each set uses generated 1024×1024×3072 input, 12 steps, T=2 and a 32,598,130,688-byte device-buffer cap. The three modes are GPU resident-tail, static Hybrid, and dynamic spill work-sharing. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes CUDA context creation, file I/O, input generation and offline tuning. Process time includes startup, input generation and validation. Each mode has one scored large process per set and no large warmup. Ratios below are per-set baseline READY_MS / dynamic READY_MS; greater than one favors dynamic.

| Set | GPU tail READY_MS | Static Hybrid READY_MS | Dynamic READY_MS | GPU/dynamic | Static/dynamic |
| --- | ---: | ---: | ---: | ---: | ---: |
| First campaign p1 | 33933.592 | 39657.371 | 31416.053 | 1.0801× | 1.2623× |
| Second campaign p1 | 33724.653 | 39658.827 | 31479.691 | 1.0713× | 1.2598× |
| Second campaign p2 | 39764.182 | 40744.992 | 32558.264 | 1.2213× | 1.2514× |

Across the three sets, median GPU-tail/dynamic READY_MS ratio is 1.0801× (range 1.0713–1.2213×); median static/dynamic ratio is 1.2598× (range 1.2514–1.2623×). Static Hybrid had a slightly faster solver loop than dynamic in all three sets, so the ready advantage is not evidence that dynamic's loop is faster. Modes ran in separate allocations; the dynamic subprocess explicitly disables OpenMP thread binding while baseline bindings remain unchanged. The second campaign rotates the second set's mode order. All runs were on the same host and GPU PCI bus in these logs; device state and allocation effects remain potential confounders.

The dynamic runs completed CPU / streamed-GPU / resident-GPU plane-step updates of 4536 / 9216 / 23088, 4512 / 9240 / 23088, and 4584 / 9168 / 23088 respectively. CPU completed approximately 33% of spill updates in each run, so these are genuinely mixed-work runs. Small generated smoke and large outputs passed independent sampled FP64 checks; 24 common sites matched the GPU-tail output within the harness tolerance. This is not full-grid validation. The physical overflow applies to the specified FP32 U/V double-buffer layout, not every possible GPU algorithm. Three matched screens of one shape are not a general performance claim.

Raw logs, job metrics and per-set comparisons:

- First set: `20261217_020235_team_big_dynamic_clm8OO/`
- Two repeated sets: `20261217_020654_team_big_dynamic_sD0RGr/`
