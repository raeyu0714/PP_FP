# GPU4 big campaign — 2026-12-16

Source commit: `b0b79fcdbbef095b1fbdc05e60061db75435c6a1`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Separate Slurm allocations requested 96 GiB RAM and `/tmp` tmpfs scratch where applicable; all built successfully, passed both CTest tests and exited 0. No course judge was submitted.

```bash
CPUS=2 TEAM_MEM=96G TEAM_SCRATCH=/tmp bash scripts/bench.sh team big
```

Each stage has **one scored pair**. Both implementations use T=2 and a 32,598,130,688-byte device-buffer cap. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes CUDA context creation, file I/O, input generation and offline tuning. Process wall includes startup, input generation, validation and (for OVER34) file I/O. GPU/Hybrid ratio greater than one favors Hybrid.

| Stage | Input | Steps | GPU tail READY_MS | Hybrid READY_MS | GPU/Hybrid |
| --- | --- | ---: | ---: | ---: | ---: |
| OVER34 | file-based held-out | 10 | 9547.401 | 10405.032 | 0.9176× |
| 36 GiB | generated | 10 | 12692.010 | 14444.031 | 0.8787× |
| 48 GiB | generated | 10 | 30857.003 | 36854.442 | 0.8373× |
| 48 GiB long | generated | 56 | 124745.870 | 130452.918 | 0.9563× |

For the 56-step run, solver `TIME_MS` was 112453.474 ms for GPU tail and 106629.954 ms for Hybrid, a GPU/Hybrid loop ratio of 1.0546×; a faster loop did not produce faster ready time. The long pair ran in separate allocations and used 56 steps selected from the short-48 calibration under the job-time safety budget. This is not a five-pair result or a stable speed claim.

The 10-step OVER34 output passed sampled FP64 at selected interior, boundary, and seam sites; generated 36/48 short runs passed independent FP64 spot checks and common-site cross-mode parity. The 56-step long run checks finiteness and fixed boundaries at selected points plus common-site parity (24 shared sites); it is **not FP64 or full-grid validation**. The file-based OVER34 and generated 36/48 inputs are different protocols, so their timing differences cannot be attributed to size alone. An overflow of the specified full FP32 U/V double-buffer layout is not proof every GPU algorithm needs that memory. Results compare these fixed implementations, not all GPU-only algorithms.

Raw plans, logs and CSVs:

- File-based OVER34: `20261216_173213_team_report_over_p1_OWSiGc/`
- Campaign, including generated short runs, long plan and comparison: `20261216_173210_team_big_all_UG4JlP/`

The `long48-plan.json` calibration path and `over34-launch.log` contain original GPU4 absolute paths for provenance; those paths are not portable. The corresponding calibration and OVER34 evidence are included in this directory.
