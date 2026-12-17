# GPU4 spill allocation ratio screen — 2026-12-17

Source commit: `c8968eeb4255a10dc903e82a64e2eea8b8265a31`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, NumPy 2.5.5. Team CPU revision `3d9ff171b470b0e744957801ec2591e92e83543a`; team GPU revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Each measurement used an independent five-minute Slurm allocation requesting 96 GiB RAM. Build and both CTest tests passed; all 51 jobs exited 0 and the collector reported 51 PASS, including cross-mode common-site parity. No course judge was submitted.

```bash
PYTHONPATH="$HOME/pp-fp-runs/numpy-site" TEAM_MEM=96G \
  RESEARCH_WALLTIME=00:05:00 RESEARCH_TIMEOUT=240 bash scripts/team_research.sh ratio
```

The ratio suite tests 17 policies on each of three physical-overflow geometries, 12 steps, with one measured run per policy. These are exploratory screens across separate allocations, not independent confirmations or proof that a selected policy is best. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes generated input, CUDA context creation and validation. Solver loop and process times are recorded separately.

| Shape (FP32 ping-pong layout) | Lowest observed policy READY_MS | GPU tail READY_MS | Two-core staging tail2 READY_MS |
| --- | ---: | ---: | ---: |
| 34 GiB, 1024×1024×2176 | guided 10132.641 ms | 13119.378 ms | 12886.021 ms |
| 48 GiB, 1024×1024×3072 | feedback 31634.728 ms | 33985.303 ms | 32367.590 ms |
| 64 GiB, 1024×2048×2048 | steal 64664.561 ms | 74671.387 ms | 70718.203 ms |

Tail2 uses an additional host staging-copy helper, not CPU stencil work; it is an alternative GPU baseline, not a guarantee of higher PCIe bandwidth. The observed minima were selected on the same single screen and must not be presented as confirmed winners. Further preregistered independent repetitions should include tail and tail2 as well as chosen fixed and adaptive policies.

All recorded large runs report independent **sampled FP64 spots** and passed collector common-site parity; neither is full-grid verification. Physical overflow refers to this specified FP32 U/V double-buffer layout, not every possible GPU algorithm. The `size`, `steps`, `tile`, `depth` and `cores` suites were not run.

Raw 51-row plan, job ledger, `summary.csv`, binary SHA-256, revision/pin records, and per-job logs and metrics: `20261217_164604_research_L6tZTt/`. Local absolute paths in raw provenance are not portable.
