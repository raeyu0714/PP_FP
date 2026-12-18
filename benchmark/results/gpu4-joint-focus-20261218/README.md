# GPU4 joint tile and CPU-share screen — 2026-12-18

Tested source commit: `5daac78921b4cbda8a4a40fda355fe7aefdb10fd`. CPU backend revision `3d9ff171b470b0e744957801ec2591e92e83543a`; GPU backend revision `7ab53f4d3a2091288dce31392558433c0be62e86`. Binary SHA-256: `58e55a9a4f820b0c5a305df9a77cc38fa18269c79ffa9e6ff8598b6943af5671`.

GPU4, NVIDIA RTX 5090, CUDA 13.3, two CPU cores, 96 GiB host RAM requested. All modes ran in separate Slurm allocations. The build and 2/2 CTest tests passed. No course judge was submitted.

```bash
PYTHONPATH="$HOME/pp-fp-runs/numpy-site" TEAM_MEM=96G \
  RESEARCH_WALLTIME=00:05:00 RESEARCH_TIMEOUT=240 \
  bash scripts/team_research.sh joint-focus
```

## Results and limitations

54/54 jobs exited zero and 54/54 collector rows passed: 3 shapes × 2 tile configurations × 9 modes, 12 steps, one run per configuration. Each job reported independent sampled FP64 spots; the collector also checks cross-mode common-site parity. This is **not full-grid FP64 validation**. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes generated input, CUDA context creation and validation. Solver loop and process times are recorded separately.

The following are descriptive minima selected from the same screen across the tested tile sizes, not independently confirmed winners. `fixed0` is a zero-CPU hybrid-path diagnostic and is excluded from the hybrid minima. The 34 GiB GPU and hybrid minima use different tiles; consult `matched_comparisons.csv` for same-tile comparisons. Every mode ran in its own allocation, so these are not same-allocation measurements.

| FP32 ping-pong footprint | Fastest tested GPU-only | Fastest tested CPU/GPU hybrid |
| --- | --- | --- |
| 34 GiB (1024×1024×2176) | tail2, tile 16: 9386.736 ms | guided, tile 8: 9803.684 ms |
| 48 GiB (1024×1024×3072) | tail2, tile 32: 25642.116 ms | guided, tile 32: 26039.320 ms |
| 64 GiB (1024×2048×2048) | tail2, tile 16: 44660.113 ms | steal, tile 16: 44851.764 ms |

At each of the six tested shape/tile combinations, tail2 was the fastest observed mode. This single screen cannot establish stable rankings; particularly the 64 GiB gap is small and needs independent repeats. CPU spill shares are measured, not assumed equal to requested ratios: the fastest hybrids above used approximately 27.65%, 27.23%, and 27.01% respectively. Tail2 uses a host staging-copy helper rather than CPU stencil work.

Raw plan, job and queue ledgers, build log, binary checksum, backend pins, per-job logs and metrics, summary, aggregates, and matched comparisons are retained in `20261218_115126_research_YPOYyk/`. Absolute paths in logs are nonportable provenance. Other research suites were not run as part of this screen.
