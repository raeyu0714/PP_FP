# GPU4 CPU temporal batching screen — 2026-12-18

Tested source commit: `864b5f2c215b39dc84cbd6413570ee0abc1c6316`. CPU backend revision `3d9ff171b470b0e744957801ec2591e92e83543a`; GPU backend revision `7ab53f4d3a2091288dce31392558433c0be62e86`. The generated binary checksum and provenance are in `binary.sha256` and `upstream-pins.txt` in the raw directory.

GPU4, NVIDIA RTX 5090, CUDA 13.3, two CPU cores, 96 GiB host RAM requested. Each mode used a separate Slurm allocation. Build and 3/3 CTest tests passed, including the new `tail_cpu` seam/stride test. No course judge was submitted.

```bash
PYTHONPATH="$HOME/pp-fp-runs/numpy-site" TEAM_MEM=96G \
  RESEARCH_WALLTIME=00:05:00 RESEARCH_TIMEOUT=240 \
  bash scripts/team_research.sh cpu-batch
```

## Results and limitations

48/48 jobs exited zero and 48/48 collector rows passed: 3 shapes × 2 tile settings × 8 modes, 12 steps, one run per configuration. Each job reported sampled FP64 spots; the collector also checks cross-mode common-site parity and realized CPU batch/claim settings and CPU work. This is **not full-grid FP64 validation**. `READY_MS` includes setup, allocations, transfers, synchronization and teardown, but excludes generated input, CUDA context creation and validation. Solver loop and process times are recorded separately.

These are descriptive minima selected across tested tile settings from this single screen, not independently confirmed winners. Different modes use different allocations, so matched results are not same-allocation measurements. The 34 GiB GPU and hybrid minima use different tiles; consult `matched_comparisons.csv` for same-tile comparisons.

| FP32 ping-pong footprint | Fastest tested GPU-only | Fastest tested CPU/GPU hybrid |
| --- | --- | --- |
| 34 GiB (1024×1024×2176) | tail2, tile 16: 9625.177 ms | steal, tile 8: 9951.547 ms |
| 48 GiB (1024×1024×3072) | tail2, tile 32: 25528.815 ms | steal-b8-c1, tile 32: 26576.300 ms |
| 64 GiB (1024×2048×2048) | tail2, tile 16: 45136.518 ms | steal, tile 16: 45008.931 ms |

The 64 GiB difference is 127.587 ms in a single measurement and does not establish a stable hybrid advantage. The fastest hybrid there was the default steal, not a smaller-batch variant. At 64 GiB tile 16, steal-b8 used 192 MiB CPU scratch versus 576 MiB for default steal, but was slower in this screen (46539.100 vs 45008.931 ms). Tail2 uses a host staging-copy helper rather than CPU stencil work. Independently repeat frozen candidate and GPU baseline configurations before making a stable performance claim.

Raw plans, binary checksum, job and queue ledgers, build/CTest log, per-job logs and metrics, summary, aggregates, and matched comparisons are retained in `20261218_132230_research_VaKCrD/`. Absolute paths in logs are nonportable provenance. Other research suites were not run as part of this screen.
