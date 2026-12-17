# GPU4 frozen confirmation and tile-focus screen — 2026-12-17

Source commit: `a82e64e3eb1dc5cb11dc11b003f07b46bfb6f8bc`. These results are added on top of later documentation commits and do not claim those commits were tested.

GPU4, NVIDIA RTX 5090, CUDA 13.3; 2 CPU cores; 96 GiB requested host memory. Each job used its own Slurm allocation. Both builds and both sets of 2/2 CTest tests passed. No course judge was submitted.

```bash
PYTHONPATH="$HOME/pp-fp-runs/numpy-site" TEAM_MEM=96G RESEARCH_WALLTIME=00:05:00 RESEARCH_TIMEOUT=240 bash scripts/team_research.sh confirm
PYTHONPATH="$HOME/pp-fp-runs/numpy-site" TEAM_MEM=96G RESEARCH_WALLTIME=00:05:00 RESEARCH_TIMEOUT=240 bash scripts/team_research.sh tile-focus
```

## Independent frozen confirmation

54/54 PASS: three geometries, six modes, three repeated matched sets. Every mode in a set still ran in a different allocation, not simultaneously. The ratio below is the median of the three per-set ratios `min(tail READY_MS, tail2 READY_MS) / candidate READY_MS`; greater than one means faster than both measured GPU controls in that set, not faster than every possible GPU implementation. All runs used 12 steps and default tile configuration. The previously frozen screen was not included in the repetitions.

| Shape (FP32 ping-pong footprint) | Candidate | Median READY_MS | Median matched faster-GPU/candidate | Wins vs both |
| --- | --- | ---: | ---: | ---: |
| 34 GiB | feedback | 10292.478 | 1.0156 | 3/3 |
| 48 GiB | steal | 31556.711 | 1.0326 | 3/3 |
| 64 GiB | guided | 63329.405 | 1.1202 | 3/3 |

These candidates were selected from the confirmation results for presentation; they are not independently validated winners. The 34 GiB guided and fixed33 modes won only 2/3 matched sets. See `aggregate.csv` and `matched_comparisons.csv` for every candidate, paired ratio, and range.

## Matched tile-focus screen

48/48 PASS: 3 geometries × 4 tile settings (default, 8, 16, 32) × 4 modes, one run each. With tiles 8, 16 and 32, neither fixed nor steal beat the faster matched GPU control in any of the nine shape/tile combinations. For the 64 GiB case at tile 32, tail2 READY_MS was 45347.073 ms, steal 47560.792 ms, and fixed40 51562.339 ms. Tuned GPU controls matter: default-tile confirmation results do not establish an advantage against tile-tuned GPU baselines. Tile-focus is a single-run exploratory screen; repeat a frozen selection before claiming stable ranking.

All 102 results reported `fp64_spots` validation and PASS from the collector, including common-site cross-mode parity; this is sampled validation, not full-grid FP64. Timings are READY_MS and run-to-run conditions can differ. `size`, `steps`, `depth` and `cores` suites were not executed here.

Raw plans, binary checksums, job ledgers, build/CTest logs, per-run logs, summary, aggregates and matched comparisons are retained in the two timestamped directories. Absolute paths in logs are provenance, not portable paths.
