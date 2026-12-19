# GPU4 ratio repair and depth focus — 2026-12-19

Tested source commit: `31323865b03c7f99867433c3b0ca0cdc22839f6f`. CPU upstream `3d9ff171b470b0e744957801ec2591e92e83543a`; GPU upstream `7ab53f4d3a2091288dce31392558433c0be62e86`. Raw per-run revision, upstream pins and binary checksums are retained. The cores recovery uses the original archived results from commit `62357dfba2d38e0a38575733ca888952e420ac26`; it is not a new GPU measurement.

GPU4, NVIDIA RTX 5090, CUDA 13.3.73, GCC 15.2; one GPU, two CPU resources, 96 GiB RAM requested and five-minute limit per allocation. Both new builds passed 4/4 CTest; six Python cooperation unit tests passed. No course judge was submitted.

```bash
export PYTHONPATH="$HOME/pp-fp-runs/numpy-site" RESEARCH_NODE=gpu4
export TEAM_MEM=96G RESEARCH_WALLTIME=00:05:00 RESEARCH_TIMEOUT=240
bash scripts/cooperation.sh repair
bash scripts/cooperation.sh focus
```

Both suites ran under `flock ~/hw3-work/coord/nvidia.lock` in sequence. The wrapper continued to focus even though repair failed.

## Ratio repair: measurements passed; merge failed

`20261219_093608_research_EbgsJP/`: both replacement rows, fixed30 and fixed50, completed and their summary rows report PASS with sampled FP64. However the two-row report has no tail2/resident/tail baseline: `benchmark/cooperation.py` line 140 raised `StopIteration` while selecting the baseline. Consequently `repair` exited 1 and **no merged-ratio or 45-row revalidation was produced**. The previously failed original rows and other 43 original results are in the earlier [campaign](../gpu4-cooperation-report-20261219/). Do not claim the repaired full screen passed or was used for confirmation.

`cores-5L0cbH/`: collector regenerated the original seven cores records and cooperation report, 7/7 PASS; this is recovered historical data, not seven new measurements.

## Independent focus

`20261219_094949_research_w5Q12F/`: 30/30 PASS, 64 GiB wide grid (1024×2048×2048), 12 steps, tile 16, two CPU resources, 5 sets each for tail2, fixed30 and steal at T=1 and T=2. Each row is in a separate allocation and the five-trial protocol includes warmups; consult per-run logs and job identities. `median_gpu_speedup` is the median of per-trial tail2 READY_MS divided by candidate READY_MS, not a ratio of independent medians.

| Depth | Mode | Median READY_MS | Median paired tail2/mode | Wins over tail2 |
| --- | --- | ---: | ---: | ---: |
| T=1 | tail2 | 69495.943 | 1.000 | — |
| T=1 | fixed30 | 63024.691 | 1.103 | 4/5 |
| T=1 | steal | 59397.339 | 1.177 | 5/5 |
| T=2 | tail2 | 45724.895 | 1.000 | — |
| T=2 | fixed30 | 45010.804 | 1.015 | 3/5 |
| T=2 | steal | 44810.542 | 1.023 | 4/5 |

Compare scheduling speedups within the same depth. T=1's larger relative speedup does not imply a lower absolute runtime than T=2. READY_MS measures input in host RAM to usable output and excludes input generation and validation; component timings can overlap. Every large run used sampled FP64 and common-site checks, not full-grid FP64. Both ratio replacement rows are also cross-batch with the original screen and would only support exploratory selection if a valid merge is later produced.

Raw plans, binary checksums, ledgers, build and per-run logs, summary and aggregate files are retained in the timestamped directories. Paths in logs are nonportable provenance. The missing repair traceback above was captured from the orchestration output; the raw output is not written by the suite into its result directory.
