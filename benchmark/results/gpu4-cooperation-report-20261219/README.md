# GPU4 cooperation and report campaign — 2026-12-18/19

Tested source commit: `62357dfba2d38e0a38575733ca888952e420ac26`. CPU upstream `3d9ff171b470b0e744957801ec2591e92e83543a`; GPU upstream `7ab53f4d3a2091288dce31392558433c0be62e86`. Raw per-suite revision and binary checksums are retained.

GPU4, NVIDIA RTX 5090, CUDA 13.3.73, GCC 15.2; one GPU, up to 2 CPU resources, 96 GiB RAM requested (large: 128 GiB), up to 5 minutes per allocation. Five Python cooperation unit tests passed; the build for each recorded suite passed 4/4 CTest tests. No course judge was submitted.

```bash
export PYTHONPATH="$HOME/pp-fp-runs/numpy-site" RESEARCH_NODE=gpu4
export RESEARCH_WALLTIME=00:05:00 RESEARCH_TIMEOUT=240
TEAM_MEM=96G bash scripts/cooperation.sh pilot
TEAM_MEM=96G bash scripts/cooperation.sh main  # ratio failed; confirm did not run
for suite in size cap steps depth cores; do TEAM_MEM=96G bash scripts/cooperation.sh "$suite"; done
TEAM_MEM=128G bash scripts/cooperation.sh large
for suite in final-confirm report-scale report-mechanisms; do TEAM_MEM=96G bash scripts/team_research.sh "$suite"; done
```

All invocations were serialized using `~/hw3-work/coord/nvidia.lock`. See original timestamped directories below. Plan and summary reconcile to 238 rows: 236 PASS and two MISSING_OR_FAILED. This is not a complete successful campaign: cooperation confirm was skipped and the cores report crashed despite seven PASS summary rows.

| Suite | Raw directory | Outcome |
| --- | --- | --- |
| pilot | `20261218_170722_research_xhDhUG` | 15/15 PASS |
| ratio | `20261218_185755_research_lMVqOf` | 43/45 PASS; 2 failed |
| size | `20261218_221140_research_OJyLBA` | 31/31 PASS |
| cap | `20261218_223547_research_Ub8UXJ` | 30/30 PASS |
| steps | `20261218_232914_research_1pmBxd` | 25/25 PASS |
| depth | `20261219_001057_research_M6E9y9` | 20/20 PASS |
| cores | `20261219_003421_research_egMcYU` | 7/7 PASS rows; report crashed |
| large | `20261219_004558_research_Vm7dh8` | 5/5 PASS |
| final-confirm | `20261219_005607_research_qnblmC` | 27/27 PASS |
| report-scale | `20261219_012437_research_V8akgc` | 24/24 PASS |
| report-mechanisms | `20261219_015054_research_3tRfR8` | 9/9 PASS |

Ratio indices 34 (fixed30) and 36 (fixed50), 64 GiB wide, failed before scored execution with `RuntimeError: fixed cap unavailable`; see their `srun.log`. As `main` requires successful ratio before selecting static candidates, its separate cooperation confirm did not run. Cores generated seven PASS rows but `benchmark/cooperation.py` raised `KeyError: 'resident'` when building the report. The campaign wrapper's outer zero exit is not evidence that these suites succeeded. No rerun or repair has been included.

Final-confirm is a different, predefined report suite: 3 matched sets per shape. For 64 GiB, `tail2` READY median was 44702.509 ms versus `steal` 46524.932 ms, with 0/3 steal wins. Read `report_aggregate.csv` and `report_matched.csv` for all shapes, trials and actual tiles. Each mode used a separate allocation; three pairs are not a universal performance claim. The other suites are single-run screens unless their plans state otherwise. READY_MS measures input in host RAM to usable output and excludes input generation and validation; overlapping timing components must not be summed.

Large runs up to 20 steps use sampled FP64 and cross-mode common-site checks, not full-grid FP64. Runs over 20 steps use finite/fixed-boundary samples and common-site parity, not independent FP64. Small-grid checks are logged separately. Absolute paths in raw logs are nonportable provenance.
