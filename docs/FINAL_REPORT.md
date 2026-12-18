# 15-minute final presentation outline

Evidence snapshot: PP_FP `75ea898`; CPU-batch screen tested at `864b5f2`. Includes confirmation, tile-focus, joint share and CPU-local batching results.
Team upstream: CPU `3d9ff17`, GPU `7ab53f4`. No upstream edits.

| Slide | Content | Time |
| --- | --- | ---: |
| 1 | Problem and research question | 0:40 |
| 2 | Gray–Scott S7, numerical contract and working-set formula | 0:50 |
| 3 | Team CPU implementation (teammate results to fill) | 1:00 |
| 4 | Team GPU implementation (teammate results to fill) | 1:00 |
| 5 | VRAM overflow: resident versus spill | 0:50 |
| 6 | Hybrid architecture, halo and double-buffered pipeline | 1:20 |
| 7 | Fair two-core controls and allocation policies | 1:00 |
| 8 | Feedback / work-sharing methods and cost model | 1:10 |
| 9 | Experimental protocol and correctness | 0:55 |
| 10 | Resident negative control and original repeated overflow results | 1:05 |
| 11 | Ratio screen and three-set default-tile confirmation | 1:30 |
| 12 | Profiling: transfer costs and work share | 1:05 |
| 13 | Tile-tuned GPU comparison, CPU batching and final confirmation | 1:05 |
| 14 | Capacity-aware automatic dispatch (implementation; results pending) | 0:35 |
| 15 | Conclusions and limitations | 0:55 |

Total: 15:00. Team members can rebalance time. Do not report an unimplemented
algorithm as a result. Keep the presentation's pending data cells empty until
the corresponding run passes validation.

## Evidence and claims

- [Team specification](https://github.com/yuhsuncheng5-tech/stencil3d/blob/main/SPEC.md).
- [GPU implementation](https://github.com/yuhsuncheng5-tech/stencil3d/tree/7ab53f4d3a2091288dce31392558433c0be62e86).
- [CPU implementation](https://github.com/yuhsuncheng5-tech/stencil3d/tree/3d9ff171b470b0e744957801ec2591e92e83543a).
- [Original 30-job matrix](../benchmark/results/gpu4-matrix-screen-20261217/README.md).
- [36-job follow-up](../benchmark/results/gpu4-matrix-followup-20261217/README.md): 64 GiB three-set median tail/dynamic 1.13890× and 1.19872×; fixed33/dynamic 1.02091× and 1.02799×. No tail2 in this cohort.
- [51-job ratio screen](../benchmark/results/gpu4-research-ratio-20261217/README.md): one observation per mode per geometry; both GPU controls, fixed ratios and three adaptive policies. Compare against tail2; do not claim selected winners confirmed.
- [102-run confirmation and tile-focus](../benchmark/results/gpu4-confirm-tile-20261217/README.md): 54/54 and 48/48 PASS. Default tile: feedback (34 GiB) 1.0156×, steal (48 GiB) 1.0326×, guided (64 GiB wide) 1.1202× median matched faster-GPU/candidate ratios, all 3/3. Candidates chosen for presentation after the repeats, not independently verified best policies. Tile-focus, fastest GPU vs fastest tested Hybrid from single runs: 9.717 vs 9.839 s, 25.961 vs 26.867 s, 45.347 vs 46.599 s. All GPU-only minima are tail2; Hybrid minima are steal. Tuned guided/feedback were not screened. Do not claim Hybrid beats tuned GPU-only.
- [54-run joint tile/share screen](../benchmark/results/gpu4-joint-focus-20261218/README.md): all PASS. Cross-tile observed minima (GPU-only vs genuine Hybrid) 9.387 vs 9.804 s, 25.642 vs 26.039 s, 44.660 vs 44.852 s. Tail2 wins all six same-tile groups; 64 GiB gap just 0.43%, not independently repeated. At wide tile16, total measured PCIe payload fell 24.1% with steal but did not yield lower READY_MS.
- [48-run CPU-batch screen](../benchmark/results/gpu4-cpu-batch-20261218/README.md): all PASS; GPU-only vs Hybrid descriptive minima 9.625 vs 9.952 s, 25.529 vs 26.576 s, 45.137 vs 45.009 s. 64 GiB gain 0.28% on one observation, opposite sign to previous screen; not reliable. At wide tile16 batch8 reduces scratch 576→192 MiB, but slows 45.009→46.539 s. Preserve negative optimization result.
- [Nsight diagnostics](../benchmark/results/gpu4-profile-20261217/README.md): four-step profiles, not directly comparable with 12- or 32-step timings. Cumulative component times may overlap.

## Main conclusion for the revised deck

CPU spill sharing can help relative to default GPU staging, especially on the wide 64 GiB geometry, but optimized GPU-only staging erased the demonstrated advantage. Latest wide comparisons are near ties with opposite signs. The CPU-local batch experiment reduces scratch, not measured elapsed time. Conclude that CPU resources can be more valuable for staging than stencil offload on the tested two-core system; do not claim a universal result. The implemented `team-auto` heuristic chooses resident or a capacity/step-aware GPU-only tile and one/two staging threads. It deliberately does not claim automatic Hybrid offload; GPU4 timing for this new path is pending.

## Evaluation rules

READY_MS is host-ready to host-ready excluding input generation, CUDA context
creation and validation; report TIME_MS separately. Same input, cap, steps,
upstream revision, and core allocation for compared modes. Report measured
CPU fraction of eligible spill versus whole-grid work separately. Report
sampled FP64 for <=20 steps and finite/fixed/common-site parity for long runs;
neither is full-grid FP64. The physical-overflow claim applies to the FP32
four-array layout. Distinguish actual VRAM from the fixed buffer cap.

## Pending results (no measured values yet)

- `final-confirm`: 27 jobs (three independent matched sets of tuned tail2, genuine Hybrid, and `team-auto` for the three fixed geometries). Report median per-set ratios, ranges and wins, not selected minima.
- `report-scale`: 24 jobs, compact size and step trends, including held-out cases. Keep cells blank until measured.
- `report-mechanisms`: optional 9 jobs, depth and one/two core diagnostics. No 4-core claim.
- Automatic solver policy is implemented and host-tested; GPU4 validation and performance are pending. No confirmed automatic Hybrid selection.
