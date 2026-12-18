# 15-minute final presentation outline

Evidence snapshot: PP_FP `89a67d8`; joint screen solver/runner tested at `5daac78`. Includes confirmation, tile-focus, and joint tile/share results.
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
| 13 | Tile-tuned GPU comparison and joint screen; remaining tests | 1:05 |
| 14 | Joint adaptive tiling and mode selection (title/plan only) | 0:35 |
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
- [Nsight diagnostics](../benchmark/results/gpu4-profile-20261217/README.md): four-step profiles, not directly comparable with 12- or 32-step timings. Cumulative component times may overlap.

## Main conclusion for the revised deck

CPU spill sharing can help relative to default GPU staging, especially on the wide 64 GiB geometry, but optimizing GPU-only tile size erased that observed advantage. The new joint screen still favors tail2; the 64 GiB gap is only 0.43%, so independent matched repeats are required. This is a meaningful negative result: joint optimization of tile size, CPU fraction and staging use is necessary. Do not label the default-tile confirmation as a tuned GPU victory.

## Evaluation rules

READY_MS is host-ready to host-ready excluding input generation, CUDA context
creation and validation; report TIME_MS separately. Same input, cap, steps,
upstream revision, and core allocation for compared modes. Report measured
CPU fraction of eligible spill versus whole-grid work separately. Report
sampled FP64 for <=20 steps and finite/fixed/common-site parity for long runs;
neither is full-grid FP64. The physical-overflow claim applies to the FP32
four-array layout. Distinguish actual VRAM from the fixed buffer cap.

## Pending results (no measured values yet)

- CPU-local batch blocking and claim granularity: implementation is experimental, GPU4 timings are not yet measured. Freeze a candidate and independently repeat against tuned GPU baselines (including across-tile comparisons).
- Size scaling: fixed 12 steps; include resident and budget/physical overflow.
- Steps: fixed geometry, distinguish setup and steady-state costs.
- Depth: matched T=1/T=2. Cores: GPU4 max two cores; no 4-core claims.
- Proposed joint adaptive tiling and mode selection; no implementation claim.
