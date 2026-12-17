# 15-minute final presentation outline

Evidence snapshot: PP_FP `a82e64e`; latest ratio results `0053e01`.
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
| 11 | Ratio screen and stronger GPU-only control | 1:30 |
| 12 | Profiling: transfer costs and work share | 1:05 |
| 13 | Pending tile, size, steps, depth, cores and confirmation results | 1:05 |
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
- [Nsight diagnostics](../benchmark/results/gpu4-profile-20261217/README.md): four-step profiles, not directly comparable with 12- or 32-step timings. Cumulative component times may overlap.

## Evaluation rules

READY_MS is host-ready to host-ready excluding input generation, CUDA context
creation and validation; report TIME_MS separately. Same input, cap, steps,
upstream revision, and core allocation for compared modes. Report measured
CPU fraction of eligible spill versus whole-grid work separately. Report
sampled FP64 for <=20 steps and finite/fixed/common-site parity for long runs;
neither is full-grid FP64. The physical-overflow claim applies to the FP32
four-array layout. Distinguish actual VRAM from the fixed buffer cap.

## Pending results (no measured values yet)

- Tile-focus: default / 8 / 16 / 32 planes, compare tuned GPU controls.
- Confirm: independent rotated 3-set repetitions, including tail and tail2.
- Size scaling: fixed 12 steps; include resident and budget/physical overflow.
- Steps: fixed geometry, distinguish setup and steady-state costs.
- Depth: matched T=1/T=2. Cores: GPU4 max two cores; no 4-core claims.
- Proposed joint adaptive tiling and mode selection; no implementation claim.
