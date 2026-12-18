# CPU/GPU cooperation research campaign

Only PP_FP integration/benchmark code changes; upstream CPU and GPU pins are unchanged.
Run from the Slurm login node. GPU4 allows at most two CPU cores per GPU.

```bash
bash scripts/team_research.sh plan ratio
bash scripts/team_research.sh ratio
bash scripts/team_research.sh size
bash scripts/team_research.sh steps
bash scripts/team_research.sh tile
bash scripts/team_research.sh depth
bash scripts/team_research.sh cores
```

Start with ratio; all is deliberately expensive. TRIALS=3 repeats a frozen
screen with alternating order. For a smaller independent confirmation, save
selected rows from plan.json (including baselines), predeclare them and pass
RESEARCH_PLAN=/absolute/path/to/confirm.json. RESEARCH_WALLTIME and
RESEARCH_TIMEOUT may be raised together only if the allocation permits it.
Failed and missing rows remain in summary.csv, never count as wins.
RESEARCH_NODE can pin the GPU node. Use the same GPU, input, cap and CPU
allocation for scored comparisons. Raw solver logs and result JSON retain
actual work, bytes, timing, validation scope and revision.

Policies: tail = original one-coordinator GPU-only; tail2 = coordinator and
persistent helper split U/V host staging copies. Both use the same GPU DMA
engines and kernels; tail2 does not execute CPU stencil work. This is an
alternative GPU baseline, not a guarantee of doubled PCIe bandwidth.
fixed0..100 allocate a fraction of eligible spill tiles (not full grid).
steal is the original work sharing; guided uses smaller CPU claims near the
end; feedback starts at 33% and changes the next epoch's CPU prefix based on
measured CPU and GPU-side makespan, with a damped correction. Its first
epoch is included in timing; it is not an offline oracle. Compare to best
fixed on independent repeated runs. The model is a heuristic: GPU-side
duration includes resident computation and overlap, so its per-tile estimate
is approximate. Tile expansion explicitly raises staging budget, but total
device buffer cap stays fixed and resident region shrinks accordingly.

Size sweep uses common 12 steps; 31 GiB may be budget overflow rather than
physical VRAM overflow. Depth tests use the same upstream T=1/T=2 kernels.
No T=4/8 or kernel/thread-block changes: these belong to the upstream GPU
implementation. For >20 steps validation is sampled parity and finite/fixed
sites, not independent FP64. Smoke uses odd/even small generated FP64 spots,
not full-grid verification. Do not compare profiled timings to unprofiled
timings or sum overlapping components.

## Follow-up after the completed 51-run ratio screen

The frozen screen (`0053e01`) selects fixed33, fixed30, fixed40 for 34, 48,
64 GiB respectively, along with all three adaptive policies. These are
exploratory candidates, not proven winners. Next run:

```bash
bash scripts/team_research.sh plan confirm
bash scripts/team_research.sh confirm     # 54 jobs: 3 geometries x 6 modes x 3 repeats
bash scripts/team_research.sh plan tile-focus
bash scripts/team_research.sh tile-focus  # 48 jobs: 3 geometries x 4 tiles x 4 modes
```

Confirm uses the original tile default and 12 steps, includes tail and tail2,
rotates mode order per geometry, and defaults to three independent matched
sets. Do not include the earlier screen in these repetitions. Tile-focus
uses default, 8, 16, 32 planes and includes both GPU controls, the frozen
fixed ratio and work sharing at *each* tile size. In particular, a larger
tile may help GPU-only more than hybrid; do not compare a tuned hybrid
against an untuned GPU. A later confirmation of tile-screen winners should
use a new frozen RESEARCH_PLAN and the same cap and geometry.

The collector now adds aggregate.csv (median/min/max, planned and valid
counts) and matched_comparisons.csv (per-set speedups). The conservative
reference takes the lower READY_MS of tail and tail2 in each matched set;
it is a measured-control envelope, not a claim against all GPU solvers.
Only complete PASS matches contribute to speedups; check planned counts
and jobs.tsv before reporting. Since each mode runs in a separate Slurm
allocation, matched sets are not same-allocation experiments.

The historical ratio CSV is unchanged. To regenerate aggregate tables from
a copied historical result directory, run the collector with its plan.json
and directory as --out. The team kernels and pins remain untouched.

## Follow-up after confirmation and tile-focus (`2b90cb5`)

The [102-run evidence](results/gpu4-confirm-tile-20261217/README.md) changes the interpretation: the default-tile speedup does not survive tuned GPU-only comparisons in the single-run tile screen. The fastest tile-focus GPU-only vs Hybrid READY times are 9.717 vs 9.839 s (34 GiB), 25.961 vs 26.867 s (48 GiB), and 45.347 vs 46.599 s (wide 64 GiB). Each mode is allowed its own best observed tile in those descriptive minima; the collector's ratios remain **same-tile** comparisons.

Run the new targeted probe before broad default-tile sweeps:

```bash
bash scripts/team_research.sh plan joint-focus-wide
bash scripts/team_research.sh joint-focus-wide  # 18 jobs: wide 64 GiB, tiles 16/32
# OR (includes the wide subset):
bash scripts/team_research.sh joint-focus       # 54 jobs: 3 shapes x 2 tiles x 9 variants
```

The screen retains the originally frozen fixed ratios (33/30/40), adds fixed0 (hybrid-path zero-CPU diagnostic), fixed10 and fixed20, and tests steal, guided, feedback and both GPU-only controls. The wide case comes first in the full suite. Uses the existing solver, same 12 steps, two cores, T=2, buffer cap and validation. Test tile8/16 on 34 GiB and tile16/32 on 48 and 64 GiB. These are screening choices, not guaranteed optima (tile32 is the upper endpoint of the earlier focused screen). Check actual CPU spill fraction because integer tile assignment can quantize fixed percentages. For 64 GiB the prior steal tile16 used ~26.1% of spill instead of the default ~36.2%, motivating the lower ratios. Use the same-tile collector and also compare best GPU vs best Hybrid per geometry across tiles. Independent confirmation must retain the best GPU configuration(s) and use fresh allocations; do not pool a screen with confirmation or treat selected minima as confirmed. Further tile expansion should be considered only with valid capacity and actual tile realization.

If tuned GPU-only still wins, report that negative result rather than force CPU participation. A new integration algorithm would decouple CPU claim size from GPU tile size or schedule host copies and stencil work based on measured critical-path costs. That is a proposed next implementation; no change to kernels in this commit.

## Follow-up after joint tile/share screen (`89a67d8`)

The [54-run screen](results/gpu4-joint-focus-20261218/README.md) passed sampled FP64 and common-site parity. Tail2 was fastest at every tested shape/tile, with separate cross-tile GPU/Hybrid minima of 9.387/9.804 s, 25.642/26.039 s and 44.660/44.852 s. The wide case is effectively a near tie in this single screen. At tile16 in the wide case, steal's total PCIe payload decreased from 264.656 to 201.000 GiB, while CPU time was 29.69 s of the 30.03 s solver loop. Do not add overlapping timers.

### CPU-local T=2 batching (experimental solver implementation)

`PPFP_CPU_BATCH_PLANES` limits the number of owned planes per independent CPU temporal batch, not the GPU's ownership tile. T=2 CPU batches recompute their own first-step dependency halo, write disjoint output interiors, and reuse a smaller intermediate buffer; T=1 is unchanged. `PPFP_CPU_CLAIM_TILES` allows one rather than two ownership tiles per claim (guided's existing smaller final claims remain). Unset options retain historical behavior. This is integration code, not a change to either upstream stencil kernel. It reduces the scratch footprint but might increase redundant work; no performance improvement is asserted until GPU4 runs. Metrics include CPU_BATCH_PLANES, CPU_CLAIM_TILES and CPU_SCRATCH_BYTES. The host unit test exercises the actual batch helper with an exact two-field toy stencil, varying strides, physical/internal seams, depths and batch sizes.

```bash
bash scripts/team_research.sh plan cpu-batch-wide
bash scripts/team_research.sh cpu-batch-wide  # 16 jobs, 64 GiB, tile16/32
# OR run full set (includes wide):
bash scripts/team_research.sh cpu-batch       # 48 jobs
```

Each tile includes tail, tail2, steal, steal-b4, steal-b8, steal-b16, steal-c1, steal-b8-c1 (b = CPU sub-batch planes, c = CPU claim tiles). The collector verifies candidate CPU work and realized settings. On 64 GiB tile16, the nominal T=2 scratch falls from 576 MiB to 192 MiB with b8; halo recomputation can trade off memory locality. Tune only on this screen, then independently confirm the best observed GPU and Hybrid configurations (including distinct tiles where appropriate). If Hybrid does not win, retain the negative result and choose GPU-only for the measured case rather than force CPU work. The proposed automatic mode-selection policy has not yet been implemented.

## Report closure after CPU-batch screen (`75ea898`)

[48/48 PASS](results/gpu4-cpu-batch-20261218/README.md) (3/3 CTest). The wide 64 GiB single-run minimum is 45.009 s steal vs 45.137 s tail2 (0.28% advantage), whereas the previous joint screen favored tail2 by 0.43%. Batch8 reduces scratch to 192 MiB but slows compared with default steal (576 MiB). Stop screening ever more batch sizes for the main report. The appropriate claim is a measured near tie until independent confirmation.

### Capacity/traffic-aware automatic dispatch

The `team-auto` integration mode reads available CUDA memory and the requested cap (or reserves 256 MiB when possible if none is requested), checks whether the full double buffer fits, and otherwise searches feasible powers-of-two tiles through 32. For slot count, tile, resident and streamed planes use the same geometry as the GPU-only tail path. If `R` resident planes, `K` streamed planes, `N` streamed tiles, and epoch depth `t`, the modeled GPU-only host payload per epoch in U+V plane pairs is `2K+1+2t(N-1)`; add resident initialization and gather `2R-depth` and handle an odd final epoch. Choose minimum total payload, breaking ties in favor of smaller tiles. This model ignores PCIe/host overlap, allocation costs, cache and GPU kernel throughput, so it is not a proof of minimum READY_MS. Select tail2 only with two available host cores, else tail. Keep original GPU and Hybrid modes unchanged and do not auto-enable CPU stencil until there is robust evidence. The policy is opt-in and not a runtime benchmark. `AUTO_MODE`, realized tile, staging threads and `SELECT_MS` are recorded; selection time is included in READY_MS. Host capacity and explicit payload iteration tests pass; CUDA execution and timings are unmeasured.

### Fixed report campaign

```bash
bash scripts/team_research.sh final-confirm      # 27 jobs; default 3 sets
bash scripts/team_research.sh report-scale       # 24 jobs
bash scripts/team_research.sh report-mechanisms  # optional 9 jobs
```

Use the 27-job confirmation first. Each set contains tail2 at the best observed fixed tile, the credible genuine hybrid at its own frozen tile, and auto for 34/48/64 GiB. Rotate modes per trial and reverse geometry order. Do not include previous screens in these repeats. Controls are tail2, not the minimum of new controls chosen after timing. The collector adds `report_matched.csv` and `report_aggregate.csv`; compare fixed control to candidate across prescribed tiles, retain per-set ratios, medians, ranges and wins; exclude failed/missing pairs. `report-scale` covers 16/28/32/40/56 GiB at 12 steps (resident versus fixed hybrid and auto when fitting; tail2 versus guided plus auto when overflowing) and 64 GiB wide at 4/20/32 steps (tail2/steal/auto). These are descriptive hold-out diagnostics, not repeated claims. `report-mechanisms` compares 64 GiB with one or two host cores and T=1/T=2, keeping per-core/depth matched comparisons separate. No need to execute all 240 old default-tile size/steps/depth/cores jobs for a 15-minute report. No synthetic numbers in the deck.
