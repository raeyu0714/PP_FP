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
