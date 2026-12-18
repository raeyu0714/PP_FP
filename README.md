# PP_FP: Gray–Scott CPU/GPU cooperation

Self-contained 3D, two-field S7 stencil and a common benchmark. Compares OpenMP CPU-only, CUDA-resident GPU-only, and genuine CPU+GPU Z-slab cooperation with either a fixed or an input-aware split. Hybrid T=1 is the integration baseline, not a claim of speedup over a resident GPU.

## Final-project status (2026-12-19, Taiwan time)

**Research question:** When does CPU stencil work improve end-to-end performance over a strong GPU-only implementation, and how should the two available host cores and GPU memory be allocated?

### Latest evidence: confirmation and tile sensitivity

[Evidence commit `2b90cb5`](https://github.com/raeyu0714/PP_FP/commit/2b90cb5a8bd4c16d98b150efc0b51c6fd34febd8) adds **54/54 confirmation runs and 48/48 tile-focus runs, all PASS**. Both builds and both CTest gates passed. All rows report sampled FP64 and common-site parity; not whole-grid FP64. Each run has its own allocation on GPU4, two host cores, 12 steps, T=2.

The earlier [51-run ratio screen](benchmark/results/gpu4-research-ratio-20261217/README.md) was exploratory and is not included in these independent repetitions.

Default tile: median of three per-set `min(tail, tail2) / hybrid` READY ratios:

| Working set | Candidate | Median Hybrid READY (s) | Median speedup | Wins vs both |
| --- | --- | ---: | ---: | ---: |
| 34 GiB | feedback | 10.292 | 1.0156× | 3/3 |
| 48 GiB | steal | 31.557 | 1.0326× | 3/3 |
| 64 GiB (wide) | guided | 63.329 | 1.1202× | 3/3 |

These candidates were selected from the confirmation results, not independently confirmed as the best policy. The 34 GiB effect is small.

Tile-focus, one run per setting; fastest observed GPU-only and fastest observed Hybrid in this **same screen**, each allowed its own tile:

| Working set | Fastest GPU-only (s) | Tile | Fastest Hybrid (s) | Tile | GPU / Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| 34 GiB | 9.717 (tail2) | 8 | 9.839 (steal) | 8 | 0.988× |
| 48 GiB | 25.961 (tail2) | 32 | 26.867 (steal) | 16 | 0.966× |
| 64 GiB (wide) | 45.347 (tail2) | 32 | 46.599 (steal) | 16 | 0.973× |

**The apparent Hybrid advantage disappears against the tile-tuned GPU control in this screen.** Neither the frozen fixed policy nor steal won against the faster matched GPU-only mode at any of the nine explicit 8/16/32 tile combinations. Guided and feedback were not tested with explicit tiles. The 64 GiB default-tail2 READY time fell from 70.578 to 45.347 s with tile32. This is a single-run exploratory observation, not a verified production rule. See [raw confirmation and tile results](benchmark/results/gpu4-confirm-tile-20261217/README.md).

### Joint tile/CPU-share screen (2026-12-18)

[Evidence commit `89a67d8`](https://github.com/raeyu0714/PP_FP/commit/89a67d8ee2371fae8363e08213e20d1077aae43f): **54/54 PASS**, sampled FP64 and common-site parity; all measurements use two host cores, 12 steps, T=2, and separate allocations. One observation per configuration; descriptive cross-tile minima, excluding zero-CPU fixed0 from Hybrid:

| Working set | Fastest GPU-only (s, tile) | Fastest Hybrid (s, tile) | Hybrid slowdown |
| --- | ---: | ---: | ---: |
| 34 GiB | tail2 9.387, 16 | guided 9.804, 8 | 4.44% |
| 48 GiB | tail2 25.642, 32 | guided 26.039, 32 | 1.55% |
| 64 GiB (wide) | tail2 44.660, 16 | steal 44.852, 16 | 0.43% |

Tail2 won all six shape/tile groups in this screen. The 64 GiB difference is small and not independently confirmed. At 64 GiB tile16, steal reduced total measured PCIe payload from 264.656 to 201.000 GiB (24.1%) but the CPU worker was busy for about 29.69 s of its 30.03 s loop. CPU computation and host staging compete for limited resources; transfer reduction does not by itself prove an end-to-end gain. See [raw joint screen](benchmark/results/gpu4-joint-focus-20261218/README.md).

### Experimental CPU-local blocking

The new CPU batch implementation keeps GPU tile ownership and cap unchanged. Within a claimed range, two-step CPU computation can process smaller independent Z batches with their own halos. The same intermediate buffer is reused. On the wide geometry at GPU tile16, the old nominal maximum scratch is 576 MiB; a CPU batch of 8 reduces it to 192 MiB (two FP32 fields, including four halo planes). Smaller batches can duplicate first-step halo work, so elapsed-time benefit was unmeasured at implementation time. One-tile CPU claims are also an opt-in alternative to the historical up-to-two-tile claims. The default policy and GPU controls are unchanged.

### CPU-local batching results (2026-12-19, Taiwan time)

[Evidence commit `75ea898`](https://github.com/raeyu0714/PP_FP/commit/75ea89864fd0a16c080eae77301581a5f2de0c82): **48/48 PASS**, build and 3/3 CTest passed, sampled FP64 and common-site parity. One run per configuration, 12 steps, two cores, separate allocations. Cross-tile descriptive minima:

| Working set | Fastest GPU-only (s, tile) | Fastest Hybrid (s, tile) | Relative Hybrid |
| --- | ---: | ---: | --- |
| 34 GiB | tail2 9.625, 16 | steal 9.952, 8 | slower |
| 48 GiB | tail2 25.529, 32 | steal-b8-c1 26.576, 32 | slower |
| 64 GiB (wide) | tail2 45.137, 16 | steal 45.009, 16 | 1.0028× speedup |

The wide case differs by only 127.587 ms. The preceding joint screen slightly favored tail2, so the evidence indicates a near tie, not a robust Hybrid win. Default steal remains the fastest wide Hybrid in this screen. Batch8 reduced scratch from 576 to 192 MiB but took 46.539 s rather than 45.009 s at tile16. No smaller-batch performance benefit is established. See [raw CPU-batch screen](benchmark/results/gpu4-cpu-batch-20261218/README.md).

### Conservative automatic dispatch (new, not yet GPU4-validated)

`team-auto` selects resident GPU when the full FP32 double buffer fits the available cap (if no explicit budget is supplied, keep 256 MiB headroom when possible). Otherwise it chooses the feasible power-of-two tile (up to 32 owned Z planes) minimizing modeled GPU-only U/V payload across all epochs, including halo transfers, initial upload and final gather. It uses two staging threads only when two host cores are available, otherwise one. The measured Hybrid advantage is not robust, so this conservative selector **does not automatically assign CPU stencil cells**; explicit Hybrid modes remain available. This is a geometry/cap/step-aware heuristic, not a measured runtime autotuner or a guarantee of fastest elapsed time.

### Remaining report experiments (compact frozen plan)

| Suite | Planned jobs | Status |
| --- | ---: | --- |
| ratio | 51 | Complete (exploratory) |
| confirm | 54 | Complete (default tile) |
| tile-focus | 48 | Complete (exploratory) |
| joint-focus | 54 | Complete (exploratory) |
| cpu-batch | 48 | Complete (exploratory) |
| final-confirm | 27 | Pending; primary report evidence |
| report-scale | 24 | Pending; compact size/steps sweep |
| report-mechanisms | 9 | Pending; optional depth/core diagnostics |

```bash
bash scripts/team_research.sh plan final-confirm
bash scripts/team_research.sh final-confirm     # three independent sets
bash scripts/team_research.sh report-scale     # 24 one-run diagnostics
bash scripts/team_research.sh report-mechanisms # optional 9
```

Final confirmation freezes the earlier observed strong GPU control and credible Hybrid candidate per shape (34 GiB: tail2/16, guided/8; 48 GiB: tail2/32, guided/32; wide 64 GiB: tail2/16, steal/16), plus the new automatic selector. Do not tune on these repeats. The new report collector compares prescribed configurations even where tile sizes differ and retains per-set ratios and ranges. All modes run in separate allocations. Report-scale uses new compact 16/28/32/40/56 GiB size points and 4/20/32 steps on the wide geometry. These single-run diagnostic points are not confirmation; the 32-step cases use finite/fixed sampled parity rather than independent FP64. The optional mechanics suite compares depth and one/two host cores.

The original size, steps, depth and cores presets remain available but are not required for the 15-minute report; they use default tile and would not establish a tuned-GPU win. See [research protocol](benchmark/RESEARCH.md) and [15-minute report outline](docs/FINAL_REPORT.md). The upstream CPU/GPU kernels and pins remain unchanged. Do not fill missing results with estimates. Check allocation limits and retain failures/timeouts.

---

## Earlier results: GPU4 ten-case screen

**Partial CPU/GPU spill work-sharing was fastest in all five overflow screens.** At 64 GiB and 32 steps, dynamic spill achieved **1.142×** and **1.187×** speedups over the GPU-only resident-tail baseline in the two tested shapes. Fixed 33% also beat GPU-tail in both; dynamic was only about 2% faster than fixed33, so the evidence is stronger for **partial CPU offload** than for the dynamic scheduler itself.

[Run notes](benchmark/results/gpu4-matrix-screen-20261217/README.md) · [Raw CSV](benchmark/results/gpu4-matrix-screen-20261217/20261217_120330_team_matrix_all_XEf8Jx/matrix.csv) · [Full comparison JSON](benchmark/results/gpu4-matrix-screen-20261217/20261217_120330_team_matrix_all_XEf8Jx/matrix.json). Solver/runner source: [`58ac0d0`](https://github.com/raeyu0714/PP_FP/commit/58ac0d0f16821b36bc9592bc3527e3d718d5258f). Evidence snapshot: [`22ee114`](https://github.com/raeyu0714/PP_FP/commit/22ee114e015e61993f6fd6db08e663b2b27327ea).

All times below are `READY_MS` converted to seconds: input ready in host RAM to output ready in host RAM, including setup, allocation, transfers, synchronization, and teardown. Input generation, CUDA context creation, and validation are outside this timer. Loop and process wall times are kept separately. Each cell is **one scored run** in a separate Slurm allocation on GPU4 (RTX 5090, CUDA 13.3, two CPU cores, 96 GiB host memory requested, T=2, `OMP_PROC_BIND=false`). Ratios are calculated before rounding.

**Fits on GPU.** These five cases compare GPU-resident with CPU-only, not Hybrid.

| Case | CPU only (s) | GPU resident (s) | CPU / GPU |
| --- | ---: | ---: | ---: |
| S1 | 0.318 | 0.033 | 9.52× |
| S2 | 2.464 | 0.045 | 54.19× |
| M1 | 29.654 | 0.337 | 87.92× |
| F30A | 115.728 | 4.426 | 26.14× |
| F30B | 117.239 | 4.429 | 26.47× |

**Exceeds GPU memory.** GPU-tail keeps a suffix resident and streams the rest. Static Hybrid sends the entire nonresident region to the CPU. Fixed33 and dynamic share the same partial-spill solver; fixed33 assigns 33% of eligible tiles to the CPU. All use the same 32,598,130,688-byte cap; wide grids round down 16 MiB in actual allocation.

| Case | GPU-tail (s) | Static Hybrid (s) | Fixed33 (s) | Dynamic (s) | GPU-tail / dynamic | Fixed33 / dynamic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O34A | 11.118 | 12.078 | 10.661 | 10.539 | 1.055× | 1.012× |
| O34B | 12.947 | 12.424 | 12.175 | 12.060 | 1.074× | 1.010× |
| O48 | 33.467 | 39.490 | 32.370 | 31.530 | 1.061× | 1.027× |
| O64A | 138.662 | 151.182 | 124.058 | 121.427 | 1.142× | 1.022× |
| O64B | 181.283 | 155.192 | 156.007 | 152.726 | 1.187× | 1.021× |

At 64 GiB, dynamic reduced process wall time as well: 182.66 → 165.57 s (O64A) and 225.47 → 196.94 s (O64B). The wide case is a useful timing example: static Hybrid's loop was faster than dynamic (116.93 vs 136.26 s), but dynamic still returned the full result sooner (152.73 vs 155.19 s). Less setup and gather time outweighed the slower loop. The two 64 GiB shapes are matched on size and steps, but the 34–48 GiB screens run 12 rather than 32 steps, so differences across sizes cannot be assigned to size alone.

The complete screen passed all 30 jobs. The 12-step runs use independent FP64 spot checks. For runs longer than 20 steps, including both 64 GiB cases, validation checks finite values and fixed boundaries at selected sites and compares common sites across modes (24 for the overflow cases), not the full FP64 trajectory. The initial incomplete launcher attempt is not part of the table.

### Follow-up experiments (completed; historical protocol)

The 36-job follow-up has completed. See [results](benchmark/results/gpu4-matrix-followup-20261217/README.md). To reproduce it without repeating the ten-case screen:

```bash
TEAM_MATRIX_PLAN=1 bash scripts/bench.sh team matrix followup
CPUS=2 bash scripts/bench.sh team matrix followup
```

This launches 36 jobs by default: four GPU-resident/Hybrid jobs at the original
24-step F30 shapes, then eight same-shape 12-step O64 jobs with independent
FP64 spot checks, then 24 original 32-step O64 confirmation jobs. The prior
screen is not included in the three new confirmation runs. Pick an
individual follow-up case (`F30AH`, `F30BH`, `O64AS`, `O64BS`) if needed.
The short FP64 checks are not a substitute for the separate 32-step timing.

1. **Confirm the 64 GiB result first.** Repeat O64A and O64B with the same cap, shapes, 32 steps, seed, and two cores. Retain GPU-tail, static, fixed33, and dynamic with rotated order. Aim for three valid comparisons per shape and report the individual ratios as well as the median. Use fixed33 versus dynamic to check whether the roughly 2% gap persists; do not tune the ratio on the confirmation runs. The launcher now disables Slurm stdin forwarding and lists every planned job before submission, so unlaunched rows cannot be mistaken for a complete campaign.
2. **Fill the resident Hybrid gap.** Repeat F30A and F30B at their original 30 GiB and 24 steps with GPU-resident and genuine fixed CPU/GPU computation (`hybrid-team`), using the same 30 GiB memory budget and prespecified CPU slices (16 Z planes for `F30AH`, 8 for `F30BH`). Do not force artificial spill to run the dynamic mode. The earlier single-shape FIT30 comparison (3.96 s resident, 4.07 s Hybrid) used a different protocol and is not a substitute.
3. **Strengthen correctness separately from timing.** Run short independent FP64 spot checks on the two 64 GiB geometries before treating the long-run measurements as final. Keep the long-run sampled parity label unchanged.

## Team crossover experiment (GPU4)

From the login node, with NumPy available, run:

```bash
CPUS=2 bash scripts/bench.sh team           # mandatory smoke, then bounded quick sweep
CPUS=2 bash scripts/bench.sh team smoke     # correctness only
```

The wrapper checks out exact [CPU](https://github.com/yuhsuncheng5-tech/stencil3d/tree/3d9ff171b470b0e744957801ec2591e92e83543a)
and [GPU](https://github.com/yuhsuncheng5-tech/stencil3d/tree/7ab53f4d3a2091288dce31392558433c0be62e86)
revisions in `build-gpu4/pins` before requesting a GPU. For offline submission,
set `PPFP_UPSTREAM_CPU` and `PPFP_UPSTREAM_GPU` to clean clones at those commits.
The CPU-only and Hybrid modes link the team's native OpenMP CPU API; SIMD depends on
the worker's actual ISA. The GPU paths use the team's streaming kernel and shared
launcher, with the auto dispatch policy for the resident control. Legacy benchmarks
below do not change.

- **Quick**: after T=1/T=2 seam, odd, even and zero-step tests, sweep
  256×256×{128,224,228,256}, 10 steps, **224 MiB emulated working-buffer cap**.
  Full FP64 checks throughout. The last shape also runs CPU-only. The performance
  input is seeded nonuniform data across the whole grid, not the historical R14
  center perturbation. All modes at one size use the same file.
- **Controls**: where the grid fits, `gpu-team` uses the whole GPU. Under spill,
  `gpu-team-tail` keeps a suffix on the GPU, streaming the rest through bounded
  staging slots counted against the same cap. Its tail depth T is screened at
  1 and 2. Any resident result above budget is a reference only, never the
  eligible comparison. This isn't a claim against every possible GPU algorithm.
- **Hybrid**: CPU owns k low-Z interior planes. GPU owns the rest. For T=2,
  k must be at least max(1, NZ − floor(cap / (16 NX NY)) + 1). The extra plane
  allows the GPU to read two neighboring layers. The script screens this cut
  and a feasible throughput-based cut predicted from a separate CPU/GPU pilot,
  then fixes the cut during measured trials. It checks the split and byte budget.
  This is an offline screen, not a fully tuned online scheduler.
- **Scoring**: `results/*_team_*/team.csv` and `team.log` contain paired, rotated
  trials. `READY_MS` is host input ready to host result ready, including setup,
  allocations, transfers, synchronization and teardown, excluding CUDA context
  creation, disk I/O and offline tuning. Report loop-only `TIME_MS` and
  `process_ms` (includes file I/O and startup) separately. The team transfer-byte
  totals include initialization and gather. Never sum overlapping component times.
  At least five paired trials, all wins, and median GPU-ready/Hybrid-ready ≥1.10×
  flags a **candidate**. Repeat in another allocation before claiming a crossover.
  `TRIALS` changes the count; `TEAM_Z=224,225,226` refines a range.
  `TEAM_STEPS` overrides 10 steps (2–100 quick, 2–20 large/physical).

**Large is opt-in**: first check the job RAM limit and user scratch quota. Use
node-local scratch; this benchmark writes many GiB per trial. Example:

```bash
CPUS=2 TEAM_MEM=64G WALLTIME=01:30:00 bash scripts/bench.sh team large
```

Large uses 1024² XY, 10 steps; it screens 16 GiB, both sides of the post-context
free-memory budget (minus 512 MiB), the first Z above reported total VRAM and
36 GiB. `budget-spill` is not physical overflow. Only `physical-overflow` means
the full FP32 ping-pong layout exceeds total VRAM. The runner checks available
RAM, cgroups and scratch space before creating the large input. At 36 GiB
allow at least 47 GiB available RAM plus ~40 GiB free scratch (more RAM if tmpfs).
Set `TEAM_SCRATCH` to override Slurm scratch. Quotas are site-specific.
Large rows are **SAMPLE_FP64 only**: independent FP64 dependency cubes check selected
points on fixed faces, in the interior and across seams. Errors outside sampled
points are not ruled out. The mandatory small gate still uses full FP64.

### Focused real VRAM overflow

After the small matched-cap test, use the dedicated physical suite rather than
rerunning the emulated capacity sweep:

```bash
CPUS=2 TEAM_MEM=64G bash scripts/bench.sh team physical
```

It runs the mandatory small FP64 smoke gate, measures actual memory, and uses
1024² XY with three default Z points: 8 planes below the safe fit limit, the
first plane count strictly above **CUDA-reported total VRAM**, and 2304 (36 GiB)
if the latter is also oversized and distinct. These sizes describe requested
FP32 U/V double buffers, not necessarily the minimum memory for every possible
GPU implementation. The common budget is post-context free memory minus 512 MiB,
rounded down to complete planes. The below-limit control uses optimized
resident GPU; actual overflow compares the GPU with only its tail streamed
against Hybrid under the same cap. Both are the same team solver as above.

Set `TEAM_SCRATCH` to node-visible scratch with enough quota (about 40 GiB free
for the 36 GiB case), and allow at least 47 GiB available RAM for that case
before headroom from other jobs (more for tmpfs). The test checks available
RAM and free disk before each size and removes that size's temporary files
before advancing. It cannot infer per-user filesystem quota. An insufficient
resource or validation error stops the sweep; any finished CSV rows remain.

`TEAM_PLAN_ONLY=1` runs the build and mandatory smoke and records the
live plan without creating large inputs or requesting the large RAM budget.
`TEAM_Z` lets you select points for a second allocation. `TEAM_STEPS`, `TRIALS`,
`WALLTIME`, and `CASE_TIMEOUT` remain available. Check
`results/*_team_physical_*/physical-plan.json`, `team.csv`, and `team.log`.
As with `team large`, physical rows use sampled FP64 (including seams), not
full-grid verification. Use `READY_MS` and paired repeats to assess performance;
file I/O is not included in that timing.

### Locked 10-step follow-up to the 2-step overflow probe

```bash
CPUS=2 bash scripts/bench.sh team ten
```

This runs two sequential GPU4 allocations by default, **five minutes each**,
requesting 96 GiB of host RAM. Each allocation runs the full-FP64 smoke
gate, then one large warm-up pair and one scored pair with sampled FP64
checks (including boundaries and seams). It reverses the scored order in
the second allocation. Compare the paired hybrid and resident-tail results
as a small screen, not a five-pair result.

Both GPU modes use T=2 at 1024×1024×2007 for 10 steps. The cap is locked
at 32,598,130,688 bytes (1,943 Z-plane equivalents); Hybrid is locked to
65 CPU planes. This matches the 2-step control's budget and split, with
no retuning. The runner stops if the full layout fits CUDA-reported total
VRAM, the fixed cap plus a 256 MiB safety reserve does not fit free VRAM, or
host RAM/scratch is insufficient. The original sweep derived this same cap
using a 512 MiB reserve; the fixed test tolerates some free-memory variation
without changing the cap. Scratch defaults to `/tmp`; override
with `TEAM_SCRATCH` only if available space and quota suffice. Allow about
36 GiB free scratch (RAM-based scratch also needs extra RAM).

`TEAM_ALLOCATIONS=1` runs one job; `TEAM_PLAN_ONLY=1` runs the smoke gate and
records the live plan without large inputs. See `results/*_team_ten_p*/`
for per-job plan, logs, and CSV with `READY_MS`, loop `TIME_MS`, and process
wall. The log also shows non-loop wall time and setup/gather where the solver
provides phase timers. Read total ready time and loop time separately; their
difference is not pure transfer time. This preset ignores `TEAM_STEPS`,
`TEAM_Z`, `TRIALS`, and `WALLTIME` to keep the protocol fixed.

### Fixed report datasets: calibrate, then validate

```bash
CPUS=2 bash scripts/bench.sh team report              # FIT30 and EDGE31 only
CPUS=2 bash scripts/bench.sh team report edge-confirm # finish the two remaining EDGE31 pairs
CPUS=2 bash scripts/bench.sh team report over         # held out until the rule is fixed
```

| Command suffix | Dataset | FP32 working set | Role | CPU Z planes | GPU-only reference |
| --- | --- | ---: | --- | ---: | --- |
| `fit` | FIT30, 1024×1024×1935 | 30.234 GiB | Fits; negative control | 1 | Resident |
| `edge` | EDGE31, 1024×1024×2007 | 31.359 GiB | Just physically over the original device's runtime-reported total; calibration | 65 | Resident-tail |
| `edge73` | EDGE31, same input | 31.359 GiB | Optional cut sensitivity, calibration only | 73 | Resident-tail |
| `over` | OVER34, 1024×1024×2176 | 34 GiB | Larger physical overflow; held out | 234 | Resident-tail |

All cases use 10 steps, T=2 in both modes, a 32,598,130,688-byte device
buffer cap (1,943 Z-plane equivalents), two CPU threads, and the same
deterministic input generator as `team ten`. The test derives the minimum
hybrid cut from the cap; `edge73` explicitly adds eight planes. It does not
choose a winner or tune on the held-out input. Freeze the mode/cut rule using
FIT30/EDGE31 before measuring OVER34. This is the fixed benchmark for designing
and testing that rule, not the final adaptive solver. `report all` is available
for later re-runs without `edge73`.

`edge-confirm` runs only EDGE31 on two new allocations, sequentially. It fixes
10 steps, T=2, 65 CPU Z planes and the original device buffer cap. Scored pair
indices continue at 4 and 5, Hybrid-first then GPU-tail-first, following the
three existing EDGE31 pairs in `8707c3a` and `fc42bce`. It never measures OVER34
and ignores `TEAM_ALLOCATIONS` for this two-pair confirmation. A plan-only run
still launches only one allocation. Evidence is in `results/*_team_report_edge_confirm_*/`.

Each dataset requests an independent five-minute, 96 GiB job with one
warm-up and one scored pair. Use `TEAM_ALLOCATIONS` (1–5, default 1 per dataset)
to repeat; the order alternates. Each job runs the small full-FP64 smoke gate,
checks live capacity class, a 256 MiB device reserve and RAM/scratch, then uses
sampled FP64 on the large data. A wrong class or insufficient memory stops before
the large input is written; completed results stay in `results/*_team_report_*/`.
Use `TEAM_PLAN_ONLY=1` to see its plan without a large run, and `TEAM_SCRATCH` to
override `/tmp`. Keep the measured ready, loop, and process wall scopes separate;
the result compares these fixed T=2 implementations, not every possible GPU-only
implementation. Existing `team ten` and its output format remain unchanged.

### Big experiment: 34/36/48 GiB and time-budgeted long 48 GiB

```bash
CPUS=2 bash scripts/bench.sh team big       # stop at the first failed stage
```

This sequential campaign requests separate Slurm allocations, each at most
five minutes with two CPUs and 96 GiB host RAM by default. It first runs the
existing **file-based** 34 GiB report holdout unchanged. It then tests **generated
in memory** 36 GiB (1024×1024×2304) and 48 GiB (1024×1024×3072), both 10 steps,
one warm-up pair and one scored pair per allocation. Both implementations use
T=2 and the same 32,598,130,688-byte device buffer budget. The minimum Hybrid
cuts are 362 and 1130 CPU-owned planes, versus the GPU-only resident-tail
implementation under the same cap. Do not infer a size-only effect between
the file-based and generated inputs; use the 36/48 pair for same-protocol scaling.

The short 48 GiB measurements set a **common even step count** for the long
48 GiB experiment. The planner targets about 180 seconds of pure GPU solver
loop time where possible, but can lower it if either mode's estimated complete
process time would exceed 220 seconds with safety factors. Each long
allocation runs only one full-size timed process; its smoke gate uses a tiny
grid, not a giant warm-up. There is no guarantee a particular wall time will
be reached. The launcher refuses to start when its predicted process cannot
fit the remaining job deadline. Compare `READY_MS`, loop `TIME_MS`, and
cold process elapsed separately; input generation and spot checking are not
part of solver-ready time.

Generated runs preflight strict overflow, CUDA free memory (fixed cap plus
256 MiB), and job RAM/cgroups after a tiny generated smoke run. Budget roughly
47 GiB host availability for 36 GiB and 62 GiB for 48 GiB. They create no
large scratch files; the original 34 GiB holdout still needs file scratch and
may use `TEAM_SCRATCH`. Short generated runs validate sampled points against
FP64; long runs check finiteness and fixed boundaries at selected points and
compare deterministic common-site values across modes, **not FP64** or whole-grid
equality. A single scored pair is a screen, not a final speed claim.

Use `big over`, `big 36`, or `big 48` for separate stages. To resume the long
stage from a matching checkout and prior generated 48 GiB short result:

```bash
CPUS=2 TEAM_BIG_CALIBRATION=/path/to/48_p1/result.json bash scripts/bench.sh team big long48
```

`TEAM_ALLOCATIONS` (1–5) repeats each stage; `TEAM_MEM` can adjust the host RAM
request. A separately started short run must be from the same commit and
protocol. `TEAM_PLAN_ONLY=1` runs only small capacity/validation probes; it
does not spend the calibration or long budget. Find `big.csv`, raw logs,
`result.json`, the computed `long48-plan.json`, and paired comparison JSON
under the printed `results/*_team_big_*/` campaign directory. For the file-based
holdout use the report path printed in `over34-launch.log`.

### 48 GiB dynamic spill balance

```bash
CPUS=2 bash scripts/bench.sh team dynamic
```

The same seeded generated input (1024×1024×3072, 48 GiB) runs for 12 steps
with T=2 and a fixed 32,598,130,688-byte device-buffer cap in three modes:

- `gpu-team-tail`: GPU resident region plus GPU-streamed overflow.
- `hybrid-team`: the static Hybrid control assigns all 1,130 overflow planes
  to CPU. Its GPU region stays resident.
- `hybrid-team-dynamic`: the GPU keeps a resident region while CPU workers and
  GPU streaming dynamically claim parts of the overflow. Report actual CPU,
  streamed GPU and resident GPU plane-step updates; the GPU staging area is
  charged to the cap. Do not assume the same physical GPU/CPU boundary as
  static Hybrid. The native dynamic subprocess disables libgomp thread
  binding so the coordinator and CPU worker can use both allocated cores;
  baseline bindings are unchanged.

Each mode gets a separate, at-most-five-minute Slurm allocation with two
CPUs and a 96 GiB host RAM request. Each job passes the tiny FP64 smoke gate,
does one large timed process and spot-checks against FP64. No large files or
large warm-up. The harness checks capacity and job RAM before each large run
and compares identical validation sites across modes after the jobs finish.
If CPU work is zero, any timing is a diagnostic, not a mixed-work win.

`TEAM_ALLOCATIONS=2` repeats the matched set, rotating mode order.
`TEAM_STEPS=8` (or another even count 4–20) reduces the wall-time demand
without changing the shape. Use `TEAM_DYNAMIC_FIXED=1` for an optional
fourth job on the same dynamic path with a fixed 33% share of eligible
spill **tiles**, not exact planes or elapsed time. `TEAM_PLAN_ONLY=1` runs
only small probes. `TEAM_MEM` can override the host RAM request.
Find per-job raw metrics, `big.csv` and `p1_comparison.json` under the printed
`results/*_team_big_dynamic_*/` path. Compare ready, loop and process times
separately, and repeat across allocations before drawing a final speed claim.

## GPU4: submit like PP-HW4

From the PP_FP checkout on the GPU4 login node:

```bash
bash scripts/bench.sh all smoke                  # build and validate all four modes
bash scripts/bench.sh all R14                    # smoke, then five measured trials per mode
bash scripts/bench.sh all A01 A05                # shape comparison in one allocation
CPUS=8 TRIALS=3 bash scripts/bench.sh all R14     # adjust to the available allocation
```

Uses `srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1`, CUDA module `cuda/13.3`, and a five-minute default. Builds on the allocated node and stops on a build or smoke failure. It never calls the HW4 judge. Output is written under `results/<timestamp>_<mode>_*`: `srun.log`, `environment.log`, `build.log`, `smoke.csv`, `bench.csv` (for perf), and `run.exit`. `WALLTIME`, `CPUS`, `TRIALS`, `WARMUP`, and `CASE_TIMEOUT` are optional environment overrides. `all perf` runs the three perf cases; run a smaller selection when allocation time is limited.

## Run on an RTX 5090

Use a CUDA toolkit that supports `sm_120` (e.g. CUDA 13.3), CMake 3.18+ with CUDA architecture support for your toolchain, a C++17 compiler, OpenMP, and Python 3. NumPy is optional for smoke but recommended for large cases. Set the thread count to the CPU allocation, not the node total.

```bash
export OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores  # change 4 to your actual allocation
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
ctest --test-dir build --output-on-failure
python3 benchmark/run.py --exe ./build/ppfp --suite smoke --repeat 1 --warmup 0 --csv results/smoke.csv
python3 benchmark/run.py --exe ./build/ppfp --suite perf --repeat 5 --warmup 1 --csv results/perf.csv
```

Add `--case R14` to the perf command for a quick first measurement. The full perf preset runs R14 (256³) and A01/A05 (1024×1024×32 and 1024×32×1024), all 10 steps. `--cpu-planes N` sets the fixed split for the benchmark; otherwise it uses two CPU planes for smoke and roughly 1/8 of interior planes for perf. Keep that ratio fixed when comparing fixed and adaptive modes on held-out inputs. Run inside your GPU allocation; these commands do not submit any jobs.

On a CPU-only host:

```bash
cmake -S . -B build-cpu -DPPFP_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
python3 benchmark/run.py --exe ./build-cpu/ppfp --suite smoke --modes cpu --repeat 1 --warmup 0
```

## Design and timing

- Input and output are binary X-fast arrays: all U, then all V. Input and solver output are FP32; the independent reference outputs FP64. The benchmark verifies both fields, physical faces, and a bidirectional seam check. Inputs are deterministic; do not compare absolute times to upstream results unless the inputs, timing scope, and backend are matched.
- The CPU computes planes `[1,k+1)`. The GPU computes `[k+1,NZ-1)` from a packed slab with a one-plane halo at each end. Upload, CUDA kernel, and download use a nonblocking CUDA stream and pinned staging. The CPU starts after enqueue, reads the same old generation, and writes its disjoint part. The host waits for the stream and commits the GPU core before swapping. Hybrid needs at least two interior Z planes for nonzero steps.
- Adaptive keeps GPU and CPU both active. It estimates CPU math time versus GPU compute plus transfer time from the shape and split, and minimizes the slower side. First-step seed rates are priors. Later steps fit bandwidth and throughput from real steps and change the cut only when the model predicts at least a 2% gain. There are no extra calibration timesteps. The number of time steps determines how much opportunity there is to update the model, not the first cut. With T=1 the stationary per-step cost would scale equally with step count.
- `TIME_MS` is solver wall time. For Hybrid it includes staging pack, parallel CPU/GPU work, the wait, commit, and the selector. For resident GPU-only, one-time upload/download is outside the solve loop. All modes exclude file I/O and one-time allocations; the runner also records process wall time. CPU, kernel, H2D, D2H, wait, pack and commit metrics are component sums and must not be added to recover elapsed time. CUDA event totals need not equal CPU wall time.
- For a fair fixed/adaptive comparison both call the same CPU and GPU kernels. Resident GPU-only uses the matching one-step CUDA kernel with resident buffers. This resident baseline is **not** the upstream multi-step Trim/dispatcher. Report the upstream optimized resident baseline separately if comparing against it.
- The default CPU kernel is bundled and works without pulling teammate code. To benchmark with the existing optimized CPU API in both CPU and Hybrid modes, check out [the pinned CPU branch revision](https://github.com/yuhsuncheng5-tech/stencil3d/tree/3d9ff171b470b0e744957801ec2591e92e83543a) in a separate directory and add `-DPPFP_UPSTREAM_CPU=/absolute/path/to/stencil3d-cpu -DSTENCIL_ENABLE_CUDA=OFF` to this project's configure command while leaving `PPFP_CUDA=ON`. Record which CPU backend was used. Neither the teammate repository nor its measurement logs are bundled.
- Upstream numerical specification: [Stencil3D](https://github.com/yuhsuncheng5-tech/stencil3d/blob/7ab53f4d3a2091288dce31392558433c0be62e86/SPEC.md).

Direct CLI:
```text
ppfp cpu|gpu|gpu-ooc|hybrid-fixed|hybrid-adaptive|reference NX NY NZ STEPS input.bin output.bin
```

## Forced out-of-core GPU-only control (T=1)

```bash
CPUS=2 bash scripts/bench.sh ooc R14                         # smoke, then 5 paired trials
CPUS=2 PPFP_OOC_BYTES=33554432 bash scripts/bench.sh ooc R14 # optional 32 MiB cap
```

The existing Slurm wrapper builds, runs CTest, then compares `gpu` and `gpu-ooc`
on the same input. The smoke suite forces two core planes per slab, including
one- and two-step seam perturbations, zero steps, odd/even parity and short
last slabs. Perf uses `PPFP_OOC_BYTES` (default 67108864 = 64 MiB). Each
nonzero benchmark case must split: for R14 the default gives 62 core planes,
5 slabs per step (62+62+62+62+6), 50 launches over 10 steps. The general
`all` benchmark and existing hybrid modes are unchanged.

- The cap covers only the requested sizes of the two device slab allocations,
  not CUDA context, driver/allocator overhead, other processes, or host RAM.
  One local Z layer costs `16*NX*NY` bytes for two FP32 fields × two buffers.
  Core depth is `min(NZ, floor(cap/(16*NX*NY))) - 2`; fewer than three total
  layers is an error. The raw CLI also permits one slab. The solver checks
  current free GPU memory and does not silently fall back to a CPU solver.
- Two full generations live on the host. Each slab uploads old U,V plus one
  neighbor on each side, uses the resident CUDA kernel, then downloads only
  the core into the new host generation. Swap once after **all** slabs.
  CPU stencil work is zero. This is a serial, single-stream, pageable baseline,
  not a pinned/pipelined or best-possible out-of-core implementation.
- `smoke.csv` and `bench.csv` require FP64 validation and matching FP32 SHA-256
  across both modes and trials. The harness checks work counts, the device
  allocation, total slabs and transfer bytes. With S slabs per step, H2D and
  D2H respectively transfer `8*NX*NY*(NZ-2+2*S)` and `8*NX*NY*(NZ-2)` bytes
  per step. See `metrics_json` for the totals and transfer/kernel event times.
  `TIME_MS` includes **all** per-step streaming and waits, but not allocations,
  initial host buffer setup or file I/O. The resident baseline excludes its
  one-time transfers. Also compare `process_wall_ms` (includes startup, I/O
  and setup). Event intervals may include host staging or queue gaps;
  do not add them to wait or wall time.
- This experiment deliberately uses a grid that fits the GPU for the resident
  control. It does **not** establish performance on a real >32 GiB input.
  Before scaling up, budget host RAM and scratch independently: the solver
  needs 16 bytes per grid cell on the host, the FP64 reference about 40,
  and the benchmark files about 32 bytes per cell, plus headroom.

## Resident halo overlap experiment on GPU4

```bash
CPUS=2 bash scripts/bench.sh halo R14                 # same cut, sync vs overlap, resident GPU baseline
CPUS=2 bash scripts/bench.sh halo Z128 R14 Z512       # fixed 256×256 XY, 10 steps, only Z increases
```

Use the same CPU allocation throughout, preferably NumPy for validating the depth sweep.
If the three sizes cannot fit one allocation, run them separately under the same
configuration. By default the script uses approximately 1/8 of interior Z planes on
the CPU for each shape; override with `PPFP_CPU_PLANES=N` for a literal fixed cut.
For each case both halo modes use the same cut, kernels, messages and FP64 reference.
The old staged comparison is still available via `bash scripts/bench.sh all R14`.

- **halo-sync:** both sides retain their own slab. Complete the halo exchange,
  then launch GPU work and compute the CPU slab.
- **halo-overlap:** launch halo copies on a copy stream and the independent GPU
  interior on a compute stream. Compute the independent CPU interior before
  waiting for the incoming halo. Only the seam work waits for incoming data.
  Both versions launch the same interior and seam kernels and update the same cells.
- Expected traffic is exactly `16 * NX * NY` bytes per step (one plane per
  direction, two FP32 fields). R14, Z128 and Z512 all exchange 1 MiB per step.
  One-time device initialization and final gather are excluded from solver time,
  like the GPU-only resident mode; process wall time includes those operations.
- Start with median **solver TIME_MS** and sync/overlap speedup. Check
  `HALO_BYTES`, `HALO_COPY_MS`, host `HALO_WAIT_MS`, GPU
  `GPU_HALO_GAP_MS` (the observed gap between interior and seam, not a pure
  hardware wait counter), and interior times. The aggregate components overlap;
  do not sum them as wall time. Check the GPU-resident baseline separately:
  hiding communication does not by itself establish a faster solver.

## Single CPU point: longer paired test

```bash
CPUS=2 bash scripts/bench.sh point P512
CPUS=2 POINT_SECONDS=30 TRIALS=3 WALLTIME=00:10:00 bash scripts/bench.sh point P512
```

The CPU advances exactly the center lattice point (both U and V) each step; the
GPU skips it and advances everything else. The CUDA grid geometry does not
shrink. The CPU update can run during the GPU step; the next timestep must still
receive the new point plus its GPU-computed neighbors. Small independent GPU and
CPU updates use the same initial state and step contract as the original solver.

First runs smoke and an independent 10-step FP64 check on R14. For the long run,
a GPU calibration sets the *same* number of steps for both modes; the default
target is approximately 12 seconds of GPU time per trial. Run order alternates
within pairs. The log reports the median and range of paired speed ratios;
`point-long.csv` preserves individual timings. Long rows check output size and
work counts, but are labeled TIMED_ONLY, not FP64-verified. Increase walltime
if increasing the target or the number of pairs. Increasing steps improves
timing resolution but does not reduce the exchange frequency; compare R14 and
P512 at the same target to change work per timestep.

## Confirm the P512 timing result and scan small resident splits

```bash
CPUS=2 bash scripts/bench.sh point-controls P512
CPUS=2 bash scripts/bench.sh cuts R14
```

**Point controls** run a short FP64 check on **P512 itself**, then five paired
long runs per mode by default in the same allocation. The controls separate
kernel specialization from synchronization cadence:

| Mode | Kernel path | Per-step host synchronization | CPU handoff |
| --- | --- | --- | --- |
| `gpu` | Original resident kernel | No | No |
| `gpu-point-batched` | Same compiled skip-capable kernel as Hybrid, no cells skipped | No | No |
| `gpu-point-matched` | Same skip-capable kernel, no cells skipped | Yes | No |
| `hybrid-point` | Same skip-capable kernel, center cell skipped | Yes | Yes |

The matched control isolates sync cadence; it deliberately does not emulate the
gather and transfer traffic. Compare the paired ratios in `point-long.log`;
`point-long.csv` records timings and normalized FP32 difference versus a stock
GPU output for the same full step count. A disagreement stops the experiment
and is retained in the CSV. This long cross-check is **not** an independent FP64
reference. Set `POINT_SECONDS=6` if constrained to a five-minute allocation,
or increase `WALLTIME` for longer trials. NumPy is recommended for P512, with
approximately 4 GiB temporary storage needed for the short validation.

**Cuts** compares zero CPU planes (true GPU-resident) to **1, 2, and 4**
CPU planes with halo overlap on the same R14 input. Defaults: 100 timesteps,
one warmup and five rotated trials, all checked against the same FP64 result.
Outputs: `cuts.csv` and per-cut paired speedup ranges in `cuts.log`. Keep
`CPUS` fixed. Override with `CUTS="1 2 4"`, `CUT_STEPS`, or `TRIALS`.
To repeat using the teammate's optimized CPU backend rather than the bundled
one, set `PPFP_UPSTREAM_CPU` to the absolute CPU-branch checkout path before
submission. Run A01 and A05 as separate held-out cases after the R14 scan.

## Report matrix: ten fixed single-GPU cases

Run all ten on GPU4 with one command, or preview the launch order without
allocating GPUs, staging the team repositories, or writing data:

```bash
TEAM_MATRIX_PLAN=1 bash scripts/bench.sh team matrix all
CPUS=2 bash scripts/bench.sh team matrix all
```

| Case | NX × NY × NZ | Steps | FP32 state plus ping-pong |
| --- | --- | ---: | ---: |
| `S1` | 256 × 256 × 256 | 12 | 0.25 GiB |
| `S2` | 256 × 256 × 256 | 120 | 0.25 GiB |
| `M1` | 512 × 512 × 512 | 120 | 2 GiB |
| `F30A` | 1024 × 1024 × 1920 | 24 | 30 GiB |
| `F30B` | 1024 × 2048 × 960 | 24 | 30 GiB |
| `O34A` | 1024 × 1024 × 2176 | 12 | 34 GiB |
| `O34B` | 1024 × 2048 × 1088 | 12 | 34 GiB |
| `O48` | 1024 × 1024 × 3072 | 12 | 48 GiB |
| `O64A` | 1024 × 1024 × 4096 | 32 | 64 GiB |
| `O64B` | 1024 × 2048 × 2048 | 32 | 64 GiB |

Below the card limit, compare CPU-only and GPU-resident. For overflow,
compare streaming GPU-only (`tail`), resident-GPU plus CPU for the whole spill
(`hybrid`), fixed 33% of shareable spill tiles on CPU (`fixed33`), and
dynamic CPU/GPU tile claims (`dynamic`). Overflow modes use the same device
buffer cap, not necessarily the same observed allocated bytes. A 30 GiB
resident launch that does not fit on the assigned card is marked unavailable.
Data is generated in RAM, without writing a full-grid input, output, or FP64
reference to disk. At up to 20 steps the independent FP64 check covers selected
sites, including seams and fixed faces, not every cell. Longer cases use fixed
face and finite-value checks plus cross-mode common-site comparisons.

Each case/policy/repetition gets a separate rotated Slurm allocation with
one GPU, two CPUs, `TEAM_MEM` (default `96G`), and five minutes by default.
`O64A` and `O64B` run three allocations per policy by default; the other cases
run once. To screen every case just once, use `TEAM_MATRIX_CONFIRM=1`.
To rerun only the two 64 GiB shapes, or only one case:

```bash
CPUS=2 bash scripts/bench.sh team matrix confirm
CPUS=2 bash scripts/bench.sh team matrix O34B
CPUS=2 bash scripts/bench.sh team matrix followup # outstanding confirmations and controls only
```

If the cluster permits longer jobs, set `TEAM_MATRIX_WALLTIME=00:10:00`
(the worker keeps a 15-second margin before the Slurm deadline). Keep the
wall limit unchanged across matched runs. Expected timeout/unavailable rows
remain in the comparison; unexpected errors preserve each job's logs,
continue the matrix, and produce a nonzero launcher exit status.

Use `matrix.csv` and `matrix.json` in the printed campaign directory, with
`plan.tsv`, `jobs.tsv`, and per-allocation `result.json` and logs for evidence.
Read both `READY_MS` and the solve-loop `TIME_MS`; a loop-only gain may be
absorbed by setup and gather. Neither timing includes generated-input fill.

## A05: early GPU launch and direct halo DMA

```bash
CPUS=2 bash scripts/bench.sh halo-opt A05
```

Defaults: same GPU allocation, 100 steps, two CPU planes, one warmup and five
rotated trials. All runs are checked against FP64 and the exact halo byte count;
smoke also requires bit-identical results across halo variants.

| Mode | GPU interior launch | Host halo |
| --- | --- | --- |
| `gpu` | Whole grid on GPU | None |
| `halo-overlap` | After host packing and copy submission | Original pinned staging buffers |
| `halo-early` | Before host packing and copy submission | Same staging buffers |
| `halo-direct` | Before halo copy submission | DMA directly from/to the CPU vector seam planes |

In `halo-direct`, only the two ping-pong seam ranges are pinned, after the
one-time upload and before the solve loop. They are unpinned before final
whole-slab gather. CUDA bulk copies cannot span mixed pinned/pageable ranges.
Registration and unregistration are included in process wall time, not solver time.
This path must report zero timed host pack/commit cost, not zero transfers.
The GPU interior never reads the incoming GPU halo plane; the GPU seam still
waits on the copy event. The CPU likewise waits for the GPU halo before its
seam update. No grid math, cut, transfer payload, or kernel launch geometry
changes among the three halo variants. This uses CUDA host page registration,
described in the [CUDA runtime memory reference](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html).
If registration is unavailable on the node, rerun with `HALO_DIRECT=0` to
test the early launch alone; no silent fallback is used.

Read `halo-opt.csv` and `halo-opt.log`. Compare `halo-overlap/halo-early`
first, then `halo-early/halo-direct`, and finally compare each case with GPU-only.
A faster Hybrid variant is not necessarily faster than the GPU-only baseline.
The optional `PPFP_UPSTREAM_CPU` backend is not needed for this comparison.
