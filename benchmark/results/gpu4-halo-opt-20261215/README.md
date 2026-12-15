# GPU4 A05 halo optimization experiment — 2026-12-15

Source commit: `1c6a976406aaaa526292ef985415c1fda3cdbe3f`. This results commit only adds benchmark artifacts.

GPU4, NVIDIA GeForce RTX 5090, CUDA toolkit 13.3, two OpenMP CPU threads, bundled CPU backend. NumPy 2.5.5 was supplied via `PYTHONPATH`. No course judge was submitted.

## Completed early-launch run

The default four-mode run failed in direct-mode smoke, so the documented fallback was run separately with direct disabled:

```bash
CPUS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/pp-fp-runs/numpy-site" \
  HALO_DIRECT=0 WALLTIME=00:05:00 bash scripts/bench.sh halo-opt A05
```

The allocation built successfully, passed the scheduler and all 15 three-mode smoke case/mode combinations, and exited 0. A05 used 100 steps, two CPU planes, one warmup, and five rotated measured trials per mode. All 15 measured trials passed the FP64 reference and work-coverage checks.

| Mode | Median solver TIME_MS |
| --- | ---: |
| GPU resident | 35.344304 ms |
| halo-overlap | 38.743187 ms |
| halo-early | 36.227549 ms |

The median of paired halo-overlap/halo-early ratios was 1.0571× (range 1.0554–1.0694×). Early was faster than the existing overlap implementation in this run but slower than the GPU-only baseline (paired GPU/early median 0.9662×). Solver times exclude one-time initialization and final gather; process times and overlapping component metrics are in the CSV. Do not sum component metrics as wall time. GPU-only is this repository's resident kernel, not the upstream optimized multi-step dispatcher.

## Direct DMA failures

The default four-mode run exited 1 during `odd/halo-direct` smoke with:

```text
cudaMemcpy(in,state.data()+p*k,m*sizeof(float),cudaMemcpyHostToDevice): invalid argument
```

A separate A05-only run, using the compiled source and all four modes, also exited 1 on `halo-direct` warmup at the same initial copy. This isolated diagnostic bypassed the default smoke gate; it is **not** a passed benchmark and provides no direct-mode performance result. Root cause remains unconfirmed. Both failure logs and partial CSVs are retained below.

- Default run, smoke failure: `20261215_180110_halo-opt_oVfAyH/`
- Completed early-launch fallback: `20261215_180128_halo-opt_sUYCuK/`
- Isolated A05 direct failure: `20261215_180138_direct-isolated_ah0J4w/`
