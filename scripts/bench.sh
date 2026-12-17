#!/usr/bin/env bash
# GPU4 entry point. Run from a checkout with bash scripts/bench.sh all smoke.
set -euo pipefail

script=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/bench.sh
root=$(cd -- "$(dirname -- "$script")/.." && pwd -P)
cd -- "$root"

usage() {
  echo "Usage: bash scripts/bench.sh [team [smoke|quick|large|physical|ten|report|big|dynamic|matrix]|all|cpu|gpu|ooc|hybrid-fixed|hybrid-adaptive|halo|halo-sync|halo-overlap|halo-opt|point|point-controls|cuts] [smoke|R14|A01|A05|Z128|Z512|P512|perf]..." >&2
  exit 2
}

inside=0
out=
if [[ ${1:-} == --inside ]]; then
  inside=1
  out=${2:?missing output directory}
  shift 2
fi
mode=${1:-all}
(( $# == 0 )) || shift
case "$mode" in
  team) exec bash "$root/scripts/team.sh" "$@" ;;
  all) modes=cpu,gpu,hybrid-fixed,hybrid-adaptive ;;
  ooc) modes=gpu,gpu-ooc; unset PPFP_CPU_PLANES ;;
  halo) modes=gpu,halo-sync,halo-overlap ;;
  halo-opt)
    modes=gpu,halo-overlap,halo-early
    if [[ ${HALO_DIRECT:-1} != 0 ]]; then modes+=,halo-direct; fi
    ;;
  point) modes=gpu,hybrid-point ;;
  point-controls) modes=gpu,gpu-point-batched,gpu-point-matched,hybrid-point ;;
  cuts) modes=gpu,halo-overlap ;;
  cpu|gpu|hybrid-fixed|hybrid-adaptive|halo-sync|halo-overlap) modes=$mode ;;
  *) usage ;;
esac
if (( ! $# )); then
  if [[ $mode == point || $mode == point-controls ]]; then
    set -- P512
  elif [[ $mode == halo-opt ]]; then
    set -- A05
  else
    set -- R14
  fi
fi
suite=perf
cases=()
if [[ $1 == smoke || $1 == perf ]]; then
  (( $# == 1 )) || usage
  suite=$1
else
  for entry in "$@"; do
    case "$entry" in R14|A01|A05|Z128|Z512|P512) cases+=(--case "$entry");; *) usage;; esac
  done
fi

if (( ! inside )); then
  cpus=${CPUS:-4}
  [[ $cpus =~ ^[1-9][0-9]*$ ]] || { echo 'CPUS must be a positive integer' >&2; exit 2; }
  mkdir -p results
  out=$(mktemp -d "$root/results/$(date +%Y%m%d_%H%M%S)_${mode}_XXXXXX")
  printf 'Logs: %s\n' "$out"
  wall_default=00:05:00
  if [[ $mode == point-controls ]]; then wall_default=00:10:00; fi
  # Same partition, task count and GRES as PP-HW4.
  if srun -p "${PARTITION:-nvidia}" -N1 -n1 -c "$cpus" --gres=gpu:nvidia:1 \
       -t "${WALLTIME:-$wall_default}" bash -l "$script" --inside "$out" "$mode" "$@" \
       2>&1 | tee "$out/srun.log"; then
    rc=0
  else
    rc=$?
  fi
  printf '%s\n' "$rc" > "$out/run.exit"
  printf 'Results: %s (exit %d)\n' "$out" "$rc"
  exit "$rc"
fi

# Executed on the assigned GPU node, not on the login host.
: "${SLURM_JOB_ID:?This phase must run inside a Slurm allocation}"
find_module() {
  type module >/dev/null 2>&1 && return
  local init
  for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do
    if [[ -r $init ]]; then
      # Some site-supplied init scripts refer to unset environment variables.
      set +u
      source "$init"
      set -u
      if type module >/dev/null 2>&1; then return; fi
    fi
  done
  echo 'Cannot find the environment modules command on the assigned node' >&2
  return 1
}
find_module
set +u
module load "${CUDA_MODULE:-cuda/13.3}"
set -u

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-${CPUS:-4}}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
{
  date -Is
  hostname
  git rev-parse HEAD
  printf 'slurm_job=%s omp_threads=%s modes=%s suite=%s\n' \
    "$SLURM_JOB_ID" "$OMP_NUM_THREADS" "$modes" "$suite"
  nvcc --version
  nvidia-smi
} | tee "$out/environment.log"

# Isolate build files per job to avoid races. Keep them out of the result folder.
build="$root/build-gpu4/$SLURM_JOB_ID"
scratch_args=()
if [[ -n ${SLURM_TMPDIR:-} ]]; then scratch_args=(--scratch "$SLURM_TMPDIR"); fi
cpu_backend_args=()
if [[ -n ${PPFP_UPSTREAM_CPU:-} ]]; then
  cpu_backend_args=("-DPPFP_UPSTREAM_CPU=$PPFP_UPSTREAM_CPU" -DSTENCIL_ENABLE_CUDA=OFF)
fi
{
  cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DPPFP_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-120}" "${cpu_backend_args[@]}"
  cmake --build "$build" -j "$OMP_NUM_THREADS"
  ctest --test-dir "$build" --output-on-failure
} 2>&1 | tee "$out/build.log"

# Always verify a small case set before burning GPU time on the perf cases.
python3 benchmark/run.py --exe "$build/ppfp" "${scratch_args[@]}" --suite smoke --modes "$modes" \
  --repeat 1 --warmup 0 --timeout "${CASE_TIMEOUT:-90}" --csv "$out/smoke.csv" \
  2>&1 | tee "$out/smoke.log"
if [[ $suite == perf && ( $mode == point || $mode == point-controls ) ]]; then
  # FP64 validates the actual long-run geometry; the much longer run uses a GPU FP32 anchor.
  if (( ! ${#cases[@]} )); then cases=(--case P512); fi
  controls=()
  pairs=3
  if [[ $mode == point-controls ]]; then controls=(--controls); pairs=5; fi
  python3 benchmark/run.py --exe "$build/ppfp" "${scratch_args[@]}" "${cases[@]}" --steps 10 \
    --modes "$modes" --repeat 1 --warmup 0 --timeout "${CASE_TIMEOUT:-90}" \
    --csv "$out/point-check.csv" 2>&1 | tee "$out/point-check.log"
  python3 benchmark/point_long.py --exe "$build/ppfp" "${scratch_args[@]}" "${cases[@]}" "${controls[@]}" \
    --target-seconds "${POINT_SECONDS:-12}" --pairs "${TRIALS:-$pairs}" --timeout "${POINT_TIMEOUT:-180}" \
    --csv "$out/point-long.csv" 2>&1 | tee "$out/point-long.log"
elif [[ $suite == perf && $mode == halo-opt ]]; then
  if (( ! ${#cases[@]} )); then cases=(--case A05); fi
  python3 benchmark/run.py --exe "$build/ppfp" "${scratch_args[@]}" "${cases[@]}" --modes "$modes" \
    --steps "${HALO_STEPS:-100}" --cpu-planes "${PPFP_CPU_PLANES:-2}" --repeat "${TRIALS:-5}" \
    --warmup "${WARMUP:-1}" --timeout "${CASE_TIMEOUT:-90}" \
    --csv "$out/halo-opt.csv" 2>&1 | tee "$out/halo-opt.log"
elif [[ $suite == perf && $mode == cuts ]]; then
  if (( ! ${#cases[@]} )); then cases=(--case R14); fi
  read -r -a cuts <<< "${CUTS:-1 2 4}"
  env -u PPFP_CPU_PLANES python3 benchmark/run.py --exe "$build/ppfp" "${scratch_args[@]}" "${cases[@]}" \
    --steps "${CUT_STEPS:-100}" --sweep-cuts "${cuts[@]}" --repeat "${TRIALS:-5}" \
    --warmup "${WARMUP:-1}" --timeout "${CASE_TIMEOUT:-90}" \
    --csv "$out/cuts.csv" 2>&1 | tee "$out/cuts.log"
elif [[ $suite == perf ]]; then
  python3 benchmark/run.py --exe "$build/ppfp" "${scratch_args[@]}" --suite perf "${cases[@]}" --modes "$modes" \
    --repeat "${TRIALS:-5}" --warmup "${WARMUP:-1}" --timeout "${CASE_TIMEOUT:-90}" \
    --csv "$out/bench.csv" 2>&1 | tee "$out/bench.log"
fi
