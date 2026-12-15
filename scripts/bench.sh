#!/usr/bin/env bash
# GPU4 entry point. Run from a checkout with bash scripts/bench.sh all smoke.
set -euo pipefail

script=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/bench.sh
root=$(cd -- "$(dirname -- "$script")/.." && pwd -P)
cd -- "$root"

usage() {
  echo "Usage: bash scripts/bench.sh [all|cpu|gpu|hybrid-fixed|hybrid-adaptive|halo|halo-sync|halo-overlap|point] [smoke|R14|A01|A05|Z128|Z512|P512|perf]..." >&2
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
  all) modes=cpu,gpu,hybrid-fixed,hybrid-adaptive ;;
  halo) modes=gpu,halo-sync,halo-overlap ;;
  point) modes=gpu,hybrid-point ;;
  cpu|gpu|hybrid-fixed|hybrid-adaptive|halo-sync|halo-overlap) modes=$mode ;;
  *) usage ;;
esac
if (( ! $# )); then
  if [[ $mode == point ]]; then set -- P512; else set -- R14; fi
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
  # Same partition, task count, GRES and 5-minute default as PP-HW4.
  if srun -p "${PARTITION:-nvidia}" -N1 -n1 -c "$cpus" --gres=gpu:nvidia:1 \
       -t "${WALLTIME:-00:05:00}" bash -l "$script" --inside "$out" "$mode" "$@" \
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
{
  cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DPPFP_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-120}"
  cmake --build "$build" -j "$OMP_NUM_THREADS"
  ctest --test-dir "$build" --output-on-failure
} 2>&1 | tee "$out/build.log"

# Always verify a small case set before burning GPU time on the perf cases.
python3 benchmark/run.py --exe "$build/ppfp" --suite smoke --modes "$modes" \
  --repeat 1 --warmup 0 --timeout "${CASE_TIMEOUT:-90}" --csv "$out/smoke.csv" \
  2>&1 | tee "$out/smoke.log"
if [[ $suite == perf && $mode == point ]]; then
  # A separately validated short run avoids trying to compute a 100-second GPU run in FP64 on CPU.
  python3 benchmark/run.py --exe "$build/ppfp" --case R14 --modes "$modes" --repeat 1 --warmup 0 \
    --timeout "${CASE_TIMEOUT:-90}" --csv "$out/point-check.csv" 2>&1 | tee "$out/point-check.log"
  python3 benchmark/point_long.py --exe "$build/ppfp" "${cases[@]}" \
    --target-seconds "${POINT_SECONDS:-12}" --pairs "${TRIALS:-3}" --timeout "${POINT_TIMEOUT:-180}" \
    --csv "$out/point-long.csv" 2>&1 | tee "$out/point-long.log"
elif [[ $suite == perf ]]; then
  python3 benchmark/run.py --exe "$build/ppfp" --suite perf "${cases[@]}" --modes "$modes" \
    --repeat "${TRIALS:-5}" --warmup "${WARMUP:-1}" --timeout "${CASE_TIMEOUT:-90}" \
    --csv "$out/bench.csv" 2>&1 | tee "$out/bench.log"
fi
