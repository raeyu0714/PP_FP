#!/usr/bin/env bash
# Use bash scripts/bench.sh team [smoke|quick|large|physical|ten|report|big|dynamic].
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"
cpu=3d9ff171b470b0e744957801ec2591e92e83543a
gpu=7ab53f4d3a2091288dce31392558433c0be62e86
# Fetch on the submission host, not the worker. Never modify a user checkout.
stage() {
  local pin=$1 src=$2 target=$3
  if [[ -z $src ]]; then
    src="$root/build-gpu4/pins/$pin"
    if [[ ! -d $src ]]; then
      mkdir -p "$root/build-gpu4/pins"
      local tmp
      tmp=$(mktemp -d "$root/build-gpu4/pins/partial.XXXXXX")
      git -C "$tmp" init -q
      GIT_TERMINAL_PROMPT=0 git -C "$tmp" fetch -q --no-tags --depth=1 https://github.com/yuhsuncheng5-tech/stencil3d.git "$pin"
      git -C "$tmp" checkout -q --detach "$pin"
      mv -Tn "$tmp" "$src"
    fi
  fi
  src=$(cd "$src" && pwd -P)
  [[ $(git -C "$src" rev-parse HEAD) == "$pin" && -z $(git -C "$src" status --porcelain) ]] ||
    { echo "Expected clean $target checkout at $pin: $src" >&2; exit 2; }
  export "$target=$src"
}
if [[ ${1:-} != --inside ]]; then
  suite=${1:-quick}
  if [[ $suite == dynamic && $# == 1 ]]; then set -- big dynamic; suite=big; fi
  usage() {
    echo 'Usage: bash scripts/bench.sh team [smoke|quick|large|physical|ten|report [cal|fit|edge|edge-confirm|edge73|over|all]|big [all|over|36|48|long48]|dynamic]' >&2
    exit 2
  }
  [[ $# -le 2 && $suite =~ ^(smoke|quick|large|physical|ten|report|big)$ ]] || usage
  [[ $# -le 1 || $suite == report || $suite == big ]] || usage
  cpus=${CPUS:-2}
  [[ $cpus =~ ^[1-9][0-9]*$ ]] || exit 2
  mkdir -p results
  if [[ $suite == big ]]; then
    target=${2:-all}
    [[ $target =~ ^(all|over|36|48|long48|dynamic)$ ]] || usage
    [[ $cpus == 2 ]] || { echo 'team big requires CPUS=2' >&2; exit 2; }
    export TEAM_ALLOCATIONS=${TEAM_ALLOCATIONS:-1}
    [[ $TEAM_ALLOCATIONS =~ ^[1-5]$ ]] || { echo 'TEAM_ALLOCATIONS must be 1..5' >&2; exit 2; }
    [[ ${TEAM_PLAN_ONLY:-0} != 1 ]] || TEAM_ALLOCATIONS=1
    campaign=$(mktemp -d "$root/results/$(date +%Y%m%d_%H%M%S)_team_big_${target}_XXXXXX")
    echo "Campaign: $campaign"
    stage "$cpu" "${PPFP_UPSTREAM_CPU:-}" PPFP_UPSTREAM_CPU
    stage "$gpu" "${PPFP_UPSTREAM_GPU:-}" PPFP_UPSTREAM_GPU
    if [[ -d $HOME/pp-fp-runs/numpy-site ]]; then export PYTHONPATH="$HOME/pp-fp-runs/numpy-site${PYTHONPATH:+:$PYTHONPATH}"; fi
    revision=$(git rev-parse HEAD)
    big_job() {
      local dest=$1 phase=$2 pair=$3 mode=${4:-} plan=${5:-} fixed=${6:-} rc=0
      mkdir -p "$dest"
      echo "Logs ($phase ${mode:-pair} $((pair+1))): $dest"
      srun -p "${PARTITION:-nvidia}" -N1 -n1 -c 2 --gres=gpu:nvidia:1 --mem="${TEAM_MEM:-96G}" \
        -t 00:05:00 bash -l "$root/scripts/team.sh" --inside big "$dest" "$phase" "$pair" "$mode" "$plan" "$fixed" \
        2>&1 | tee "$dest/srun.log" || rc=$?
      printf '%s\n' "$rc" > "$dest/run.exit"
      return "$rc"
    }
    if [[ $target == dynamic ]]; then
      export TEAM_STEPS=${TEAM_STEPS:-12}
      [[ $TEAM_STEPS =~ ^(4|6|8|10|12|14|16|18|20)$ ]] ||
        { echo 'TEAM_STEPS must be even, 4..20, for dynamic' >&2; exit 2; }
      [[ ${TEAM_DYNAMIC_FIXED:-0} =~ ^[01]$ ]] ||
        { echo 'TEAM_DYNAMIC_FIXED must be 0 or 1' >&2; exit 2; }
      for (( i=0; i<TEAM_ALLOCATIONS; ++i )); do
        modes=(gpu-team-tail hybrid-team hybrid-team-dynamic)
        if (( i % 3 == 1 )); then modes=(hybrid-team hybrid-team-dynamic gpu-team-tail); fi
        if (( i % 3 == 2 )); then modes=(hybrid-team-dynamic gpu-team-tail hybrid-team); fi
        comparison=()
        for mode in "${modes[@]}"; do
          dest="$campaign/p$((i+1))_$mode"
          big_job "$dest" dynamic "$i" "$mode"
          comparison+=("$dest/result.json")
        done
        if [[ ${TEAM_DYNAMIC_FIXED:-0} == 1 ]]; then
          dest="$campaign/p$((i+1))_fixed33"
          big_job "$dest" dynamic "$i" hybrid-team-dynamic "" 33
          comparison+=("$dest/result.json")
        fi
        if [[ ${TEAM_PLAN_ONLY:-0} != 1 ]]; then
          python3 benchmark/team_big.py compare-dynamic --out "$campaign/p$((i+1))_comparison.json" \
            "${comparison[@]}" > "$campaign/p$((i+1))_comparison.log"
          head -n4 "$campaign/p$((i+1))_comparison.log"
        fi
      done
      exit 0
    fi
    if [[ $target == all || $target == over ]]; then
      # Reuse the frozen 34 GiB holdout without changing its input or checker.
      bash "$root/scripts/team.sh" report over 2>&1 | tee "$campaign/over34-launch.log"
    fi
    calibrations=()
    for phase in 36 48; do
      if [[ $target == all || $target == "$phase" ]]; then
        for (( i=0; i<TEAM_ALLOCATIONS; ++i )); do
          dest="$campaign/${phase}_p$((i+1))"
          big_job "$dest" "$phase" "$i"
          if [[ $phase == 48 ]]; then calibrations+=("$dest/result.json"); fi
        done
      fi
    done
    if [[ $target == long48 ]]; then
      calibrations=("$(realpath "${TEAM_BIG_CALIBRATION:?Set TEAM_BIG_CALIBRATION to the generated short-48 result.json}")")
    fi
    if [[ $target == long48 || ( $target == all && ${TEAM_PLAN_ONLY:-0} != 1 ) ]]; then
      plan="$campaign/long48-plan.json"
      python3 benchmark/team_big.py plan --revision "$revision" --out "$plan" "${calibrations[@]}" | tee "$campaign/long48-plan.log"
      for (( i=0; i<TEAM_ALLOCATIONS; ++i )); do
        gpu_out="$campaign/long48_p$((i+1))_gpu"; hybrid_out="$campaign/long48_p$((i+1))_hybrid"
        if (( i % 2 == 0 )); then
          big_job "$gpu_out" long48 "$i" gpu-team-tail "$plan"
          big_job "$hybrid_out" long48 "$i" hybrid-team "$plan"
        else
          big_job "$hybrid_out" long48 "$i" hybrid-team "$plan"
          big_job "$gpu_out" long48 "$i" gpu-team-tail "$plan"
        fi
        if [[ ${TEAM_PLAN_ONLY:-0} != 1 ]]; then
          python3 benchmark/team_big.py compare --out "$campaign/long48_p$((i+1))_comparison.json" \
            "$gpu_out/result.json" "$hybrid_out/result.json" | tee "$campaign/long48_p$((i+1))_comparison.log"
        fi
      done
    fi
    exit 0
  fi
  if [[ $suite == ten || $suite == report ]]; then
    pair_offset=0
    run_suffix=
    if [[ $suite == report ]]; then
      allocations=${TEAM_ALLOCATIONS:-1}
      case ${2:-cal} in
        cal) cases=(fit edge) ;;
        all) cases=(fit edge over) ;;
        fit|edge|edge73|over) cases=("$2") ;;
        edge-confirm)
          cases=(edge)
          allocations=2
          pair_offset=3
          run_suffix=_confirm
          ;;
        *) usage ;;
      esac
    else
      allocations=${TEAM_ALLOCATIONS:-2}
      cases=("")
    fi
    [[ $allocations =~ ^[1-5]$ ]] || { echo 'TEAM_ALLOCATIONS must be 1..5' >&2; exit 2; }
    [[ ${TEAM_PLAN_ONLY:-0} != 1 ]] || allocations=1
    [[ $cpus == 2 ]] || { echo "team $suite requires exactly CPUS=2 to match the controls" >&2; exit 2; }
    stage "$cpu" "${PPFP_UPSTREAM_CPU:-}" PPFP_UPSTREAM_CPU
    stage "$gpu" "${PPFP_UPSTREAM_GPU:-}" PPFP_UPSTREAM_GPU
    for dataset in "${cases[@]}"; do
      for (( i=0; i<allocations; ++i )); do
        pair=$((pair_offset+i))
        tag=$suite${dataset:+_$dataset}$run_suffix
        out=$(mktemp -d "$root/results/$(date +%Y%m%d_%H%M%S)_team_${tag}_p$((pair+1))_XXXXXX")
        echo "Logs ($tag $((i+1))/$allocations): $out"
        rc=0
        srun -p "${PARTITION:-nvidia}" -N1 -n1 -c 2 --gres=gpu:nvidia:1 --mem="${TEAM_MEM:-96G}" \
          -t 00:05:00 bash -l "$root/scripts/team.sh" --inside "$suite" "$out" "$pair" "$dataset" \
          2>&1 | tee "$out/srun.log" || rc=$?
        printf '%s\n' "$rc" > "$out/run.exit"
        (( rc == 0 )) || exit "$rc"
      done
    done
    exit 0
  fi
  out=$(mktemp -d "$root/results/$(date +%Y%m%d_%H%M%S)_team_${suite}_XXXXXX")
  echo "Logs: $out"
  stage "$cpu" "${PPFP_UPSTREAM_CPU:-}" PPFP_UPSTREAM_CPU
  stage "$gpu" "${PPFP_UPSTREAM_GPU:-}" PPFP_UPSTREAM_GPU
  mem=()
  wall=00:12:00
  if [[ $suite == large || ( $suite == physical && ${TEAM_PLAN_ONLY:-0} != 1 ) ]]; then wall=01:30:00; mem=(--mem="${TEAM_MEM:-64G}"); fi
  rc=0
  srun -p "${PARTITION:-nvidia}" -N1 -n1 -c "$cpus" --gres=gpu:nvidia:1 "${mem[@]}" \
    -t "${WALLTIME:-$wall}" bash -l "$root/scripts/team.sh" --inside "$suite" "$out" \
    2>&1 | tee "$out/srun.log" || rc=$?
  printf '%s\n' "$rc" > "$out/run.exit"
  exit "$rc"
fi
suite=$2
out=$3
# Native job clock includes build, smoke, generation and validation.
if [[ $suite == big ]]; then
  deadline=$(($(date +%s)+285))
  if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]] && (( SLURM_JOB_END_TIME > 15 && SLURM_JOB_END_TIME-15 < deadline )); then
    deadline=$((SLURM_JOB_END_TIME-15))
  fi
fi
: "${SLURM_JOB_ID:?Run through bench.sh team inside a Slurm cluster}"
if ! type module >/dev/null 2>&1; then
  for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do
    if [[ -r $init ]]; then set +u; source "$init"; set -u; break; fi
  done
fi
set +u
module load "${CUDA_MODULE:-cuda/13.3}"
set -u
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1
if [[ -d $HOME/pp-fp-runs/numpy-site ]]; then export PYTHONPATH="$HOME/pp-fp-runs/numpy-site${PYTHONPATH:+:$PYTHONPATH}"; fi
unset ST_KERNEL PPFP_CPU_PLANES PPFP_TEAM_T PPFP_OOC_BYTES
python3 -c 'import numpy; print("NumPy", numpy.__version__)'
{
  date -Is; hostname; git rev-parse HEAD
  echo "job=$SLURM_JOB_ID cpus=$OMP_NUM_THREADS suite=$suite"
  echo "cpu=$(git -C "$PPFP_UPSTREAM_CPU" rev-parse HEAD) gpu=$(git -C "$PPFP_UPSTREAM_GPU" rev-parse HEAD)"
  nvcc --version; nvidia-smi
} | tee "$out/environment.log"
build="$root/build-gpu4/team-$SLURM_JOB_ID"
{
  cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DPPFP_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-120}" \
    "-DPPFP_UPSTREAM_CPU=$PPFP_UPSTREAM_CPU" "-DPPFP_UPSTREAM_GPU=$PPFP_UPSTREAM_GPU" -DSTENCIL_ENABLE_CUDA=OFF
  cmake --build "$build" -j "$OMP_NUM_THREADS"
  ctest --test-dir "$build" --output-on-failure
} 2>&1 | tee "$out/build.log"
if [[ $suite == big ]]; then
  phase=${4:?missing phase}
  phase_args=()
  if [[ $phase == long48 ]]; then phase_args=(--mode "${6:?missing long mode}" --plan "${7:?missing long plan}"); fi
  if [[ $phase == dynamic ]]; then
    phase_args=(--mode "${6:?missing dynamic comparison mode}" --steps "${TEAM_STEPS:-12}")
    if [[ -n ${8:-} ]]; then phase_args+=(--fixed-percent "$8"); fi
  fi
  python3 -u benchmark/team_big.py run --stage "$phase" --out "$out" --exe "$build/ppfp" \
    --revision "$(git rev-parse HEAD)" --index "${5:-0}" --timeout "${CASE_TIMEOUT:-260}" \
    --deadline "$deadline" "${phase_args[@]}" 2>&1 | tee "$out/team.log"
  exit 0
fi
if [[ $suite == ten || $suite == report ]]; then
  dataset_args=()
  if [[ $suite == report ]]; then dataset_args=(--report-case "${5:?missing report dataset}"); fi
  python3 -u benchmark/team_sweep.py --exe "$build/ppfp" --out "$out" --suite "$suite" \
    --scratch "${TEAM_SCRATCH:-/tmp}" --repeat 1 --timeout "${CASE_TIMEOUT:-200}" \
    --pair-index "${4:-0}" "${dataset_args[@]}" 2>&1 | tee "$out/team.log"
  exit 0
fi
python3 -u benchmark/team_sweep.py --exe "$build/ppfp" --out "$out" --suite "$suite" \
  --scratch "${TEAM_SCRATCH:-${SLURM_TMPDIR:-${TMPDIR:-/tmp}}}" --repeat "${TRIALS:-5}" \
  --timeout "${CASE_TIMEOUT:-600}" 2>&1 | tee "$out/team.log"
