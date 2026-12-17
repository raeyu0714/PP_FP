#!/usr/bin/env bash
# Use bash scripts/bench.sh team [smoke|quick|large|physical|ten|report|big|dynamic|matrix].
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
    echo 'Usage: bash scripts/bench.sh team [smoke|quick|large|physical|ten|report [cal|fit|edge|edge-confirm|edge73|over|all]|big [all|over|36|48|long48]|dynamic|matrix [all|confirm|followup|S1|S2|M1|F30A|F30B|O34A|O34B|O48|O64A|O64B|F30AH|F30BH|O64AS|O64BS]]' >&2
    exit 2
  }
  [[ $# -le 2 && $suite =~ ^(smoke|quick|large|physical|ten|report|big|matrix)$ ]] || usage
  [[ $# -le 1 || $suite == report || $suite == big || $suite == matrix ]] || usage
  cpus=${CPUS:-2}
  [[ $cpus =~ ^[1-9][0-9]*$ ]] || exit 2
  if [[ $suite == matrix ]]; then
    target=${2:-all}
    [[ $cpus == 2 ]] || { echo 'team matrix requires CPUS=2 for matched comparisons' >&2; exit 2; }
    case_args=(--case "$target")
    case "$target" in
      confirm) case_args=(--case O64A --case O64B) ;;
      followup) case_args=(--case F30AH --case F30BH --case O64AS --case O64BS --case O64A --case O64B) ;;
    esac
    confirm=${TEAM_MATRIX_CONFIRM:-3}
    [[ $confirm =~ ^[1-5]$ ]] || { echo 'TEAM_MATRIX_CONFIRM must be 1..5' >&2; exit 2; }
    plan_only=${TEAM_MATRIX_PLAN:-${TEAM_PLAN_ONLY:-0}}
    [[ $plan_only =~ ^[01]$ ]] || { echo 'TEAM_MATRIX_PLAN must be 0 or 1' >&2; exit 2; }
    wall=${TEAM_MATRIX_WALLTIME:-${WALLTIME:-00:05:00}}
    if [[ ! $wall =~ ^([0-9]{2}):([0-5][0-9]):([0-5][0-9])$ ]]; then
      echo 'TEAM_MATRIX_WALLTIME must be HH:MM:SS' >&2
      exit 2
    fi
    wall_seconds=$((10#${BASH_REMATCH[1]}*3600 + 10#${BASH_REMATCH[2]}*60 + 10#${BASH_REMATCH[3]}))
    (( wall_seconds >= 45 )) || { echo 'team matrix needs at least 45 seconds per allocation' >&2; exit 2; }
    # Capture plan output so a failed Python plan cannot look like an empty campaign.
    plan=$(
      for (( i=0; i<confirm; ++i )); do
        batch=$(python3 benchmark/team_report_matrix.py plan "${case_args[@]}" --index "$i") || exit $?
        [[ -n $batch ]] || exit 2
        while IFS=$'\t' read -r case_id variant extra; do
          [[ $case_id =~ ^[A-Z0-9]+$ && $variant =~ ^[a-z0-9]+$ && -z $extra ]] || {
            echo "Invalid matrix plan row: $case_id / $variant / $extra" >&2; exit 2;
          }
          if (( i == 0 )) || [[ $case_id == O64A || $case_id == O64B ]]; then
            printf '%s\t%s\t%s\n' "$i" "$case_id" "$variant"
          fi
        done <<< "$batch"
      done
    )
    if [[ $plan_only == 1 ]]; then
      printf 'index\tcase\tvariant\n%s\n' "$plan"
      exit 0
    fi

    mkdir -p results
    campaign=$(mktemp -d "$root/results/$(date +%Y%m%d_%H%M%S)_team_matrix_${target}_XXXXXX")
    echo "Campaign: $campaign"
    printf 'index\tcase\tvariant\n%s\n' "$plan" > "$campaign/plan.tsv"
    # Do not expose a plan input stream to Slurm. Its default input forwarding
    # can consume pending rows and make a partial campaign look complete.
    mapfile -t jobs <<< "$plan"
    {
      printf 'index\tcase\tvariant\texit_code\n'
      for row in "${jobs[@]}"; do printf '%s\tPENDING\n' "$row"; done
    } > "$campaign/jobs.tsv"
    stage "$cpu" "${PPFP_UPSTREAM_CPU:-}" PPFP_UPSTREAM_CPU
    stage "$gpu" "${PPFP_UPSTREAM_GPU:-}" PPFP_UPSTREAM_GPU
    export TEAM_MATRIX_JOB_SECONDS="$wall_seconds"
    comparison=()
    rc_final=0
    for j in "${!jobs[@]}"; do
      IFS=$'\t' read -r i case_id variant <<< "${jobs[j]}"
      dest="$campaign/r$((i+1))_${case_id}_${variant}"
      mkdir -p "$dest"
      echo "Logs ($case_id $variant, allocation $((i+1))): $dest"
      rc=0
      command srun --input=none -p "${PARTITION:-nvidia}" -N1 -n1 -c 2 --gres=gpu:nvidia:1 --mem="${TEAM_MEM:-96G}" \
        -t "$wall" bash -l "$root/scripts/team.sh" --inside matrix "$dest" "$i" "$case_id" "$variant" \
        </dev/null 2>&1 | tee "$dest/srun.log" || rc=$?
      if [[ -s $dest/result.json ]]; then
        comparison+=("$dest/result.json")
      elif (( rc == 0 )); then
        echo "Missing result.json: $case_id $variant allocation $((i+1))" >&2
        rc=1
      fi
      printf '%s\n' "$rc" > "$dest/run.exit"
      # Preserve an entry for every planned job, even if the campaign is interrupted.
      awk -v entry="$((j+2))" -v rc="$rc" 'BEGIN { FS=OFS="\t" } NR==entry { $4=rc } { print }' \
        "$campaign/jobs.tsv" > "$campaign/jobs.tsv.tmp"
      mv "$campaign/jobs.tsv.tmp" "$campaign/jobs.tsv"
      if (( rc != 0 )); then
        echo "Job failed ($rc), keeping logs and continuing: $dest" >&2
        rc_final=$rc
      fi
    done
    if grep -q $'\tPENDING$' "$campaign/jobs.tsv"; then
      echo 'Matrix has unlaunched jobs; see jobs.tsv.' >&2
      rc_final=1
    fi
    # Even if Slurm provided no JSON results, compare uses jobs.tsv to render missing rows.
    python3 -u benchmark/team_report_matrix.py compare --out "$campaign" "${comparison[@]}" \
      2>&1 | tee "$campaign/compare.log" || rc_final=$?
    echo "Matrix results and job status: $campaign"
    exit "$rc_final"
  fi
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
if [[ $suite == big || $suite == matrix ]]; then
  budget=300
  if [[ $suite == matrix ]]; then
    budget=${TEAM_MATRIX_JOB_SECONDS:-300}
    [[ $budget =~ ^[0-9]+$ ]] && (( budget >= 45 )) || exit 2
  fi
  deadline=$(($(date +%s)+budget-15))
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
if [[ $suite == matrix ]]; then
  export OMP_PROC_BIND=false
  unset OMP_PLACES PPFP_DYNAMIC_FIXED_PERCENT PPFP_DYNAMIC_CHUNK PPFP_VALIDATION_CUT
fi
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
if [[ $suite == matrix ]]; then
  python3 -u benchmark/team_report_matrix.py run --case "${5:?missing matrix case}" \
    --variant "${6:?missing matrix variant}" --index "${4:-0}" --out "$out" \
    --exe "$build/ppfp" --revision "$(git rev-parse HEAD)" \
    --deadline "$deadline" --timeout "${CASE_TIMEOUT:-$((budget-20))}" 2>&1 | tee "$out/team.log"
  exit 0
fi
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
