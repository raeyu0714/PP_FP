#!/usr/bin/env bash
# PP_FP GPU4 diagnostic campaign. Run from the Slurm submit host:
#   bash scripts/team_profile.sh all        # build + Systems x2, Compute x1, thread sweep x6
#   bash scripts/team_profile.sh plan       # print the plan without building/submitting
#   bash scripts/team_profile.sh trace      # Systems only, O64B
#   bash scripts/team_profile.sh compute    # Compute only, reduced Z / artificial 2 GiB cap
#   bash scripts/team_profile.sh threads    # timing only, O64B, 12 steps, 2 and 4 allocated cores
# Optional: PROFILE_BIN=/absolute/path/to/ppfp skips the fresh build.
# Optional: PROFILE_SHAPE=A PROFILE_STEPS=32 bash scripts/team_profile.sh threads
# Optional: PROFILE_CPUS="2 4 8" for thread tests, only when the partition supports it.
# Profiler runs are diagnostics, not scored timings. Coordinates and cap match O64
# except the Compute probe. Do not compare different step counts as speedups.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"

load_cuda() {
  if ! type module >/dev/null 2>&1; then
    local init
    for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do
      if [[ -r $init ]]; then set +u; source "$init"; set -u; break; fi
    done
  fi
  if type module >/dev/null 2>&1; then
    set +u
    module load "${CUDA_MODULE:-cuda/13.3}"
    set -u
  fi
}

stage_pin() {
  local pin=$1 dir="$root/build-gpu4/pins/$1" tmp
  if [[ ! -d $dir ]]; then
    mkdir -p -- "$(dirname "$dir")"
    tmp=$(mktemp -d "$(dirname "$dir")/profile-stage.XXXXXX")
    if ! (git -C "$tmp" init -q &&
          GIT_TERMINAL_PROMPT=0 git -C "$tmp" fetch -q --no-tags --depth=1 https://github.com/yuhsuncheng5-tech/stencil3d.git "$pin" &&
          git -C "$tmp" checkout -q --detach "$pin"); then
      rm -rf -- "$tmp"
      return 1
    fi
    mv -Tn -- "$tmp" "$dir"
    if [[ -d $tmp ]]; then rm -rf -- "$tmp"; fi
  fi
  [[ $(git -C "$dir" rev-parse HEAD) == "$pin" && -z $(git -C "$dir" status --porcelain) ]] ||
    { echo "Expected a clean checkout of upstream pin $pin" >&2; return 1; }
  printf '%s\n' "$dir"
}

if [[ ${1:-} == --build ]]; then
  shift
  [[ $# == 3 ]] || exit 2
  load_cuda
  build=$1 cpu=$2 gpu=$3
  cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release -DPPFP_CUDA=ON \
    "-DCMAKE_CUDA_COMPILER=$(command -v nvcc)" "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-120}" \
    "-DPPFP_UPSTREAM_CPU=$cpu" "-DPPFP_UPSTREAM_GPU=$gpu" -DSTENCIL_ENABLE_CUDA=OFF
  cmake --build "$build" -j "${SLURM_CPUS_PER_TASK:-2}"
  ctest --test-dir "$build" --output-on-failure
  exit
fi

if [[ ${1:-} != --run ]]; then
  target=${1:-all}
  [[ $# -le 1 && $target =~ ^(all|plan|trace|compute|threads)$ ]] || { sed -n '2,12p' "$0"; exit 2; }
  shape=${PROFILE_SHAPE:-B}
  steps=${PROFILE_STEPS:-12}
  [[ $shape =~ ^[AB]$ && $steps =~ ^[1-9][0-9]*$ ]] || exit 2
  read -r -a cores <<< "${PROFILE_CPUS:-2}"
  plan=()
  if [[ $target == all || $target == plan || $target == trace ]]; then
    plan+=("nsys $shape tail 2 4" "nsys $shape dynamic 2 4")
  fi
  if [[ $target == all || $target == plan || $target == compute ]]; then
    plan+=("ncu $shape tail 2 4")
  fi
  if [[ $target == all || $target == plan || $target == threads ]]; then
    i=0
    declare -A seen=()
    modes=(tail fixed33 dynamic)
    for c in "${cores[@]}"; do
      [[ $c =~ ^([2-9]|[1-9][0-9]+)$ && ! ${seen[$c]+yes} ]] || exit 2
      seen[$c]=1
      for j in 0 1 2; do plan+=("bench $shape ${modes[(i+j)%3]} $c $steps"); done
      i=$((i+1))
    done
    [[ $i -gt 0 ]] || exit 2
  fi
  printf '%s\n' 'phase shape variant allocated_cpus steps' "${plan[@]}"
  [[ $target != plan && ${PROFILE_PLAN:-0} != 1 ]] || exit 0
  command -v srun >/dev/null || { echo 'Run this command on the Slurm submit host.' >&2; exit 2; }
  mkdir -p results
  campaign=$(mktemp -d "$root/results/$(date +%Y%m%d_%H%M%S)_team_profile_XXXXXX")
  printf '%s\n' "${plan[@]}" > "$campaign/plan.txt"
  printf 'phase\tshape\tvariant\tcpus\tsteps\tstatus\n' > "$campaign/jobs.tsv"
  printf 'shape\tvariant\tcpus\tsteps\tREADY_MS\tTIME_MS\tCPU_MS\tPACK_MS\tCOMMIT_MS\tCPU_PLANE_UPDATES\tDYNAMIC_CPU_THREADS\tOOC_H2D_BYTES\tOOC_D2H_BYTES\n' > "$campaign/timing.tsv"
  echo "Results: $campaign"
  slurm=(--input=none -p "${PARTITION:-nvidia}" -N1 -n1 --gres=gpu:nvidia:1 --mem="${TEAM_MEM:-96G}" -t "${PROFILE_WALLTIME:-00:05:00}")
  if [[ -n ${PROFILE_NODE:-} ]]; then slurm+=(--nodelist="$PROFILE_NODE"); fi
  if [[ -n ${PROFILE_BIN:-} ]]; then
    exe=$(realpath -- "$PROFILE_BIN")
    [[ -x $exe ]] || { echo "Not executable: $exe" >&2; exit 2; }
  else
    cpu=$(stage_pin 3d9ff171b470b0e744957801ec2591e92e83543a)
    gpu=$(stage_pin 7ab53f4d3a2091288dce31392558433c0be62e86)
    build="$root/build-gpu4/profile-${campaign##*/}"
    command srun "${slurm[@]}" -c2 bash -l "$root/scripts/team_profile.sh" --build "$build" "$cpu" "$gpu" </dev/null 2>&1 | tee "$campaign/build.log"
    exe="$build/ppfp"
    [[ -x $exe ]] || exit 2
  fi
  failed=0
  for entry in "${plan[@]}"; do
    read -r phase shape variant c steps <<< "$entry"
    dest="$campaign/$phase-$shape-$variant-c$c"
    mkdir -p "$dest"
    rc=0
    command srun "${slurm[@]}" -c "$c" env PROFILE_OUT="$dest" bash -l "$root/scripts/team_profile.sh"       --run "$phase" "$shape" "$variant" "$exe" "$steps" </dev/null 2>&1 | tee "$dest/srun.log" || rc=$?
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$phase" "$shape" "$variant" "$c" "$steps" "$rc" >> "$campaign/jobs.tsv"
    if (( rc == 0 )) && [[ $phase == bench ]]; then
      awk -v row="$shape\t$variant\t$c\t$steps" '
        {for (i=1; i<=NF; i++) if (index($i,"=")) {split($i,v,"="); m[v[1]]=v[2]}}
        END {n=split("READY_MS TIME_MS CPU_MS PACK_MS COMMIT_MS CPU_PLANE_UPDATES DYNAMIC_CPU_THREADS OOC_H2D_BYTES OOC_D2H_BYTES", k, " ");
             printf "%s",row; for (j=1; j<=n; j++) printf "\t%s",m[k[j]]; print ""}
      ' "$dest/solver.log" >> "$campaign/timing.tsv"
    fi
    if (( rc != 0 )); then failed=1; fi
  done
  if (( failed != 0 )); then echo "Some jobs failed; see $campaign/jobs.tsv" >&2; fi
  exit "$failed"
fi

shift
load_cuda
if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: bash pp_fp_profile.sh {bench|nsys|ncu} {A|B} {tail|fixed33|dynamic} /path/to/ppfp [steps]" >&2
  exit 2
fi
phase=$1 shape=$2 variant=$3 exe=$(realpath -- "$4")
[[ -x $exe ]] || { echo "ppfp is not executable: $exe" >&2; exit 2; }
case $shape in A) ny=1024; nz=4096; cut=2154;; B) ny=2048; nz=2048; cut=1078;; *) exit 2;; esac
case $variant in tail) mode=gpu-team-tail;; fixed33|dynamic) mode=hybrid-team-dynamic;; *) exit 2;; esac
case $phase in bench) steps=${5:-12};; nsys) steps=${5:-4};; ncu) steps=${5:-4};; *) exit 2;; esac
[[ $steps =~ ^[1-9][0-9]*$ ]] || exit 2
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:?Use srun -c 2, 4, or 8} OMP_PROC_BIND=false
unset OMP_PLACES ST_KERNEL PPFP_CPU_PLANES PPFP_DYNAMIC_FIXED_PERCENT PPFP_DYNAMIC_CHUNK PPFP_GENERATED_SEED
export PPFP_TEAM_T=2 PPFP_OOC_BYTES=32598130688 PPFP_VALIDATION_CUT=$cut
if [[ $variant == fixed33 ]]; then export PPFP_DYNAMIC_FIXED_PERCENT=33; fi
if [[ $phase == ncu ]]; then
  # Replay-safe kernel probe: keep XY, shrink Z, and force tail staging with a small cap.
  # Not a substitute for the O64 benchmark. Use the nsys trace to choose launch index.
  [[ $variant == tail ]] || { echo "Use ncu with tail" >&2; exit 2; }
  nz=256
  export PPFP_OOC_BYTES=2147483648
  export PPFP_VALIDATION_CUT=$((nz - PPFP_OOC_BYTES / (16*1024*ny) + 1))
fi
out=${PROFILE_OUT:-results/profile-${SLURM_JOB_ID:-manual}-$phase-$shape-$variant-c$OMP_NUM_THREADS}
mkdir -p -- "$out"
argv=("$exe" "$mode" 1024 "$ny" "$nz" "$steps" @generated @validate)
{
  date -Is; hostname
  git rev-parse HEAD || :
  sha256sum "$exe"
  grep '^Cpus_allowed_list:' /proc/self/status
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,uuid,driver_version --format=csv || :
  printf '%s=%s\n' phase "$phase" variant "$variant" omp_threads "$OMP_NUM_THREADS" cap "$PPFP_OOC_BYTES"
  printf '%q ' "${argv[@]}"; printf '\n'
} > "$out/environment.log"
case $phase in
  bench)
    "${argv[@]}" 2>&1 | tee "$out/solver.log"
    grep -q 'READY_MS=' "$out/solver.log" || { echo 'No READY_MS in solver output' >&2; exit 1; }
    ;;
  nsys)
    nsys --version >> "$out/environment.log"
    nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
      --output="$out/timeline" "${argv[@]}" 2>&1 | tee "$out/solver.log"
    nsys stats --report cuda_gpu_trace,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
      --format csv --output "$out/stats" "$out/timeline.nsys-rep"
    ;;
  ncu)
    ncu --version >> "$out/environment.log"
    ncu --kernel-name-base demangled --kernel-name 'regex:z_streaming::kernel' \
      --launch-skip "${NCU_SKIP:-0}" --launch-count 1 \
      --section SpeedOfLight --section MemoryWorkloadAnalysis \
      --export "$out/kernel" "${argv[@]}" 2>&1 | tee "$out/solver.log"
    [[ -s $out/kernel.ncu-rep || -s $out/kernel.ncu-repz ]] || {
      echo "No kernel report confirmed; check driver counter permissions and the kernel filter." >&2
      exit 1
    }
    ;;
esac
printf 'Saved to %s\n' "$out"
