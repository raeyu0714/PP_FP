#!/usr/bin/env bash
# Run on the Slurm submit host; cooperation suites share short allocations.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
suite=${1:-ratio}
trials=${TRIALS:-1}
if [[ "$suite" == confirm || "$suite" == final-confirm || ( "$suite" == plan && ( ${2:-} == confirm || ${2:-} == final-confirm ) ) ]]; then trials=${TRIALS:-3}; fi
if [[ "$suite" == plan ]]; then
  python3 benchmark/team_research.py plan --suite "${2:-all}" --trials "$trials"
  exit
fi
mkdir -p results
out=$(mktemp -d "$root/results/$(date +%Y%m%d_%H%M%S)_research_XXXXXX")
python3 benchmark/team_research.py plan --suite "$suite" --trials "$trials" > "$out/plan.json"
# Optional frozen subset for independent confirmation or resume, using the
# same row schema as plan.json. Never silently choose winners from timing data.
if [[ -n ${RESEARCH_PLAN:-} ]]; then cp "$RESEARCH_PLAN" "$out/plan.json"; fi
python3 - "$out/plan.json" <<'PY' > "$out/queue.tsv"
import json,sys
for i,row in enumerate(json.load(open(sys.argv[1]))):
    if row['cores'] not in (1,2): raise ValueError('at most two CPUs')
    print(i,row['cores'],sep='\t')
PY
cpu=3d9ff171b470b0e744957801ec2591e92e83543a
gpu=7ab53f4d3a2091288dce31392558433c0be62e86
stage() {
  local pin=$1 dir="$root/build-gpu4/pins/$1"
  if [[ ! -d "$dir" ]]; then
    mkdir -p "$root/build-gpu4/pins"
    local tmp
    tmp=$(mktemp -d "$root/build-gpu4/pins/research.XXXXXX")
    git -C "$tmp" init -q
    git -C "$tmp" fetch -q --depth=1 https://github.com/yuhsuncheng5-tech/stencil3d.git "$pin"
    git -C "$tmp" checkout -q --detach "$pin"
    mv "$tmp" "$dir"
  fi
  [[ $(git -C "$dir" rev-parse HEAD) == "$pin" && -z $(git -C "$dir" status --porcelain) ]]
  printf '%s\n' "$dir"
}
slurm=(--input=none -p "${PARTITION:-nvidia}" -N1 -n1 --gres=gpu:nvidia:1 --mem="${TEAM_MEM:-96G}" -t 00:05:00)
if [[ -n ${RESEARCH_NODE:-} ]]; then slurm+=(--nodelist="$RESEARCH_NODE"); fi
if [[ -n ${RESEARCH_BIN:-} ]]; then exe=$(realpath "$RESEARCH_BIN"); else
  cpu_dir=$(stage "$cpu"); gpu_dir=$(stage "$gpu")
  build="$root/build-gpu4/research-${out##*/}"
  srun "${slurm[@]}" -c2 bash -l scripts/team_profile.sh --build "$build" "$cpu_dir" "$gpu_dir" </dev/null 2>&1 | tee "$out/build.log"
  exe="$build/ppfp"
fi
[[ -x "$exe" ]]
sha256sum "$exe" > "$out/binary.sha256"
git rev-parse HEAD > "$out/revision.txt"
printf '%s\n' "$cpu" "$gpu" > "$out/upstream-pins.txt"
echo "Results: $out"
if [[ -n ${COOP_RESULT_FILE:-} ]]; then printf '%s\n' "$out" > "$COOP_RESULT_FILE"; fi
if [[ ${COOP_BATCH:-0} == 1 ]]; then
  python3 benchmark/coop_batch.py dispatch "$out" "$exe" "${slurm[@]}"
  exec python3 benchmark/team_research.py collect --plan-file "$out/plan.json" --out "$out"
fi
printf 'index\tcores\texit\n' > "$out/jobs.tsv"
while IFS=$'\t' read -r i cores; do
  mkdir -p "$out/$i"
  rc=0
  srun "${slurm[@]}" -c "$cores" bash -l -c 'if type module >/dev/null 2>&1; then module load "${CUDA_MODULE:-cuda/13.3}"; fi; exec python3 benchmark/team_research.py run "$@"' _ --plan-file "$out/plan.json" --index "$i" --exe "$exe" --out "$out/$i" --timeout "${RESEARCH_TIMEOUT:-240}" </dev/null > "$out/$i/srun.log" 2>&1 || rc=$?
  printf '%s\t%s\t%s\n' "$i" "$cores" "$rc" | tee -a "$out/jobs.tsv"
done < "$out/queue.tsv"
python3 benchmark/team_research.py collect --plan-file "$out/plan.json" --out "$out"
