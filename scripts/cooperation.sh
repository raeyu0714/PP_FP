#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == plan ]]; then
    shift
    exec python3 benchmark/cooperation.py "$@"
fi
if [[ ${1:-} == repair ]]; then
    mkdir -p results
    python3 benchmark/repair_ratio.py cores "$(mktemp -d results/cores-XXXXXX)"
    work=$(mktemp -d)
    trap 'rm -f "$work/plan.json" "$work/result"; rmdir "$work"' EXIT
    python3 benchmark/repair_ratio.py plan > "$work/plan.json"
    COOP_RESULT_FILE="$work/result" COOP_BATCH=1 RESEARCH_PLAN="$work/plan.json" bash scripts/team_research.sh ratio
    python3 benchmark/repair_ratio.py merge "$(cat "$work/result")"
    exit
fi
if [[ ${1:-} == main ]]; then
    result=$(mktemp)
    trap 'rm -f "$result"' EXIT
    COOP_RESULT_FILE="$result" bash scripts/cooperation.sh ratio
    source_dir=$(cat "$result")
    echo "Freezing static selections from $source_dir"
    RESEARCH_BIN=$(cut -c67- "$source_dir/binary.sha256") bash scripts/cooperation.sh confirm --source "$source_dir"
    exit
fi
temp=$(mktemp)
trap 'rm -f "$temp"' EXIT
python3 benchmark/cooperation.py "$@" > "$temp"
if [[ $1 == large ]]; then export TEAM_MEM=${TEAM_MEM:-128G}; fi
export COOP_BATCH=1
export RESEARCH_PLAN="$temp"
bash scripts/team_research.sh ratio
