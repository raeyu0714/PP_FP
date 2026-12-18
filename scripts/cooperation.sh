#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == plan ]]; then
    shift
    exec python3 benchmark/cooperation.py "$@"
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
export RESEARCH_TIMEOUT=${RESEARCH_TIMEOUT:-900}
export RESEARCH_WALLTIME=${RESEARCH_WALLTIME:-00:35:00}
export RESEARCH_PLAN="$temp"
bash scripts/team_research.sh ratio
