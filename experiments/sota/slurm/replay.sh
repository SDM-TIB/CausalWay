#!/bin/bash
# Live LLM timing of the scored runs (needs the API key; reads it from a file only the user can read).
#   sbatch -A <account> -p <partition> -c 4 --mem=8G -t 12:00:00 -o replay-%j.out \
#          --export=ALL,CW_ROOT=<repo copy>,CW_ENV=<env prefix>,CW_KEY_FILE=<file with the key>,CW_CAP=8 \
#          experiments/sota/slurm/replay.sh
set -uo pipefail
: "${CW_ROOT:?}" "${CW_ENV:?}" "${CW_KEY_FILE:?}"
module load miniforge3 2>/dev/null || true
source "$(dirname "$(dirname "$(which conda)")")/etc/profile.d/conda.sh"
conda activate "$CW_ENV"
cd "$CW_ROOT"
export ZHIPU_API_KEY="$(cat "$CW_KEY_FILE")"
echo "start $(date -Is) $(hostname) cap=${CW_CAP:-8} tag=${CW_TAG:-main}"
python -W ignore experiments/sota/replay.py --cap "${CW_CAP:-8}" --tag "${CW_TAG:-main}" ${CW_ARGS:-}
echo "ALL_DONE $(date -Is)"
