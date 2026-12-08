#!/bin/bash
# run_all.sh on ONE exclusive cluster node, so every timing in the paper comes from the same hardware
# as the comparison's grid (experiments/sota/slurm/run_grid.sh).
#   sbatch -A <account> -p <partition> -N 1 --exclusive --mem=0 -t 08:00:00 -o run_all-%j.out \
#          --export=ALL,CW_ROOT=<repo copy>,CW_ENV=<env prefix> experiments/slurm_run_all.sh
# Every worker is single-threaded (BLAS / torch), so a run's time is one core's time.
# The experiments need no network; e6_endpoint.py (a live public endpoint) is not part of run_all.sh.
set -uo pipefail
: "${CW_ROOT:?}" "${CW_ENV:?}"
module load miniforge3 2>/dev/null || true
source "$(dirname "$(dirname "$(which conda)")")/etc/profile.d/conda.sh"
conda activate "$CW_ENV"
cd "$CW_ROOT"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 TQDM_DISABLE=1 PYTHONWARNINGS=ignore
echo "start $(date -Is) $(hostname) logical_cpus=${SLURM_CPUS_ON_NODE:-?}" \
     "cpu='$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)'"
PY="$(which python)" bash experiments/run_all.sh
echo "ALL_DONE $(date -Is)"
