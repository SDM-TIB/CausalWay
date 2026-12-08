#!/bin/bash
# The offline grid on ONE exclusive node, so every method's compute time is measured on the same hardware.
#   sbatch -A <account> -p <partition> -N 1 --exclusive --mem=0 -t 2-00:00:00 -o grid-%j.out \
#          --export=ALL,CW_ROOT=<repo copy>,CW_ENV=<env prefix>[,CW_LLM=deepseek-v4.1-flash] experiments/sota/slurm/run_grid.sh
# Workers = half the node's cores, one thread each (BLAS / torch single-threaded), PYTHONHASHSEED=0.
set -uo pipefail
: "${CW_ROOT:?}" "${CW_ENV:?}"
module load miniforge3 2>/dev/null || true
source "$(dirname "$(dirname "$(which conda)")")/etc/profile.d/conda.sh"
conda activate "$CW_ENV"
cd "$CW_ROOT"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 TQDM_DISABLE=1 PYTHONWARNINGS=ignore
# One worker per physical core: Slurm counts hyperthreads, and two workers on one core would
# slow each other down and inflate the measured times. (`nproc` is useless here: it obeys
# OMP_NUM_THREADS=1.)
LOGICAL=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
NJ=${CW_JOBS:-$(( LOGICAL / 2 ))}
echo "start $(date -Is) $(hostname) logical_cpus=$LOGICAL jobs=$NJ affinity=$(taskset -cp $$ | cut -d: -f2)" \
     "cpu='$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)'"
if [ -n "${ZHIPU_API_KEY:-}${DEEPSEEK_API_KEY:-}" ]; then
  echo "refusing: an API key is set in the grid job (it must run offline)"; exit 1
fi
LLM=${CW_LLM:-glm-5.3-flash}
python -W ignore experiments/sota/run.py --llm "$LLM" --n-jobs "$NJ" ${CW_ARGS:-}
python -W ignore experiments/sota/cv.py --llm "$LLM"
echo "ALL_DONE $(date -Is)"
