#!/bin/bash
# Build the Python env of the comparison on a cluster node (Python 3.11, the versions the results were made with).
#   sbatch -A <account> -p <partition> -c 4 --mem=16G -t 01:00:00 -o setup-%j.out \
#          --export=ALL,CW_ROOT=<dir with algs/ and experiments/>,CW_ENV=<env prefix>,CW_BASE_ENV=<optional env to clone> \
#          experiments/sota/slurm/setup_env.sh
set -uo pipefail
: "${CW_ROOT:?}" "${CW_ENV:?}"
module load miniforge3 2>/dev/null || true
source "$(dirname "$(dirname "$(which conda)")")/etc/profile.d/conda.sh"
if [ -n "${CW_BASE_ENV:-}" ]; then
  conda create -y -p "$CW_ENV" --clone "$CW_BASE_ENV" || exit 1
else
  conda create -y -p "$CW_ENV" python=3.11 || exit 1
fi
conda activate "$CW_ENV"
if [ -z "${CW_BASE_ENV:-}" ]; then
  pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
  pip install --no-cache-dir numpy==2.4.3 pandas==3.0.1 scipy==1.15.3 scikit-learn==1.6.1 statsmodels==0.14.6 \
      networkx==3.6.1 numba==0.66.0 joblib==1.5.3 pgmpy==1.1.0 gcastle==1.0.4 openai python-dotenv tqdm matplotlib
fi
# LLM-CD (causal-learn) and LLM-greedy (causaldag), pinned, without letting pip move numpy / scipy
pip install --no-cache-dir --no-deps causal-learn==0.1.4.8 momentchi2==0.1.8 pydot==4.0.1 graphviz==0.21 \
    causaldag==0.1a163 conditional-independence==0.1a6 graphical-model-learning==0.1a8 graphical-models==0.1a21 \
    frozendict==2.4.7 numexpr==2.14.1 pygam==0.12.0 ipdb==0.13.13
cd "$CW_ROOT"
python -W ignore -c "
import causallearn, causaldag, castle, pgmpy, torch, openai
from algs.baselines import llm_cd, llm_greedy, llm_bfs, hykg_cf, data_driven
from algs.ges_prior.kg_prompt import estimate_kg_priors
print('imports ok; pgmpy', pgmpy.__version__, 'torch', torch.__version__)
"
pip list 2>/dev/null | grep -iE "^(pgmpy|numpy|pandas|scipy|networkx|torch|gcastle|causal-learn|causaldag|scikit-learn) "
echo SETUP_DONE
