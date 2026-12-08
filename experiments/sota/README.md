# GES-Prior against the state of the art: accuracy vs. time

Every number and the figure come from the scripts in this folder and the methods in
`algs/baselines/` and `algs/ges_prior/`.

| What | Where |
|---|---|
| Benchmarks: asia (8 vars, n=250/1000), child (20, n=500/2000), alarm (37, n=1000/4000), BEELINE GSD / HSC (19 / 11 genes, n=2000); 10 samples each; Wikidata grounding | `benchmarks.py`, `data/` |
| Methods: GES, PC, NOTEARS, DAG-GNN, LLM-BFS, HyKG-CF, LLM-greedy, LLM-CD, GES-Prior | `algs/baselines/`, `algs/ges_prior/` |
| LLMs: GLM-5.3-Flash (main; reasoning effort "low"), DeepSeek-V4.1-Flash-1017 (second; thinking off); answers cached by request | `algs/baselines/chat.py`, `cache/` |
| Offline grid (every method × every parameter value × 80 samples), compute timed | `run.py` → `out/<llm>/runs.jsonl` |
| Nested 5-fold CV of each tuned parameter | `cv.py` → `out/<llm>/heldout.csv` |
| Live LLM latency of exactly the scored runs' requests | `replay.py` → `out/<llm>/replay.jsonl` |
| Tables and figures | `plot.py` → `out/<llm>/summary.csv`, `pooled.csv`, `ties.csv`, `figure.pdf`, `bubble_groups.pdf` |

One folder per LLM under `out/`. The data-driven methods use no LLM and are run once, in the
main LLM's folder; the second LLM's folder holds only the LLM methods, and `plot.py` borrows
the data-driven rows.

## How to reproduce

```bash
# 0. once: the cached LLM answers (not in git; see "The LLM answer cache" below)
curl -L -o causalway-llm-cache.tar.gz <archive URL>
shasum -a 256 causalway-llm-cache.tar.gz        # must equal the checksum below
tar -C experiments/sota -xzf causalway-llm-cache.tar.gz

# 1. the grid, offline (no API key needed; any missing answer is an error, not a new query)
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python experiments/sota/run.py --n-jobs 16
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python experiments/sota/run.py --llm deepseek-v4.1-flash --n-jobs 16
python experiments/sota/cv.py
python experiments/sota/cv.py --llm deepseek-v4.1-flash

# 2. live LLM timing (sends requests; check the count first)
python experiments/sota/replay.py --count
ZHIPU_API_KEY=... python experiments/sota/replay.py --cap 8
DEEPSEEK_API_KEY=... python experiments/sota/replay.py --llm deepseek-v4.1-flash --cap 8

# 3. tables and figures
python experiments/sota/plot.py --cap 8
python experiments/sota/plot.py --llm deepseek-v4.1-flash --cap 8
```

On a Slurm cluster, `slurm/run_grid.sh` runs step 1 on one exclusive node (`CW_LLM` picks
the LLM) and `slurm/replay.sh` runs step 2 (it needs outbound HTTPS; if the compute nodes have
none, run `replay.py` where there is network: the measurement waits on the API, not on the CPU).
The published replays were run from a laptop on a home connection in Germany, both LLMs'
from the same machine; `replay.jsonl` records the host and time of every session.

## The LLM answer cache

Every F1 in the figures comes from cached LLM answers, so the grid reruns offline and without a
key. The cache holds 25,641 answers (GLM-5.3-Flash and DeepSeek-V4.1-Flash), one JSON file per
request: the messages and parameters sent, the answer, reasoning, log-probabilities where the
method asks for them, token usage, and the provider that served it. It contains no keys and no
instance data, only the benchmark variables' labels and Wikidata context.

It is not in git (about 250 MB unpacked). It is archived on Zenodo,
[10.5281/zenodo.24981261](https://doi.org/10.5281/zenodo.24981261), and also attached to the
[v1.0.0 GitHub release](https://github.com/SDM-TIB/CausalWay/releases/tag/v1.0.0):

```bash
cd experiments/sota
curl -L -o causalway-llm-cache.tar.gz \
  'https://zenodo.org/records/24981261/files/causalway-llm-cache.tar.gz?download=1'
shasum -a 256 causalway-llm-cache.tar.gz      # must match the table below
tar xzf causalway-llm-cache.tar.gz
```


| file | size | SHA-256 |
|---|---|---|
| `causalway-llm-cache.tar.gz` | 39 MB | `ee9bade08c9d6eedf576392f8011e3dd80a3e2c2b143fb5e876cfc2ed94adce8` |

Unpacked into `experiments/sota/` it becomes `cache/prior/` (GES-Prior's pair priors) and
`cache/chat/` (the other learners' requests). `run.py` reads it offline. A missing answer is an
error, never a new request. The archive was built from the reference experiments with
`import_reference.py`.

## What the time axis means

A method's time per run has two parts, measured separately so that neither depends on
the other:

* **compute** (`C`): the method's own work on one sample, one thread, on one cluster node,
  with the cached answers' read time subtracted. HyKG-CF and LLM-greedy include the GES run
  they start from.
* **LLM time**: the run's requests re-sent live. Requests that do not read each other's
  answers form a *round* (each method's module docstring says which of its calls are
  independent, and why). Reported three ways:
  `L_seq` = all latencies added (one request at a time),
  `L_par` = the slowest request of each round, added (unbounded concurrency),
  `L_cap` = each round's measured wall time at a fixed concurrency (`--cap`).

The figure places a method at `C + L_par` and draws a line to `C + L_seq`. GES-Prior asks
about every pair of variables, which costs many tokens, but all pairs form one round, so
its `L_par` is a single request's latency. LLM-BFS is one conversation and cannot be
parallelised: its two times coincide.

## Decisions fixed before any result was looked at

* Datasets were chosen by size (8 / 20 / 37 variables), at the larger sample size of each.
* No prompt names a benchmark variable: variables are named by their Wikidata entity label
  (an LLM can recall the published graphs of these networks from their variable names).
* Every LLM method gets the same evidence: the Wikidata triples of each variable's entity.
* Every tuned method (PC α, NOTEARS / DAG-GNN threshold, LLM-greedy tolerance, LLM-CD α,
  GES-Prior λ) is tuned by the same nested CV; GES, LLM-BFS and HyKG-CF have no parameter.

Decided afterwards, and said so wherever the results are reported: GES-Prior's hill-climbing
start, a consistent extension of the CPDAG (the start of the reference experiments), was fixed
after the GLM results were in. It is the only start `discover_structure` has, so Studio runs
the method evaluated here.

The second LLM (DeepSeek-V4.1-Flash) was added after the GLM results were in, to check that
the comparison does not hinge on one LLM. Its answers are the reference experiments' cached
answers (the same requests as GLM's, under DeepSeek's settings). The DeepSeek grid
(1,680 runs, 0 failed, 0 cache misses) reproduces the reference's stored F1 exactly in
1,657 of 1,679 comparable runs. The 22 others are all GES-Prior on GSD (continuous data),
1–3 edges apart, mean F1 .339 here vs .340 in the reference; their cause was not isolated
(changes to the GES implementation since the reference runs and floating-point ties in the
Gaussian BIC are both candidates). LLM-greedy uses its paper's logprob scoring with DeepSeek, and its
sampling variant with GLM, which returns no log-probabilities.

## What a replay records

Per request: latency, rate-limit refusals and the time spent waiting them out (not part of
the latency), prompt / completion / reasoning tokens, finish reason, the model id the server
reports, the fresh answer and whether it equals the cached one. Per round: its wall time at
the concurrency cap and the methods that use it. Per session: host, time, settings, library
versions. Rounds are sent in a seeded random order so that the API's load over the hours of
a replay does not fall on one method.

## Known limitations

* The F1 comes from the cached answers and the latency from a later re-send of the same
  requests; the fresh answers are recorded but never used for a graph. A request's latency
  depends on the answer the model writes that time, so it is a sample of the latency, not the
  original one.
* One cached answer set per LLM: the F1 spread over the ten samples reflects the data, not
  the LLM's sampling.
* Neither API names a snapshot in its replies (GLM reports `glm-5.3-flash`, DeepSeek the
  alias `deepseek-flash`). The cached DeepSeek answers are from DeepSeek-V4.1-Flash-1017; a
  replay reaches whatever the provider serves on the day, and records the model id and system
  fingerprint the server reports.
* GLM's endpoint refuses some concurrent requests (HTTP 429). The waits are recorded and
  excluded from `L_seq` / `L_par`, but they are inside `L_cap`.
* Answers that never parsed were not cached when they were collected. Offline, such a call
  is a cache miss, which LLM-CD and LLM-greedy treat as "no usable answer", the outcome the
  original run had; `cache_misses` in each row counts them. They are not re-sent by the
  replay, so those runs' LLM time is slightly under-counted.
* Fisher-z / linear models on label-encoded categorical data (PC, NOTEARS, DAG-GNN) are
  misspecified; that is how they are commonly run on these benchmarks.
