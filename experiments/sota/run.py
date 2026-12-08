"""Run every method over the benchmark grid and its parameter grid, offline, timing the compute.

    PYTHONHASHSEED=0 python experiments/sota/run.py --n-jobs 40            # everything, GLM
    PYTHONHASHSEED=0 python experiments/sota/run.py --llm deepseek-v4.1-flash --n-jobs 40   # LLM methods, DeepSeek
    PYTHONHASHSEED=0 python experiments/sota/run.py --methods GES-Prior --datasets asia --seeds 0 --n-jobs 1

One JSON line per (method, dataset, n, seed, parameter value) in ``out/<llm>/runs.jsonl``,
append-only; a finished (method, run, value) is skipped on the next call, a failed one is retried.

One folder per LLM. The data-driven methods do not use an LLM, so they are run once, with the
main LLM (``LLM``); another LLM's run defaults to the LLM methods only, and ``plot.py`` takes the
data-driven rows from the main LLM's folder.

What a row's time means
-----------------------
``t_compute`` is the wall time of the method on one sample, single-threaded, *minus* the time
spent reading cached LLM answers (``Chat.stats["t_chat"]``). It includes everything else the
method does with the data, including the GES run that HyKG-CF and LLM-greedy start from. For
NOTEARS and DAG-GNN one fit serves every threshold, and for LLM-greedy one set of answers and
one MEC enumeration serve every tolerance: their rows carry the shared time plus the time of
the parameter-specific step. The LLM's own latency is not here: ``calls`` lists every LLM call
the run made (round, store, cache key, tokens), and ``replay.py`` measures those calls live.

Hill climbing in GES-Prior breaks score ties in set-iteration order, so PYTHONHASHSEED must
be fixed (the runner refuses to start otherwise).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])

import numpy as np  # noqa: E402

from experiments.sota.benchmarks import GROUPS, SEEDS, evaluate, load  # noqa: E402

OUT_ROOT = HERE / "out"
CACHE = HERE / "cache"
LLM = "glm-5.3-flash"              # the main LLM; its folder also holds the data-driven runs


def out_dir(llm: str = LLM) -> Path:
    return OUT_ROOT / llm


OUT = out_dir(LLM)

# method -> (parameter, grid, default); untuned methods have no entry
GRIDS: Dict[str, tuple] = {
    "PC": ("alpha", [0.001, 0.005, 0.01, 0.05, 0.1, 0.2], 0.05),
    "NOTEARS": ("w_threshold", [0.05, 0.1, 0.2, 0.3, 0.4, 0.5], 0.3),
    "DAG-GNN": ("graph_threshold", [0.05, 0.1, 0.2, 0.3, 0.4, 0.5], 0.3),
    "LLM-greedy": ("tol", [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5], 0.1),
    # alpha = 0.001 is left out: with the LLM band |p - alpha| < 0.001 it would contain p = 0, and
    # the LLM would decide every strongly dependent test, which is not the method
    "LLM-CD": ("alpha", [0.005, 0.01, 0.05, 0.1, 0.2], 0.05),
    "GES-Prior": ("lam", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0], 1.0),
}
METHODS = ["GES", "PC", "NOTEARS", "DAG-GNN", "LLM-BFS", "HyKG-CF", "LLM-greedy", "LLM-CD", "GES-Prior"]
LLM_METHODS = {"LLM-BFS", "HyKG-CF", "LLM-greedy", "LLM-CD", "GES-Prior"}
# one task covers the whole grid (shared fit / answers)
SHARED_GRID = {"NOTEARS", "DAG-GNN", "LLM-greedy"}
# rough cost of a task (variables^2 * rows), for longest-first scheduling
WEIGHT = {"DAG-GNN": 50, "GES-Prior": 6, "LLM-greedy": 3, "HyKG-CF": 2, "LLM-CD": 2, "NOTEARS": 2}


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def tasks(methods, datasets, seeds, llm: str = LLM) -> List[dict]:
    out = []
    for ds, n in GROUPS:
        if datasets and ds not in datasets:
            continue
        for seed in seeds:
            for m in methods:
                if m in GRIDS and m not in SHARED_GRID:
                    out += [{"method": m, "dataset": ds, "n": n, "seed": seed, "value": v, "llm": llm}
                            for v in GRIDS[m][1]]
                else:
                    out.append({"method": m, "dataset": ds, "n": n, "seed": seed, "value": None, "llm": llm})
    return out


def _ges(problem):
    """GES with the dataset's BIC: (CPDAG, DAG = a consistent extension of it)."""
    from algs.ges_prior.ges_phase_I import ges_phase_i
    from algs.ges_prior.operators.graph import _to_dag
    cpdag = ges_phase_i(problem.data, True, problem.score)
    return cpdag.astype(int), _to_dag(cpdag).astype(int)


def run_task(task: dict) -> List[dict]:
    """Rows of one task (one per parameter value)."""
    import logging
    logging.disable(logging.WARNING)          # pgmpy logs every inferred dtype and CPD rounding
    from algs.baselines.chat import LLMS, Chat
    m, value, llm = task["method"], task["value"], task.get("llm", LLM)
    inst = load(task["dataset"], task["n"], task["seed"])
    P = inst.problem
    chat = Chat(llm, cache_dir=CACHE, offline=True)
    results = []                  # (value, adj, t_compute, extra)
    t0 = time.perf_counter()

    if m == "GES":
        _, dag = _ges(P)
        results.append((None, dag, time.perf_counter() - t0, {}))
    elif m == "PC":
        from algs.baselines.data_driven import pc
        results.append((value, pc(P.data, value), time.perf_counter() - t0, {}))
    elif m in ("NOTEARS", "DAG-GNN"):
        from algs.baselines import data_driven as dd
        W = dd.notears_weights(P.data) if m == "NOTEARS" else dd.daggnn_weights(P.data)
        t_fit = time.perf_counter() - t0
        for v in GRIDS[m][1]:
            t = time.perf_counter()
            adj = dd.threshold_graph(W, v, "notears" if m == "NOTEARS" else "daggnn")
            results.append((v, adj, t_fit + time.perf_counter() - t, {"t_shared": t_fit}))
    elif m == "LLM-BFS":
        from algs.baselines.llm_bfs import llm_bfs
        out = llm_bfs(P, chat)
        results.append((None, out.pop("adj"), time.perf_counter() - t0, out))
    elif m == "HyKG-CF":
        from algs.baselines.hykg_cf import hykg_cf
        _, dag = _ges(P)
        out = hykg_cf(P, chat, dag)
        results.append((None, out.pop("adj"), time.perf_counter() - t0, out))
    elif m == "LLM-greedy":
        from algs.baselines import llm_greedy as lg
        cpdag, _ = _ges(P)
        tols = GRIDS[m][1]
        # the paper's scoring reads log-probabilities; an LLM without them gets the sampling variant
        outs = lg.llm_greedy(P, chat, cpdag, tols=tols, scoring="logprob" if LLMS[llm]["logprobs"] else "sample")
        t_all = time.perf_counter() - t0
        # the tolerance-specific search is cheap and was run inside llm_greedy; its share is not
        # separable without re-running it, so every tolerance carries the whole time
        for o in outs:
            results.append((o.pop("tol"), o.pop("adj"), t_all, {**o, "t_shared": t_all}))
    elif m == "LLM-CD":
        from algs.baselines.llm_cd import llm_cd
        out = llm_cd(P, chat, alpha=value)
        results.append((value, out.pop("adj"), time.perf_counter() - t0, out))
    elif m == "GES-Prior":
        from algs.ges_prior.kg_prompt import estimate_kg_priors
        from algs.ges_prior.learn_bn import discover_structure
        priors = estimate_kg_priors(P, chat)
        adj = discover_structure(P.data, algorithm="GES-M-B-HL", priors=priors, lambda_prior=value,
                                 base_score=P.score)
        results.append((value, np.asarray(adj, dtype=int), time.perf_counter() - t0,
                        {"n_pairs": priors["n_pairs"], "n_failed": priors["n_failed"]}))
    else:
        raise ValueError(f"unknown method {m!r}")

    t_chat = chat.stats["t_chat"]
    calls = [[c.round, c.label, c.store, c.key, c.input, c.output] for c in chat.trace]
    rows = []
    for v, adj, t, extra in results:
        adj = np.asarray(adj, dtype=int)
        row = {"method": m, "dataset": inst.dataset, "n": inst.n, "seed": inst.seed, "run_id": inst.run_id,
               "param": GRIDS[m][0] if m in GRIDS else None, "value": v,
               **evaluate(inst.truth, adj), "t_compute": max(0.0, t - t_chat), "t_chat_lookup": t_chat,
               "edges": [[i, j] for i, j in np.argwhere(adj)], **extra}
        if m in LLM_METHODS:
            row.update({"llm": llm, "llm_calls": chat.stats["calls"], "input_tokens": chat.stats["input_tokens"],
                        "output_tokens": chat.stats["output_tokens"], "cache_misses": chat.stats["cache_misses"],
                        "calls": calls})
        rows.append(row)
    return rows


def _append(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, default=_jsonable) + "\n" for r in rows)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(text)
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def _task_id(t: dict) -> str:
    return f"{t['method']}|{t['dataset']}-{t['n']}-{t['seed']}|{t['value']}"


def _one(task: dict, out: str) -> str:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    base = {**task, "host": socket.gethostname(), "cpu": cpu_model(), "time_finished": None}
    try:
        rows = run_task(task)
        for r in rows:
            r.update({"task_id": _task_id(task), "status": "ok", "error": None, "host": base["host"],
                      "cpu": base["cpu"], "time_finished": time.time()})
    except Exception as e:
        rows = [{**base, "task_id": _task_id(task), "status": "error", "error": f"{type(e).__name__}: {e}",
                 "traceback": traceback.format_exc(), "time_finished": time.time()}]
    _append(Path(out), rows)
    return rows[0]["status"]


def done_tasks(path: Path) -> set:
    if not path.exists():
        return set()
    last = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        last[r["task_id"]] = r["status"]
    return {k for k, s in last.items() if s == "ok"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from algs.baselines.chat import LLMS
    ap.add_argument("--llm", default=LLM, choices=list(LLMS))
    ap.add_argument("--methods", nargs="*", choices=METHODS,
                    help="default: every method for the main LLM, the LLM methods for another LLM")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, help="default: out/<llm>/runs.jsonl")
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("set PYTHONHASHSEED=0 (GES-Prior's hill climbing breaks ties in hash order)")
    if a.methods is None:
        a.methods = METHODS if a.llm == LLM else [m for m in METHODS if m in LLM_METHODS]
    a.out = a.out or out_dir(a.llm) / "runs.jsonl"
    todo_all = tasks(a.methods, a.datasets, a.seeds, a.llm)
    done = done_tasks(a.out)
    todo = [t for t in todo_all if _task_id(t) not in done]
    weight = {(ds, n): len(load(ds, n, 0).problem.variables) ** 2 * n for ds, n in GROUPS}
    todo.sort(key=lambda t: -WEIGHT.get(t["method"], 1) * weight[(t["dataset"], t["n"])])
    print(f"{len(todo_all)} tasks, {len(todo_all) - len(todo)} done, {len(todo)} to run, n_jobs={a.n_jobs} "
          f"-> {a.out}  [{socket.gethostname()}, {cpu_model()}]", flush=True)
    if not todo:
        return
    t0, counts = time.time(), {"ok": 0, "error": 0}
    if a.n_jobs == 1:
        gen = (_one(t, str(a.out)) for t in todo)
    else:
        from joblib import Parallel, delayed
        gen = Parallel(n_jobs=a.n_jobs, backend="loky", return_as="generator_unordered", batch_size=1)(
            delayed(_one)(t, str(a.out)) for t in todo)
    for k, status in enumerate(gen, 1):
        counts[status] += 1
        if k % 20 == 0 or k == len(todo) or status == "error":
            print(f"{k}/{len(todo)} ok={counts['ok']} failed={counts['error']} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
