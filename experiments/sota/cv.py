"""Nested cross-validation of every tuned method's parameter, per (dataset, n).

    python experiments/sota/cv.py [--llm glm-5.3-flash]   # out/<llm>/runs.jsonl -> heldout.csv, selected.csv

The ten samples of a group form five folds of two consecutive seeds. For each fold, the
parameter value with the best mean F1 on the eight training samples is chosen (ties: lower
mean SHD, then the value closest to the default on a log scale, then the smaller value) and
the two held-out samples are scored with it. A value is selectable only if all ten of its
runs finished. Untuned methods (GES, LLM-BFS, HyKG-CF) contribute their runs as they are.

Every held-out row keeps the run's compute time and the key of its row in runs.jsonl, so
``replay.py`` can time exactly the LLM calls of the configuration that was scored.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE.parents[1]))

from experiments.sota.run import GRIDS, LLM, METHODS, out_dir  # noqa: E402

KEEP = ["method", "dataset", "n", "seed", "run_id", "value", "F1", "SHD", "Precision", "Recall", "t_compute",
        "llm_calls", "input_tokens", "output_tokens", "cache_misses", "task_id", "host", "cpu"]


def load_runs(path: Path) -> pd.DataFrame:
    last = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("status") != "ok" or r["method"] not in METHODS:    # rows of retired arms stay in the log
            continue
        r.pop("calls", None)
        r.pop("edges", None)
        last[(r["method"], r["run_id"], r["value"])] = r
    df = pd.DataFrame(list(last.values()))
    for c in KEEP:
        if c not in df:
            df[c] = None
    return df


def folds(seeds, k: int = 5):
    seeds = sorted(seeds)
    size = len(seeds) // k
    return [seeds[i * size:(i + 1) * size] for i in range(k)]


def _choose(F: pd.DataFrame, S: pd.DataFrame, cols, default: float) -> float:
    f, s = F[cols].mean(axis=1), S[cols].mean(axis=1)
    cand = f.index[f >= f.max() - 1e-9]
    sb = s[cand].min()
    cand = [v for v in cand if s[v] <= sb + 1e-9]
    return min(cand, key=lambda v: (abs(math.log(v / default)), v))


def nested_cv(df: pd.DataFrame):
    held, sel = [], []
    for (m, ds, n), sub in df.groupby(["method", "dataset", "n"]):
        seeds = sorted(sub.seed.unique())
        if m not in GRIDS:
            for _, r in sub.iterrows():
                held.append({**{k: r[k] for k in KEEP}, "fold": None})
            continue
        _, grid, default = GRIDS[m]
        F = sub.pivot_table(index="value", columns="seed", values="F1", aggfunc="first")
        S = sub.pivot_table(index="value", columns="seed", values="SHD", aggfunc="first")
        full = [v for v in F.index if F.loc[v].notna().sum() == 10 and v in grid]
        if len(seeds) != 10 or not full:
            print(f"skip {m} {ds}-{n}: {len(seeds)} seeds, {len(full)} complete values")
            continue
        F, S = F.loc[full, seeds], S.loc[full, seeds]
        by = {(r.seed, r.value): r for r in sub.itertuples()}
        for fi, test in enumerate(folds(seeds)):
            train = [s for s in seeds if s not in test]
            v = _choose(F, S, train, default)
            sel.append({"method": m, "dataset": ds, "n": n, "fold": fi, "value": v, "test": test,
                        "train_F1": F.loc[v, train].mean(), "n_values": len(full)})
            for s in test:
                r = by[(s, v)]
                held.append({**{k: getattr(r, k) for k in KEEP}, "fold": fi})
    return pd.DataFrame(held), pd.DataFrame(sel)


def main() -> None:
    import argparse
    from algs.baselines.chat import LLMS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default=LLM, choices=list(LLMS))
    out = out_dir(ap.parse_args().llm)
    df = load_runs(out / "runs.jsonl")
    held, sel = nested_cv(df)
    held.to_csv(out / "heldout.csv", index=False)
    sel.to_csv(out / "selected.csv", index=False)
    summary = (held.groupby(["dataset", "n", "method"]).agg(F1=("F1", "mean"), F1_sd=("F1", "std"), SHD=("SHD", "mean"),
                                                       t_compute=("t_compute", "median"), runs=("F1", "size"))
               .round(3))
    print(summary.to_string())


if __name__ == "__main__":
    main()
