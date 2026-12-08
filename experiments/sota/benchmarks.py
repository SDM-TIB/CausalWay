"""The benchmark instances of the comparison and their knowledge-graph grounding.

Three discrete Bayesian networks from pgmpy's repository, chosen by size before any
result was compared (8, 20 and 37 variables, so 28, 190 and 666 variable pairs), each at
a small and a large sample size, ten samples apiece (sampling seeds 0-9):

    asia  n = 250 / 1000      child  n = 500 / 2000      alarm  n = 1000 / 4000

and two continuous gene-regulatory benchmarks from BEELINE (curated models, simulated
single-cell expression, 2000 cells): GSD (19 genes) and HSC (11 genes), instances 1-10
(seed s is instance s + 1). Their reference networks are signed regulatory graphs; as in
the reference experiments a "-" edge A -| B is read as the directed edge B -> A, and
self-loops are dropped. The result has 2-cycles, so it is not a DAG and recall is capped
(GSD 0.77, HSC 0.80); every method is scored against it as it stands.

The ground truth is the network's own DAG. Every variable is linked to a Wikidata entity
where a clear match exists; ``data/<dataset>.json`` holds the dataset's domain, the
variable -> entity label map, and each entity's Wikidata triples (the evidence every LLM
method receives). Variables with no clear match (child 5, alarm 3) have no entity: they
are named X1, X2, ... in prompts and get no evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from algs.baselines.problem import Problem

__all__ = ["GROUPS", "BEELINE", "SEEDS", "Instance", "load", "evaluate"]

DATA_DIR = Path(__file__).parent / "data"
GROUPS: List[Tuple[str, int]] = [("asia", 250), ("asia", 1000), ("child", 500), ("child", 2000),
                                 ("alarm", 1000), ("alarm", 4000), ("GSD", 2000), ("HSC", 2000)]
BEELINE = {"GSD", "HSC"}
SEEDS = list(range(10))


@dataclass
class Instance:
    dataset: str
    n: int
    seed: int
    problem: Problem
    truth: np.ndarray            # true DAG, rows / columns in problem.variables order

    @property
    def run_id(self) -> str:
        return f"{self.dataset}-{self.n}-{self.seed}"


@lru_cache(maxsize=None)
def grounding(dataset: str) -> dict:
    return json.loads((DATA_DIR / f"{dataset}.json").read_text())


@lru_cache(maxsize=None)
def _model(dataset: str):
    from pgmpy.utils import get_example_model
    return get_example_model(dataset)


def _beeline(dataset: str, seed: int):
    """(expression DataFrame cells x genes, set of directed reference edges) of instance seed + 1."""
    import csv
    import gzip
    d = DATA_DIR / "beeline" / dataset / str(seed + 1)
    with gzip.open(d / "ExpressionData.csv.gz", "rt") as f:
        df = pd.read_csv(f, index_col=0).T
    df.index.name = None
    df = df.reset_index(drop=True)
    edges = set()
    with open(d / "refNetwork.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a, b, t = row["Gene1"].strip(), row["Gene2"].strip(), row["Type"].strip()
            if t not in ("+", "-"):
                raise ValueError(f"unknown edge type {t!r} in {d}")
            edges.add((a, b) if t == "+" else (b, a))
    return df, {(a, b) for a, b in edges if a != b}


def load(dataset: str, n: int, seed: int) -> Instance:
    """The instance of `seed`: `n` rows sampled from the network, or the BEELINE instance seed + 1."""
    g = grounding(dataset)
    if dataset in BEELINE:
        df, edges = _beeline(dataset, seed)
        V = list(df.columns)
        idx = {v: i for i, v in enumerate(V)}
        truth = np.zeros((len(V), len(V)), dtype=int)
        for u, w in edges:
            if u in idx and w in idx:
                truth[idx[u], idx[w]] = 1
        entities = {v: g["var2label"].get(v) or None for v in V}
        neighbors = {v: g["neighbor"].get(e, []) if e else [] for v, e in entities.items()}
        problem = Problem(name=dataset, domain=g["domain"], data=df, datatype="continuous",
                          entities=entities, neighbors=neighbors)
        return Instance(dataset, n, seed, problem, truth)
    model = _model(dataset)
    df = model.simulate(n_samples=n, seed=seed, show_progress=False)
    V = list(df.columns)
    entities = {v: g["var2label"].get(v) or None for v in V}
    neighbors = {v: g["neighbor"].get(e, []) if e else [] for v, e in entities.items()}
    problem = Problem(name=dataset, domain=g["domain"], data=df, datatype="discrete",
                      entities=entities, neighbors=neighbors)
    idx = {v: i for i, v in enumerate(V)}
    truth = np.zeros((len(V), len(V)), dtype=int)
    for u, w in model.edges():
        truth[idx[u], idx[w]] = 1
    return Instance(dataset, n, seed, problem, truth)


# ---------------------------------------------------------------------------------------------
# Metrics: directed edges. A reversed edge is a false positive *and* a false negative for F1,
# and one error for SHD.
# ---------------------------------------------------------------------------------------------
def shd(true: np.ndarray, est: np.ndarray) -> int:
    m1, m2 = true.copy(), est.copy()
    s1, s2 = m1 + m1.T, m2 + m2.T
    ds = s1 - s2
    ind = np.where(ds > 0)
    m1[ind] = 0
    out = len(ind[0]) / 2
    ind = np.where(ds < 0)
    m1[ind] = m2[ind]
    out += len(ind[0]) / 2
    d = np.abs(m1 - m2)
    out += np.sum((d + d.T) > 0) / 2
    return int(out)


def evaluate(true: np.ndarray, est: np.ndarray) -> Dict[str, float]:
    true, est = np.asarray(true, dtype=int), np.asarray(est, dtype=int)
    tp, n_est, n_true = int(np.sum(true * est)), int(est.sum()), int(true.sum())
    precision = (1.0 if n_true == 0 else 0.0) if n_est == 0 else tp / n_est
    recall = (1.0 if n_est == 0 else 0.0) if n_true == 0 else tp / n_true
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"SHD": shd(true, est), "Precision": precision, "Recall": recall, "F1": f1,
            "n_est_edges": n_est, "n_true_edges": n_true}
