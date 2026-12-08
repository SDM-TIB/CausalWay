"""PC, NOTEARS and DAG-GNN with a tunable parameter, as the comparison runs them.

The pipeline is fixed so that a run is a pure function of (data, parameter):

* ``preprocess``: non-numeric columns become the LabelEncoder codes of their string
  values; numeric columns are kept (missing values: median).
* PC: gCastle PC (stable, Fisher-z on the codes), then a Meek-rule pass (``meek_rules``).
  Parameter: alpha. It is *not* ``algs.discovery_alg``'s PC wrapper, whose output is the
  CPDAG; the comparison needs one fixed orientation rule for every method.
* NOTEARS: gCastle Notears (lambda1 = 0.1). Its raw weight matrix does not depend on
  w_threshold, so one fit serves every threshold: edges are |W_ij| > w_threshold.
* DAG-GNN: ``algs.dag_gnn`` (300 epochs, seed 42, CPU). One fit serves every threshold:
  edges are |A_ij| >= graph_threshold.
* NOTEARS / DAG-GNN graphs with cycles go through ``dagify_min_edge``: the cycle edge with
  the smallest |weight| is reversed if that lowers the number of cycles, else removed.

Known limitation, kept on purpose: Fisher-z and a linear model on label codes of
categorical data are misspecified. That is how these methods are commonly run on the
discrete benchmarks, and it is part of what the comparison shows.
"""

from __future__ import annotations

from copy import deepcopy

import networkx as nx
import numpy as np
import pandas as pd

__all__ = ["preprocess", "pc", "notears_weights", "daggnn_weights", "threshold_graph",
           "PC_DEFAULT", "NOTEARS_DEFAULT", "DAGGNN_DEFAULT"]

PC_DEFAULT, NOTEARS_DEFAULT, DAGGNN_DEFAULT = 0.05, 0.3, 0.3
DAGGNN_SEED = 42


def single_thread() -> None:
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:              # already set in this process
        pass


def preprocess(df: pd.DataFrame) -> np.ndarray:
    from sklearn.preprocessing import LabelEncoder
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            if out[col].isna().any():
                out[col] = out[col].fillna(out[col].median())
            continue
        data = out[col].copy()
        if data.isna().any():
            data = data.fillna("__NAN__")
        out[col] = LabelEncoder().fit_transform(data.astype(str))
    return out.values


def meek_rules(cpdag: np.ndarray) -> np.ndarray:
    """Meek rules 1-3 (at most 100 passes)."""
    n = cpdag.shape[0]
    dag = cpdag.copy()
    changed, iteration = True, 0
    while changed and iteration < 100:
        changed = False
        iteration += 1
        for i in range(n):
            for j in range(n):
                if dag[i, j] == 1 and dag[j, i] == 1:
                    for k in range(n):
                        if k != i and k != j:
                            if dag[k, i] == 1 and dag[i, k] == 0 and dag[k, j] == 0 and dag[j, k] == 0:
                                dag[j, i] = 0
                                changed = True
        for i in range(n):
            for j in range(n):
                if dag[i, j] == 1 and dag[j, i] == 1:
                    for k in range(n):
                        if k != i and k != j:
                            if dag[i, k] == 1 and dag[k, i] == 0 and dag[k, j] == 1 and dag[j, k] == 0:
                                dag[j, i] = 0
                                changed = True
        for i in range(n):
            for j in range(n):
                if dag[i, j] == 1 and dag[j, i] == 1:
                    for k in range(n):
                        for l in range(n):
                            if k != i and k != j and l != i and l != j and k != l:
                                if (dag[i, k] == 1 and dag[k, i] == 1 and dag[k, j] == 1 and dag[j, k] == 0
                                        and dag[i, l] == 1 and dag[l, i] == 1 and dag[l, j] == 1 and dag[j, l] == 0
                                        and dag[k, l] == 0 and dag[l, k] == 0):
                                    dag[j, i] = 0
                                    changed = True
    return dag


def dagify_min_edge(g: nx.DiGraph) -> nx.DiGraph:
    g = deepcopy(g)
    ncycles = len(list(nx.simple_cycles(g)))
    while not nx.is_directed_acyclic_graph(g):
        try:
            cycle = next(nx.simple_cycles(g))
        except StopIteration:
            break
        edges = [(cycle[-1], cycle[0])]
        scores = [g[cycle[-1]][cycle[0]]["weight"]]
        for i, j in zip(cycle[:-1], cycle[1:]):
            edges.append((i, j))
            scores.append(g[i][j]["weight"])
        abs_scores = [abs(s) for s in scores]
        min_idx = abs_scores.index(min(abs_scores))
        i, j = edges[min_idx]
        min_weight = scores[min_idx]
        gc = deepcopy(g)
        gc.remove_edge(i, j)
        if not gc.has_edge(j, i):
            gc.add_edge(j, i, weight=min_weight)
            ngc = len(list(nx.simple_cycles(gc)))
            if ngc < ncycles:
                g.add_edge(j, i, weight=min_weight)
                g.remove_edge(i, j)
                ncycles = ngc
            else:
                g.remove_edge(i, j)
                ncycles = len(list(nx.simple_cycles(g)))
        else:
            g.remove_edge(i, j)
            ncycles = len(list(nx.simple_cycles(g)))
    return g


def threshold_graph(W: np.ndarray, thr: float, kind: str) -> np.ndarray:
    """Binary DAG of a raw weight matrix. kind "notears": |W| > thr; "daggnn": |A| >= thr."""
    A = (np.abs(W) > thr) if kind == "notears" else (np.abs(W) >= thr)
    A = A.astype(int)
    G = nx.DiGraph()
    n = A.shape[0]
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if A[i, j] == 1:
                G.add_edge(i, j, weight=W[i, j])
    if not nx.is_directed_acyclic_graph(G):
        G = dagify_min_edge(G)
        A = np.zeros((n, n), dtype=int)
        for i, j in G.edges():
            A[i, j] = 1
    return A


def pc(df: pd.DataFrame, alpha: float = PC_DEFAULT) -> np.ndarray:
    from castle.algorithms import PC as CastlePC
    m = CastlePC(alpha=alpha, variant="stable")
    m.learn(preprocess(df))
    cpdag = m.causal_matrix.values if hasattr(m.causal_matrix, "values") else m.causal_matrix
    return np.asarray(meek_rules(np.asarray(cpdag))).astype(int)


def notears_weights(df: pd.DataFrame) -> np.ndarray:
    from castle.algorithms import Notears
    m = Notears(w_threshold=NOTEARS_DEFAULT)
    m.learn(preprocess(df).astype(np.float64))
    W = m.weight_causal_matrix
    return np.asarray(W.values if hasattr(W, "values") else W, dtype=float)


def daggnn_weights(df: pd.DataFrame, seed: int = DAGGNN_SEED) -> np.ndarray:
    from algs.dag_gnn import DAG_GNN
    single_thread()
    m = DAG_GNN(graph_threshold=DAGGNN_DEFAULT, device_type="cpu", seed=seed)
    m.learn(preprocess(df).astype(np.float64))
    return np.asarray(m.weight_causal_matrix, dtype=float)
