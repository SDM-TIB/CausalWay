"""E10 — Real links, known truth: KGBench mechanisms on the eICU KG's entities.

E8 runs CausalWay on a real KG, where no true graph exists. KGBench has a true
graph but draws its links uniformly at random, so every entity of a generated
KG is repeated about equally often by the data query. Real fan-out is skewed:
in the eICU demo KG a stay holds from one to a few dozen distinct diagnoses
and a hospital 10 to 40 stays. Skew concentrates the replicated rows on a few
entities, and replicated rows are what the entity-level check is for.

E10 keeps the real skeleton and simulates the values. The eICU KG's entities
and links, exactly as E8 builds them (Diagnosis -ofStay-> ICUStay -atHospital->
Hospital, stays and hospitals without a diagnosis included), carry attributes
drawn from a KGBench mechanism on the same three-class chain, so the true graph
is known and every true edge satisfies Assumption 1. The control is the same
mechanism on *uniform* links with the same entity counts -- KGBench's own
design -- so the difference between the two arms is the effect of real fan-out
alone, nothing else.

Per KG (10 mechanisms x {real, uniform} links), as in E2: GES without the
constraint, with it pushed into the search, and with the entity-level check
after that; adjacency precision, recall and F1, and SHD to the true CPDAG.

    python experiments/e10_semisynthetic.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import OUT_DIR, adjacency_scores, context_from_ttl, owners, quiet, shd_cpdag

OUT = os.path.join(OUT_DIR, "e10_semisynthetic.jsonl")
N_ATTRS = 3
SEEDS = range(10)
PARENT_CLASS = [None, 0, 1]          # C0 Diagnosis (fact) -> C1 ICUStay -> C2 Hospital


def real_skeleton() -> tuple:
    """``(counts, link)`` of the eICU KG: one entity per row of E8's tables, links by id."""
    from experiments.e8_real_kg import fetch, tables

    fetch()
    hosp, stay, dx, _ = tables()
    h_index = {h: k for k, h in enumerate(hosp.hospitalid)}
    s_index = {s: k for k, s in enumerate(stay.patientunitstayid)}
    link = {1: dx.patientunitstayid.map(s_index).to_numpy(), 2: stay.hospitalid.map(h_index).to_numpy()}
    return [len(dx), len(stay), len(hosp)], link


def uniform_skeleton(counts: list, seed: int) -> tuple:
    """KGBench's links -- every entity drawn uniformly -- with the real KG's entity counts."""
    import numpy as np

    rng = np.random.default_rng(10_000 + seed)
    return counts, {1: rng.integers(0, counts[1], size=counts[0]),
                    2: rng.integers(0, counts[2], size=counts[1])}


def run_cell(seed: int, links: str, skeleton: tuple) -> list:
    quiet()
    import numpy as np
    from algs.ges_prior.entity_check import entity_level_prune
    from algs.ges_prior.learn_bn import discover_structure
    from experiments.kgbench import make_mechanism

    mech = make_mechanism(3, N_ATTRS, seed=9000 + seed, parent_class=PARENT_CLASS)
    sample = mech.sample(0, seed=seed, skeleton=skeleton)
    path = os.path.join(tempfile.mkdtemp(), "kg.ttl")
    sample.write_ttl(path)
    t = time.perf_counter()
    ctx, _ = context_from_ttl(path)
    join_s = time.perf_counter() - t
    names = list(ctx.constraint_kept.names)
    kept = sample.flat()[names].sort_values(names).reset_index(drop=True)
    joined = ctx.discrete_df.astype(str).sort_values(names).reset_index(drop=True)

    truth = mech.truth_adjacency(names)
    allowed = ctx.constraint_kept.allowed
    skel_allowed = allowed | allowed.T
    owner_of, ids = owners(ctx)
    fan = {}
    for c in (1, 2):
        owned = [n for n in names if n.startswith(f"C{c}.")]
        if owned:
            per = ids[owner_of[owned[0]]].value_counts()
            fan[f"rows_per_C{c}_mean"] = float(per.mean())
            fan[f"rows_per_C{c}_max"] = int(per.max())
            fan[f"rows_per_C{c}_cv"] = float(per.std(ddof=0) / per.mean())
    base = {"seed": seed, "links": links, "n_nodes": len(names), "n_rows": int(len(ctx.discrete_df)),
            "n_truth_edges": int(truth.sum()), "pruning_rate": ctx.constraint_kept.stats()["pruning_rate"],
            "join_seconds": join_s, "join_matches_generator": bool(kept.equals(joined)), **fan}

    def record(arm: str, adj, secs: float) -> dict:
        row = dict(base, arm=arm, seconds=secs, shd_cpdag=shd_cpdag(adj, truth),
                   n_forbidden=int(np.triu(((adj + adj.T) > 0) & ~skel_allowed, 1).sum()))
        row.update(adjacency_scores(adj, truth))
        return row

    t = time.perf_counter()
    free = np.asarray(discover_structure(ctx.discrete_df, algorithm="GES"), dtype=int)
    free_s = time.perf_counter() - t
    t = time.perf_counter()
    pushed = np.asarray(discover_structure(ctx.discrete_df, algorithm="GES",
                                           constraint=ctx.constraint_kept), dtype=int)
    pushed_s = time.perf_counter() - t
    t = time.perf_counter()
    checked = np.asarray(entity_level_prune(pushed, ctx.discrete_df.astype(str), owner_of, ids), dtype=int)
    checked_s = time.perf_counter() - t + pushed_s
    return [record("unconstrained", free, free_s), record("pushed-down", pushed, pushed_s),
            record("+ entity check", checked, checked_s)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {(r["seed"], r["links"]) for r in map(json.loads, f)}
    real = real_skeleton()
    cells = [(s, kind) for s in SEEDS for kind in ("real", "uniform") if (s, kind) not in done]
    print(f"{len(cells)} KGs to run, {len(done)} already in {OUT}", flush=True)

    from joblib import Parallel, delayed
    results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
        delayed(run_cell)(s, kind, real if kind == "real" else uniform_skeleton(real[0], s))
        for s, kind in cells)
    with open(OUT, "a") as f:
        for rows in results:
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"seed {rows[0]['seed']} {rows[0]['links']}: " + "  ".join(
                f"{r['arm']} F1={r['adj_f1']:.3f} SHD={r['shd_cpdag']}" for r in rows), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
