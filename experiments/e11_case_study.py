"""E11 — Case study on a real KG: do teaching hospitals lower ICU mortality?

E8 runs CausalWay on the eICU demo KG with every attribute and measures what
needs no true graph. This experiment instead follows the question a clinical
researcher would bring to that KG, step by step, as the paper's case study.

1. A data query at the unit of the question. Mortality is a fact about an ICU
   stay, so the analysis takes the hospital and stay attributes only: one data
   point per stay. (E8's all-attribute query also joins diagnoses, so it
   repeats each stay once per diagnosis and drops the stays without one.)
2. Discovery on that query: GES without and with Assumption 1, and the
   entity-level check. The learned edges are recorded, not only counted.
3. A curated graph, FIXED BEFORE ANY ANSWER WAS COMPUTED (2026-12-11, approved
   by the user before the run): the edges GES learns, oriented from hospital to
   stay and region -> bed count -> teaching, minus teaching--gender (no causal
   reading in either direction: it reflects which patients a hospital
   receives); plus teaching -> mortality, the hypothesis, and bed count,
   region and gender -> mortality, so that region and bed count are adjusted
   for as confounders. ``LEARNED`` is the skeleton the graph was written
   against; the run stops if GES learns another one, rather than silently
   answering on a graph nobody approved. Two more drawn edges, age -> mortality
   and admission source -> mortality, carry the positive controls below. The
   mortality mechanism is logistic regression on standardised inputs (see
   ``standardised_death_mechanism``); fitted vs observed mortality per arm is
   recorded for both it and gcm.auto's default.
4. Answers for three hypotheses, all fixed before any answer was computed and
   all reported: H2, the researcher's question, teaching vs non-teaching
   hospital; H1a, age upper vs lower quartile, and H1b, admission from the
   operating room vs the emergency department, both positive controls known
   from the clinical literature. Q1: P(death | x); Q2: P(death | do(x)); and
   their differences (Q1 is not asked for one exact age). 95% percentile intervals
   come from a bootstrap that resamples *hospitals* -- the independent units,
   since the stays of one hospital share its attributes -- and refits the
   mechanisms (their classes stay those chosen on the full data). Q3: the
   counterfactual "had this patient's hospital been a teaching hospital" for
   one stay, chosen by rule: the first stay, by IRI, that ended in death at a
   non-teaching hospital.
5. Checks: DoWhy's graph falsification test (local Markov conditions of the
   curated graph vs graphs with permuted nodes); then graph, model, the queries
   and their answers exported as cw: RDF, SHACL, and the paper's listing query
   over the export merged into the KG.

Caveats, also stated in the paper: the curated edges are assumptions; no
unmeasured confounder is assumed; the demo holds 2,520 of eICU's stays; the
answers are not clinical advice.

    python experiments/e11_case_study.py [--boot 1000] [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import OUT_DIR, owners, quiet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(OUT_DIR, "e11_case_study.json")
SEED = 7
N_SAMPLES = 50_000          # Monte Carlo draws per interventional answer
N_COND = 100_000            # likelihood-weighting draws per conditional answer
N_PERMUTATIONS = 50         # permuted graphs in the falsification test

TEACHING, REGION, BEDS = "Hospital.teaching", "Hospital.region", "Hospital.bedsCategory"
GENDER, ETHNICITY, UNIT = "ICUStay.gender", "ICUStay.ethnicity", "ICUStay.unitType"
AGE, ADMIT = "ICUStay.age", "ICUStay.admitSource"
DEATH, DIED = "ICUStay.dischargeStatus", "Expired"

LEARNED = {frozenset(p) for p in [
    (BEDS, REGION), (BEDS, TEACHING), (BEDS, UNIT), (REGION, TEACHING),
    (REGION, ETHNICITY), (REGION, GENDER), (TEACHING, GENDER)]}
KEPT = [(REGION, BEDS), (REGION, TEACHING), (BEDS, TEACHING), (BEDS, UNIT),
        (REGION, ETHNICITY), (REGION, GENDER)]
DROPPED = [(TEACHING, GENDER)]
DRAWN = [(TEACHING, DEATH), (BEDS, DEATH), (REGION, DEATH), (GENDER, DEATH),
         (AGE, DEATH), (ADMIT, DEATH)]
# Hypotheses and contrasts, fixed with the user before any answer was computed;
# all three are reported whatever they show. H2 is the researcher's question,
# H1a/H1b are positive controls known from the clinical literature.
ADMIT_A, ADMIT_B = "Operating Room", "Emergency Department"


def stay_level(kg: str):
    """Discovery context of the stay-level data query, and the curation that defines it."""
    from causalway.bgp import materialize
    from causalway.constraints import EdgeConstraint
    from causalway.encoding import drop_constant_columns, to_discrete_frame, to_numeric_frame
    from causalway.nodes import build_nodes
    from causalway.ontology import OntologySchema
    from runners.run_kg_discovery import DiscoveryContext

    schema = OntologySchema.from_file(kg)
    nodes = build_nodes(schema, include_object_properties=True)
    objects = {n.name for n in nodes if n.kind == "object"}
    diagnosis = {n.name for n in nodes if n.name.startswith("Diagnosis.")}
    excluded = objects | diagnosis
    excluded_joins = objects & diagnosis
    constraint = EdgeConstraint.from_schema(schema, nodes, relation_direction="both",
                                            allow_epsilon=True, max_hops=1)
    mat = materialize(schema, nodes, excluded=excluded, excluded_joins=excluded_joins,
                      include_object_properties=True)
    if isinstance(mat, list):
        raise ValueError("the stay-level data query split into several components")
    data_names = [n.name for n in nodes if n.name not in excluded]
    df, dropped = drop_constant_columns(mat.df.reindex(columns=data_names), verbose=False)
    keep = [i for i, n in enumerate(nodes) if n.name in df.columns]
    ctx = DiscoveryContext(
        schema=schema, nodes=nodes, constraint=constraint, mat=mat,
        nodes_kept=[nodes[i] for i in keep], constraint_kept=constraint.subset(keep),
        discrete_df=to_discrete_frame(df), continuous_df=to_numeric_frame(df),
        dropped_columns=dropped, source=kg,
    )
    return ctx, excluded, excluded_joins


def skeleton(adj, names) -> set:
    return {frozenset((names[i], names[j])) for i in range(len(names)) for j in range(i + 1, len(names))
            if adj[i, j] or adj[j, i]}


def pairs(s: set) -> list:
    return sorted(sorted(p) for p in s)


# ---------------------------------------------------------------- bootstrap --
# Set in the parent before the pool forks; workers only read them.
_MODEL = None
_ROWS = None
_LEVELS = None


def _answers(model, levels: dict, seed: int) -> dict:
    """P(death) for every arm of the three fixed contrasts; Q1 = conditional, Q2 = do()."""
    import numpy as np

    np.random.seed(seed)
    p = lambda a: float(a.distribution.get(DIED, 0.0))  # noqa: E731
    out = {}
    for h, node, arms, with_q1 in (
            ("h2_teaching", TEACHING, levels["teaching"], True),
            ("h1b_admit", ADMIT, levels["admit"], True),
            ("h1a_age", AGE, levels["age"], False)):   # conditioning on one exact age is not asked
        for arm, value in zip(("a", "b"), arms):
            if with_q1:
                out[f"{h}_q1_{arm}"] = p(model.condition(DEATH, {node: value}, num_samples=N_COND))
            out[f"{h}_q2_{arm}"] = p(model.intervene({node: value}, target=DEATH, num_samples=N_SAMPLES))
        for q in (("q1", "q2") if with_q1 else ("q2",)):
            out[f"{h}_{q}_difference"] = out[f"{h}_{q}_a"] - out[f"{h}_{q}_b"]
    return out


def standardised_death_mechanism(model) -> None:
    """Replace the mortality mechanism with logistic regression on standardised inputs.

    gcm.auto assigns a LogisticRegression on *unscaled* inputs; its L2 penalty then
    shrinks the effects of small categorical groups while the unscaled age is fit
    well (on this KG it put operating-room admissions at 7.5% mortality against an
    observed 3.9%; more iterations change nothing). Standardising the inputs is the
    usual preprocessing for a penalised regression; it was chosen before any answer
    was computed and is not tuned. Only this node changes; the class stays
    invertible (Gumbel-max) so that Q3 can be answered.
    """
    from dowhy import gcm
    from dowhy.gcm.fitting_sampling import fit_causal_model_of_target
    from dowhy.gcm.ml.classification import SklearnClassificationModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from causalway.mechanisms import InvertibleClassifierFCM
    from causalway.model import _node_seeds

    fcm = gcm.ClassifierFCM(SklearnClassificationModel(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))))
    seed = _node_seeds(list(model.spec.columns), SEED)[DEATH]
    model.scm.set_causal_mechanism(DEATH, InvertibleClassifierFCM.from_classifier_fcm(fcm, random_state=seed))
    fit_causal_model_of_target(model.scm, DEATH, model.spec.data)


def calibration(model, levels: dict) -> dict:
    """Observed vs fitted mean P(death) in each arm's data points (a fit check, no do())."""
    import numpy as np

    data = model.spec.data
    mech = model.scm.causal_mechanism(DEATH)
    parents = list(model.scm.graph.predecessors(DEATH))
    proba = mech.estimate_probabilities(data[parents].to_numpy())
    k = list(mech.get_class_names(np.arange(proba.shape[1]))).index(DIED)
    died = data[DEATH].astype(str).to_numpy() == DIED
    age = data[AGE].astype(float).to_numpy()
    groups = {f"teaching={v}": data[TEACHING].astype(str).to_numpy() == v for v in levels["teaching"]}
    groups.update({f"admitSource={v}": data[ADMIT].astype(str).to_numpy() == v for v in levels["admit"]})
    groups[f"age<={levels['age'][1]}"] = age <= levels["age"][1]
    groups[f"age>={levels['age'][0]}"] = age >= levels["age"][0]
    return {g: {"n": int(m.sum()), "observed": float(died[m].mean()), "fitted": float(proba[m, k].mean())}
            for g, m in groups.items()}


def _replicate(b: int) -> dict:
    import copy
    import dataclasses

    import numpy as np
    from dowhy import gcm

    from causalway.model import CausalModel

    rng = np.random.default_rng(SEED * 100_003 + b)
    hospitals = sorted(_ROWS)
    picked = rng.choice(len(hospitals), size=len(hospitals), replace=True)
    rows = np.concatenate([_ROWS[hospitals[k]] for k in picked])
    data = _MODEL.spec.data.iloc[rows].reset_index(drop=True)
    try:
        np.random.seed(SEED * 100_003 + b)
        scm = copy.deepcopy(_MODEL.scm)
        gcm.fit(scm, data)
        m = CausalModel(scm=scm, spec=dataclasses.replace(_MODEL.spec, data=data),
                        fit_summary=None, ordinal_maps=_MODEL.ordinal_maps, manifest=_MODEL.manifest)
        return {"b": b, **_answers(m, _LEVELS, seed=SEED * 100_003 + b)}
    except Exception as exc:  # a level missing from a resample, typically
        return {"b": b, "error": repr(exc)[:300]}


def bootstrap(model, rows_by_hospital: dict, levels: dict, n_boot: int, workers: int) -> list:
    import multiprocessing as mp

    global _MODEL, _ROWS, _LEVELS
    _MODEL, _ROWS, _LEVELS = model, rows_by_hospital, levels
    if workers <= 1:
        return [_replicate(b) for b in range(n_boot)]
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_replicate, range(n_boot), chunksize=1)


def jsonable(o):
    """Dict keys to str (DoWhy's falsification summary is keyed by an enum), numpy to Python."""
    import numpy as np

    if isinstance(o, dict):
        return {str(getattr(k, "value", k)): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def interval(values: list) -> list:
    import numpy as np

    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


# --------------------------------------------------------------------- main --
def measure(kg: str, n_boot: int, workers: int, n_permutations: int = N_PERMUTATIONS) -> dict:
    import numpy as np
    import rdflib
    from pyshacl import validate

    from algs.ges_prior.entity_check import entity_level_prune
    from algs.ges_prior.learn_bn import discover_structure
    from causalway.cf_export import CounterfactualWorld, worlds_to_rdf
    from causalway.entities import aggregate, rows_for_entity
    from causalway.model import CausalModel
    from causalway.queries import Condition, Intervention, Query
    from causalway.query_export import queries_to_rdf
    from causalway.result import OntologicalCausalGraph

    R, T = {}, {}

    # 1. data query at the unit of the question
    t = time.perf_counter()
    ctx, excluded, excluded_joins = stay_level(kg)
    T["data_query"] = time.perf_counter() - t
    names = list(ctx.constraint_kept.names)
    df = ctx.discrete_df.astype(str)
    owner_of, ids = owners(ctx)
    stay_var, hosp_var = owner_of[DEATH], owner_of[TEACHING]
    per_hospital = ids[hosp_var].value_counts()
    R["data_query"] = {
        "nodes": names, "data_points": int(len(df)),
        "stays": int(ids[stay_var].nunique()), "hospitals": int(ids[hosp_var].nunique()),
        "stays_per_hospital_mean": float(per_hospital.mean()),
        "pruning_rate": ctx.constraint_kept.stats()["pruning_rate"],
        "dropped_constant_columns": list(ctx.dropped_columns),
    }
    assert R["data_query"]["stays"] == R["data_query"]["data_points"], "one data point per stay"
    print(f"data query: {R['data_query']['data_points']} stays at {R['data_query']['hospitals']} "
          f"hospitals, {T['data_query']:.1f}s", flush=True)

    # observed mortality, straight from the data points (no model)
    teach_hosp = ids.loc[df[TEACHING].str.lower() == "true", hosp_var].nunique()
    R["observed"] = {
        level: {"stays": int((df[TEACHING] == level).sum()),
                "hospitals": int(ids.loc[df[TEACHING] == level, hosp_var].nunique()),
                "deaths": int(((df[TEACHING] == level) & (df[DEATH] == DIED)).sum())}
        for level in sorted(df[TEACHING].unique())}
    R["observed"]["teaching_hospitals"] = int(teach_hosp)

    # 2. discovery
    t = time.perf_counter()
    arms = {
        "GES unconstrained": np.asarray(discover_structure(ctx.discrete_df, algorithm="GES"), dtype=int),
        "GES": np.asarray(discover_structure(ctx.discrete_df, algorithm="GES",
                                             constraint=ctx.constraint_kept), dtype=int),
    }
    arms["GES + entity check"] = np.asarray(entity_level_prune(arms["GES"], df, owner_of, ids), dtype=int)
    T["discovery"] = time.perf_counter() - t
    skel = {arm: skeleton(a, names) for arm, a in arms.items()}
    R["discovery"] = {arm: pairs(s) for arm, s in skel.items()}
    R["discovery_edges_at_outcome"] = {arm: sum(DEATH in p for p in s) for arm, s in skel.items()}
    R["removed_by_entity_check"] = pairs(skel["GES"] - skel["GES + entity check"])
    for arm, s in skel.items():
        print(f"{arm}: {len(s)} edges, {R['discovery_edges_at_outcome'][arm]} at {DEATH}", flush=True)
    if skel["GES"] != LEARNED:
        raise SystemExit("GES learned a different skeleton than the one the curated graph was "
                         f"written against:\n  learned {pairs(skel['GES'])}\n  expected {pairs(LEARNED)}")

    # 3. the curated graph
    idx = {n: i for i, n in enumerate(names)}
    adj = np.zeros((len(names), len(names)), dtype=int)
    for a, b in KEPT + DRAWN:
        adj[idx[a], idx[b]] = 1
    ocg = OntologicalCausalGraph.from_discovery(
        adj, ctx.constraint_kept, method="GES", constrained=True, source=kg, curated=True,
        manual_edges={(idx[a], idx[b]) for a, b in DRAWN},
        params={"case_study": "curated from the stay-level GES graph"})
    R["curated"] = {"kept": KEPT, "dropped": DROPPED, "drawn": DRAWN}

    t = time.perf_counter()
    model = CausalModel.fit(ocg, kg, excluded=excluded, excluded_joins=excluded_joins,
                            random_state=SEED)
    T["fit"] = time.perf_counter() - t
    assert model.spec.data.shape[0] == len(df), "the fit must see the discovery's data points"
    teaching_levels = sorted(model.spec.data[TEACHING].astype(str).unique())
    true_level = next(v for v in teaching_levels if v.lower() == "true")
    false_level = next(v for v in teaching_levels if v.lower() == "false")
    q25, q75 = (int(round(x)) for x in np.percentile(model.spec.data[AGE].astype(float), [25, 75]))
    levels = {"teaching": (true_level, false_level), "admit": (ADMIT_A, ADMIT_B), "age": (q75, q25)}
    R["hypotheses"] = {
        "h2_teaching": {"node": TEACHING, "a": true_level, "b": false_level, "role": "the researcher's question"},
        "h1b_admit": {"node": ADMIT, "a": ADMIT_A, "b": ADMIT_B, "role": "positive control"},
        "h1a_age": {"node": AGE, "a": q75, "b": q25, "role": "positive control (upper vs lower quartile)"},
    }
    R["calibration_default_mechanism"] = calibration(model, levels)
    standardised_death_mechanism(model)
    R["calibration"] = calibration(model, levels)
    R["mechanisms"] = {c: type(model.scm.causal_mechanism(c)).__name__ for c in model.spec.columns}
    R["mechanisms"][DEATH] += " (LogisticRegression on standardised inputs)"
    print(f"calibration: {R['calibration']}", flush=True)

    # 4. answers on the full data, then the bootstrap
    t = time.perf_counter()
    R["answers"] = _answers(model, levels, seed=SEED)
    T["answers"] = time.perf_counter() - t
    print(f"answers: {R['answers']}", flush=True)

    # falsification: do the data reject the curated graph's local Markov conditions?
    from dowhy.gcm import falsify
    t = time.perf_counter()
    res = falsify.falsify_graph(model.scm.graph, model.spec.data, n_permutations=n_permutations,
                                n_jobs=workers, show_progress_bar=False)
    T["falsification"] = time.perf_counter() - t
    R["falsification"] = {"n_permutations": n_permutations, "report": str(res),
                          "falsifiable": getattr(res, "falsifiable", None),
                          "falsified": getattr(res, "falsified", None),
                          "summary": getattr(res, "summary", None)}
    print(f"falsification ({T['falsification']:.0f}s):\n{res}", flush=True)

    hosp_of_row = model.spec.mat.entity_ids[hosp_var].to_numpy()
    rows_by_hospital = {h: np.flatnonzero(hosp_of_row == h) for h in np.unique(hosp_of_row)}
    t = time.perf_counter()
    reps = bootstrap(model, rows_by_hospital, levels, n_boot, workers)
    T["bootstrap"] = time.perf_counter() - t
    ok = [r for r in reps if "error" not in r]
    R["bootstrap"] = {
        "replicates": n_boot, "succeeded": len(ok), "unit": "hospital",
        "errors": sorted({r["error"] for r in reps if "error" in r})[:5],
        "ci95": {k: interval([r[k] for r in ok]) for k in R["answers"]} if ok else {},
    }
    print(f"bootstrap: {len(ok)}/{n_boot} ok, {T['bootstrap']:.0f}s; ci95 {R['bootstrap']['ci95']}",
          flush=True)

    # Q3: one stay that ended in death at a non-teaching hospital
    data = model.spec.data.reset_index(drop=True)
    stays = model.spec.mat.entity_ids[stay_var].to_numpy()
    mask = (data[TEACHING].astype(str).to_numpy() == false_level) & (data[DEATH].astype(str).to_numpy() == DIED)
    entity = sorted(set(stays[mask]))[0]
    free = [c for c in model.spec.columns if c != TEACHING]
    t = time.perf_counter()
    cf = model.counterfactual({(None, TEACHING): true_level}, entity=entity, target=free, num_samples=1000)
    T["counterfactual"] = time.perf_counter() - t
    R["counterfactual"] = {"entity": entity, "intervention": {TEACHING: true_level}, "factual": DIED,
                           "p_death": float(cf[DEATH].distribution.get(DIED, 0.0)),
                           "predicted": str(cf[DEATH].predicted), "draws": 1000}

    # 5. export and checks
    graph = model.spec.ocg
    cols = list(model.spec.columns)
    rows = rows_for_entity(model.spec.mat, entity)
    factual = {c: aggregate(model.spec.data.loc[rows, c], model.spec.dtypes[c]) for c in cols}
    world = CounterfactualWorld(
        entity=entity, interventions={TEACHING: true_level},
        counterfactual={TEACHING: true_level, **{c: cf[c].predicted for c in free}},
        factual=factual, distribution={c: cf[c].distribution for c in free if cf[c].distribution})
    t = time.perf_counter()
    g = graph.to_rdf()
    model.to_rdf(graph=g)
    exported = []
    for lvl in (true_level, false_level):
        exported.append((Query(kind="conditional", conditions=[Condition(TEACHING, lvl)]),
                         {DEATH: model.condition(DEATH, {TEACHING: lvl})}))
        exported.append((Query(kind="interventional", interventions=[Intervention(TEACHING, lvl)]),
                         {DEATH: model.intervene({TEACHING: lvl}, target=DEATH, num_samples=N_SAMPLES)}))
    queries_to_rdf(exported, model, graph=g)
    worlds_to_rdf([world], model, graph=g)
    T["export"] = time.perf_counter() - t

    shapes = os.path.join(ROOT, "causalway", "shapes.ttl")
    t = time.perf_counter()
    conforms, results, _ = validate(g, shacl_graph=shapes)
    T["shacl"] = time.perf_counter() - t
    SH = rdflib.Namespace("http://www.w3.org/ns/shacl#")
    severities = [results.value(r, SH.resultSeverity)
                  for r in results.subjects(rdflib.RDF.type, SH.ValidationResult)]
    merged = rdflib.Graph().parse(kg)
    merged += g
    listing = """
        PREFIX cw: <https://w3id.org/causalway/>
        SELECT ?t ?tv ?node ?factual ?cf ?model WHERE {
          ?q a cw:CounterfactualQuery ; cw:aboutEntity <%s> ;
             cw:hasIntervention [ cw:onNode ?t ; cw:setValue ?tv ] .
          ?a cw:forQuery ?q ; cw:onNode ?node ; cw:evaluatedBy ?model ;
             cw:factualValue ?factual ; cw:predictedValue ?cf . }""" % entity
    R["export"] = {"triples": len(g), "shacl_violations": sum(s == SH.Violation for s in severities),
                   "shacl_warnings": sum(s == SH.Warning for s in severities),
                   "listing_query_rows": len(list(merged.query(listing)))}
    R["seconds"] = T
    R["seconds_excluding_bootstrap"] = sum(v for k, v in T.items() if k not in ("bootstrap", "falsification"))
    print(f"export: {R['export']}; path {R['seconds_excluding_bootstrap']:.0f}s", flush=True)
    return R


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 1)))
    args = ap.parse_args()
    os.environ["CW_EXPERIMENT_GCM"] = "1"
    quiet()
    from experiments.e8_real_kg import KG, build_kg, fetch

    if not os.path.exists(KG):          # E8 builds the KG; build it here if E8 has not run
        fetch()
        build_kg(KG)
    R = measure(KG, args.boot, args.workers, args.permutations)
    R["host"] = {"node": platform.node(), "machine": platform.machine(),
                 "processor": platform.processor(), "workers": args.workers,
                 "slurm_cpus": os.environ.get("SLURM_CPUS_ON_NODE")}
    R["dataset"] = {"name": "eICU Collaborative Research Database Demo", "version": "2.0.1",
                    "doi": "10.13026/4mxk-na84", "licence": "ODbL-1.0"}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(jsonable(R), f, indent=2, default=str)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
