"""E8 — A real multi-class KG: the eICU Collaborative Research Database Demo.

Every other number in the evaluation comes from a generated KG, because only a
generated KG has a true causal graph. This experiment asks what generated KGs
cannot: does the path work on a real clinical KG, and do its KG-specific parts
matter there? Every measure is defined without a true graph:

* the data query: data points, entities, how often it repeats an ICU stay, and
  how many stays it drops because a fact of its pattern is missing (the
  open-world selection named in the paper's Limitations);
* Assumption 1: the share of ordered node pairs it forbids, and the edges the
  unconstrained learners propose between attributes the schema does not relate;
* the entity-level check: the edges it removes;
* the whole path: E5's pipeline (fit, the three query kinds, RDF export, SHACL)
  on this KG, intervening on whether a hospital is a teaching hospital -- the
  paper's Q2 on real data.

Data. eICU-CRD Demo v2.0.1 (Johnson, Pollard, Badawi and Raffa, PhysioNet 2021,
doi:10.13026/4mxk-na84), Open Database License v1.0, de-identified under the
HIPAA Safe Harbor provision. The KG is built here and not shipped: ``fetch``
downloads three tables and the licence once and refuses a file whose SHA-256
differs from the sums pinned below. Three classes -- Hospital, ICUStay (eICU's
``patient`` table has one row per unit stay) and Diagnosis -- are joined by
``atHospital`` and ``ofStay``. eICU re-records a diagnosis during a stay (two
thirds of its diagnosis records repeat an earlier diagnosis of the same stay),
so the KG keeps one Diagnosis per distinct diagnosis of a stay, with its last
record's priority and discharge flag. The skew that remains -- a stay holds
from one to a few dozen diagnoses -- is real; it is what the entity-level check
is for, and what KGBench's uniform links never produce. Attributes with many
gaps (admission weight, hospital admission source) are left out, because the
data query drops a data point that lacks any fact of its pattern; the stays
that drop out anyway are counted.

    python experiments/e8_real_kg.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import OUT_DIR, context_from_ttl, owners, quiet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "experiments", "data", "eicu-crd-demo-2.0.1")
KG = os.path.join(ROOT, "experiments", "data", "eicu_demo.ttl")
OUT = os.path.join(OUT_DIR, "e8_real_kg.json")
SOURCE = "https://physionet.org/files/eicu-crd-demo/2.0.1/"
SHA256 = {
    "LICENSE.txt": "bcdfcd4f31c790e30fb645dc36414907172405897adff329ad379eed85d12017",
    "hospital.csv.gz": "4ed356f9c4e7c8ce80e89241697e94b77f21c2f325cd6ad126794b1e92805ef4",
    "patient.csv.gz": "15e1eb52169828e3cfff3b67132a087298de4d0365bbb31bb294f6043bffd474",
    "diagnosis.csv.gz": "c99770c25fdeaee1eb34e490f982bd17459bc8902f951a2ae23adef65e7b1b52",
}
NS = "http://eicu.example.org/"
INTERVENED = "Hospital.teaching"

CLASSES = {
    "Hospital": "A hospital of the eICU telehealth programme.",
    "ICUStay": "One ICU unit stay of a patient.",
    "Diagnosis": "A diagnosis recorded during an ICU stay.",
}
# property: (domain, XSD range, label, comment)
DATA_PROPERTIES = {
    "bedsCategory": ("Hospital", "string", "bed count", "Bed-count category of the hospital."),
    "teaching": ("Hospital", "boolean", "teaching hospital", "Whether the hospital is a teaching hospital."),
    "region": ("Hospital", "string", "region", "US census region of the hospital."),
    "gender": ("ICUStay", "string", "gender", "Gender of the patient."),
    "age": ("ICUStay", "integer", "age", "Age of the patient in years; 90 stands for older than 89."),
    "ethnicity": ("ICUStay", "string", "ethnicity", "Ethnicity of the patient."),
    "unitType": ("ICUStay", "string", "ICU type", "Type of the intensive care unit."),
    "admitSource": ("ICUStay", "string", "ICU admission source", "Where the patient came from into the ICU."),
    "stayDays": ("ICUStay", "decimal", "ICU length of stay", "Days from ICU admission to ICU discharge."),
    "dischargeStatus": ("ICUStay", "string", "hospital discharge status",
                        "Whether the patient left the hospital alive or died there."),
    "category": ("Diagnosis", "string", "diagnosis category",
                 "Organ system of the diagnosis, the first level of the eICU diagnosis path."),
    "priority": ("Diagnosis", "string", "diagnosis priority", "Primary, major or other diagnosis of the stay."),
    "activeAtDischarge": ("Diagnosis", "boolean", "active at discharge",
                          "Whether the diagnosis was still active when the patient left the ICU."),
}
OBJECT_PROPERTIES = {
    "atHospital": ("ICUStay", "Hospital", "at hospital", "The hospital of the ICU stay."),
    "ofStay": ("Diagnosis", "ICUStay", "of stay", "The ICU stay in which the diagnosis was recorded."),
}


def fetch() -> None:
    """Download the three tables and the licence once; refuse a file whose SHA-256 differs."""
    os.makedirs(DATA, exist_ok=True)
    for name, want in SHA256.items():
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            req = urllib.request.Request(SOURCE + name, headers={"User-Agent": "causalway-experiments"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(path, "wb") as f:
                f.write(resp.read())
        with open(path, "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        if got != want:
            raise SystemExit(f"{path}: SHA-256 {got} is not the pinned {want}; delete the file and rerun")


def tables() -> tuple:
    """``(hospital, patient, diagnosis, n_diagnosis_records)`` as the KG uses them.

    One diagnosis per distinct diagnosis of a stay, its last record (see the
    module docstring); ``e10`` takes its skeleton from here, so both agree.
    """
    import pandas as pd

    hosp = pd.read_csv(os.path.join(DATA, "hospital.csv.gz"))
    stay = pd.read_csv(os.path.join(DATA, "patient.csv.gz"))
    records = pd.read_csv(os.path.join(DATA, "diagnosis.csv.gz"))
    dx = (records.sort_values(["patientunitstayid", "diagnosisoffset", "diagnosisid"])
                 .drop_duplicates(["patientunitstayid", "diagnosisstring"], keep="last"))
    return hosp, stay, dx, len(records)


def build_kg(path: str) -> dict:
    """The three eICU tables -> a three-class KG in Turtle; returns counts of what went in."""
    import pandas as pd
    from rdflib import OWL, RDF, RDFS, XSD, Graph, Literal, Namespace

    ex = Namespace(NS)
    hosp, stay, dx, n_records = tables()

    g = Graph()
    g.bind("eicu", ex)
    for c, comment in CLASSES.items():
        g.add((ex[c], RDF.type, OWL.Class))
        g.add((ex[c], RDFS.label, Literal(c)))
        g.add((ex[c], RDFS.comment, Literal(comment)))
    for kind, props, rng_of in ((OWL.DatatypeProperty, DATA_PROPERTIES, lambda r: XSD[r]),
                                (OWL.ObjectProperty, OBJECT_PROPERTIES, lambda r: ex[r])):
        for p, (dom, rng, label, comment) in props.items():
            g.add((ex[p], RDF.type, kind))
            g.add((ex[p], RDFS.domain, ex[dom]))
            g.add((ex[p], RDFS.range, rng_of(rng)))
            g.add((ex[p], RDFS.label, Literal(label)))
            g.add((ex[p], RDFS.comment, Literal(comment)))

    def put(subject, prop: str, value) -> None:
        """One fact, unless the source leaves it blank: the KG is open-world, so no triple."""
        if value is None or (not isinstance(value, str) and pd.isna(value)) or value == "":
            return
        g.add((subject, ex[prop], Literal(value, datatype=XSD[DATA_PROPERTIES[prop][1]])))

    def age(v):
        if not isinstance(v, str) and pd.isna(v):
            return None
        return 90 if str(v).strip() == "> 89" else int(float(v))

    for r in hosp.itertuples(index=False):
        h = ex[f"hospital/{r.hospitalid}"]
        g.add((h, RDF.type, ex.Hospital))
        put(h, "bedsCategory", r.numbedscategory)
        put(h, "teaching", None if pd.isna(r.teachingstatus) else str(r.teachingstatus) == "t")
        put(h, "region", r.region)
    for r in stay.itertuples(index=False):
        s = ex[f"stay/{r.patientunitstayid}"]
        g.add((s, RDF.type, ex.ICUStay))
        g.add((s, ex.atHospital, ex[f"hospital/{r.hospitalid}"]))
        put(s, "gender", r.gender)
        put(s, "age", age(r.age))
        put(s, "ethnicity", r.ethnicity)
        put(s, "unitType", r.unittype)
        put(s, "admitSource", r.unitadmitsource)
        put(s, "stayDays", round(float(r.unitdischargeoffset) / 1440.0, 3))
        put(s, "dischargeStatus", r.hospitaldischargestatus)
    for r in dx.itertuples(index=False):
        d = ex[f"diagnosis/{r.diagnosisid}"]
        g.add((d, RDF.type, ex.Diagnosis))
        g.add((d, ex.ofStay, ex[f"stay/{r.patientunitstayid}"]))
        put(d, "category", str(r.diagnosisstring).split("|")[0])
        put(d, "priority", r.diagnosispriority)
        put(d, "activeAtDischarge", bool(r.activeupondischarge))
    g.serialize(destination=path, format="turtle")

    per_stay = dx.groupby("patientunitstayid").size()
    return {
        "source_rows": {"hospital": len(hosp), "patient (ICU stays)": len(stay),
                        "diagnosis records": n_records},
        "diagnosis_records_repeating_a_diagnosis_of_the_stay": round(1 - len(dx) / n_records, 3),
        "kg_entities": {"Hospital": len(hosp), "ICUStay": len(stay), "Diagnosis": len(dx)},
        "kg_diagnoses_per_stay": {"mean": float(per_stay.mean()), "max": int(per_stay.max()),
                                  "stays_without_diagnosis": int(len(stay) - per_stay.size)},
        "kg_triples": len(g),
    }


def measure(stats: dict) -> dict:
    import numpy as np
    from algs.ges_prior.entity_check import entity_level_prune
    from algs.ges_prior.learn_bn import discover_structure
    from experiments.e5_efficiency import clinic_pipeline, stages
    from runners.run_kg_discovery import run_algorithm

    R = dict(stats)
    t = time.perf_counter()
    ctx, _ = context_from_ttl(KG)
    R["data_query_seconds"] = time.perf_counter() - t
    names = list(ctx.constraint_kept.names)
    assert list(ctx.discrete_df.columns) == names
    df = ctx.discrete_df.astype(str)
    owner_of, ids = owners(ctx)
    assert len(ids) == len(df)
    var = {cls: owner_of[next(n for n in names if n.startswith(cls + "."))] for cls in CLASSES}
    per_stay = ids[var["ICUStay"]].value_counts()
    R.update({
        "nodes": len(names), "data_points": int(len(df)),
        "entities_in_data": {cls: int(ids[v].nunique()) for cls, v in var.items()},
        "data_points_per_stay": {"mean": float(per_stay.mean()), "median": float(per_stay.median()),
                                 "max": int(per_stay.max())},
        "data_points_per_hospital_mean": float(ids[var["Hospital"]].value_counts().mean()),
        "dropped_constant_columns": list(ctx.dropped_columns),
        "pruning_rate": ctx.constraint_kept.stats()["pruning_rate"],
    })
    R["stays_dropped"] = R["kg_entities"]["ICUStay"] - R["entities_in_data"]["ICUStay"]
    print(f"data query: {R['data_points']} data points, {R['entities_in_data']}, "
          f"{R['data_query_seconds']:.1f}s", flush=True)

    allowed = ctx.constraint_kept.allowed
    skel_allowed = allowed | allowed.T
    index = {n: i for i, n in enumerate(names)}

    def skeleton(adj) -> set:
        return {(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))
                if adj[i, j] or adj[j, i]}

    arms, adjs = {}, {}

    def run(arm: str, fn) -> None:
        t0 = time.perf_counter()
        adj = np.asarray(fn(), dtype=int)
        adjs[arm] = adj
        arms[arm] = {"seconds": time.perf_counter() - t0, "edges": len(skeleton(adj)),
                     "forbidden_edges": sorted(p for p in skeleton(adj)
                                               if not skel_allowed[index[p[0]], index[p[1]]])}
        print(f"{arm}: {arms[arm]['edges']} edges, {len(arms[arm]['forbidden_edges'])} forbidden, "
              f"{arms[arm]['seconds']:.1f}s", flush=True)

    run("GES unconstrained", lambda: discover_structure(ctx.discrete_df, algorithm="GES"))
    run("GES", lambda: discover_structure(ctx.discrete_df, algorithm="GES", constraint=ctx.constraint_kept))
    run("GES + entity check", lambda: entity_level_prune(adjs["GES"], df, owner_of, ids))
    run("PC unconstrained", lambda: run_algorithm("PC", ctx, constrained=False))
    run("PC", lambda: run_algorithm("PC", ctx, constrained=True))
    R["arms"] = arms
    R["removed_by_entity_check"] = sorted(skeleton(adjs["GES"]) - skeleton(adjs["GES + entity check"]))

    R["stages"] = stages(KG)
    R["path"] = clinic_pipeline(KG, parent=INTERVENED, entity_var=var["ICUStay"])
    s, p = R["stages"], R["path"]
    R["whole_path_seconds"] = (s["schema_seconds"] + s["constraint_seconds"] + s["join_seconds"]
                               + p["discovery_seconds"] + p["fit_seconds"] + p["observational_seconds"]
                               + p["interventional_seconds"] + p["counterfactual_seconds"]
                               + p["export_seconds"] + p["shacl_seconds"])
    print(f"whole path: {R['whole_path_seconds']:.1f}s (fit {p['fit_seconds']:.1f}s), SHACL: "
          f"{p['shacl_violations']} violations, {p['shacl_warnings']} warnings", flush=True)
    return R


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    os.environ["CW_EXPERIMENT_GCM"] = "1"
    quiet()
    fetch()
    t = time.perf_counter()
    stats = build_kg(KG)
    stats["build_seconds"] = time.perf_counter() - t
    print(f"KG: {stats['kg_triples']} triples, {stats['kg_entities']}", flush=True)
    R = measure(stats)
    R["dataset"] = {"name": "eICU Collaborative Research Database Demo", "version": "2.0.1",
                    "doi": "10.13026/4mxk-na84", "licence": "ODbL-1.0"}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(R, f, indent=2, default=str)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
