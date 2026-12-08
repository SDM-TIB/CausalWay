"""Flat tables as knowledge graphs — the G11 tabular ingest, done as a lift.

A CSV has no classes and no relations, and the obvious way to support one is a
second path: skip the schema, hand the frame straight to discovery. That path
was rejected. Every module after the first is written against an
`OntologySchema` and a materialisation with provenance — the ontology canvas,
curation, the `(D_p, p, R_p)` node identity, the RDF exports, the
counterfactual unit picker that names *entities* — and a table that bypassed
them would need its own version of each, or would quietly lose them.

So the table is **lifted into a knowledge graph** instead, and nothing
downstream ever learns it started as a CSV:

* one class, `Study Object` — every row is a study object;
* one `owl:DatatypeProperty` per column, with that class as its domain;
* one individual per row, carrying the row's cells as literals.

The T-Box is a star (one class, every column a satellite), which is exactly
what the ontology canvas draws, and materialising the single-class component
reproduces the table row for row.

**What a lift cannot give you.** With one class, every candidate edge is
intra-class (`ε`), so Assumption 1 allows every pair and the topological
constraint constrains nothing. Discovery on a CSV is ordinary discovery; the
UI says so rather than letting the constraint panel imply otherwise.

**Decisions, all made here so the route stays a dispatch:**

* *The row's name.* The first column whose values are text and all different
  becomes the entity IRI (`Sample` in VSC); failing that, an all-different
  integer column named like an index (`index`, `id`, `row_id`, an unnamed
  pandas index). Neither is a variable — a value unique to every row predicts
  nothing. Other row-counter columns are not lifted at all; other all-different
  text columns are lifted but start excluded, so the user can see and override
  that. With no such column the rows are numbered.
* *Numeric or categorical.* A column of whole numbers with at most
  `MAX_CODE_LEVELS` distinct values is a code (0/1 flags, 1–5 scores) and is
  lifted as text, so it is categorical everywhere downstream. Other integers
  are `xsd:integer`, other numbers `xsd:double` (never `xsd:decimal`: rdflib
  hands decimals back as `Decimal`, which pandas keeps as `object` and every
  numeric check then misses). Everything else is `xsd:string`.
* *Missing values.* Only an empty cell is missing — `NA` or `None` in a
  categorical column may be a real level, and guessing otherwise would delete
  data. A missing cell produces no triple, so materialise drops the row; the
  count is reported so the drop is never silent.
* *IRIs.* Minted under a namespace derived from the CSV's sha256, not its file
  name: re-attaching the same table under another name must produce the same
  entities, or a bundle's entity-level counterfactuals would point at rows that
  no longer exist.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass, field
from urllib.parse import quote

import pandas as pd
from rdflib import Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

__all__ = ["LiftReport", "TabularError", "lift_csv", "MAX_CODE_LEVELS", "CLASS_LABEL"]

CLASS_LABEL = "Study Object"
CLASS_LOCAL = "StudyObject"
MAX_CODE_LEVELS = 10
#: Above this many cells the lift still runs, but rdflib parsing and the SPARQL
#: join both slow down noticeably, and the user is told before waiting on it.
LARGE_TABLE_CELLS = 1_000_000

_INDEX_NAMES = {"index", "id", "row", "row_id", "rowid", "unnamed: 0", ""}
_INT_RE = re.compile(r"^[+-]?\d+$")


class TabularError(ValueError):
    """The upload is not a usable flat table. The message is shown verbatim."""


@dataclass
class LiftReport:
    rows: int
    columns: int
    id_column: str | None
    kinds: dict[str, str] = field(default_factory=dict)  # column -> numeric | categorical
    not_lifted: list[str] = field(default_factory=list)
    start_excluded: list[str] = field(default_factory=list)  # column names
    missing_cells: int = 0
    rows_with_missing: int = 0
    warning: str | None = None
    prop_iris: dict[str, str] = field(default_factory=dict)  # column -> property IRI

    def to_dict(self) -> dict:
        return {
            "class_label": CLASS_LABEL, "rows": self.rows, "columns": self.columns,
            "id_column": self.id_column, "kinds": self.kinds,
            "not_lifted": self.not_lifted, "start_excluded": self.start_excluded,
            "missing_cells": self.missing_cells,
            "rows_with_missing": self.rows_with_missing, "warning": self.warning,
        }


def _label(col: str) -> str:
    """`FastingGlucose` → `Fasting Glucose`, `blood_pressure` → `Blood pressure`."""
    s = re.sub(r"[_\-.]+", " ", col.strip())
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return (s[:1].upper() + s[1:]) if s else col


def _local(col: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", col.strip()) or "column"
    if base[0].isdigit():
        base = "c_" + base
    name, i = base, 2
    while name in taken or name == CLASS_LOCAL:
        name, i = f"{base}_{i}", i + 1
    taken.add(name)
    return name


def _classify(s: pd.Series) -> tuple[str, pd.Series]:
    """Return (kind, cleaned values) for one column of strings (NaN = missing)."""
    v = s.dropna()
    if v.empty:
        return "empty", s
    num = pd.to_numeric(v, errors="coerce")
    if num.notna().all():
        integral = bool(((num % 1) == 0).all())
        if integral and num.nunique() <= MAX_CODE_LEVELS:
            return "code", s.map(lambda x: x if pd.isna(x) else str(int(float(x))))
        if integral and v.map(lambda x: bool(_INT_RE.match(x))).all():
            return "integer", s
        return "double", s
    return "text", s


def _read(data: bytes) -> pd.DataFrame:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    # The delimiter is sniffed once and the header read with it *before* pandas
    # sees the file: pandas silently renames a repeated header `a` to `a.1`,
    # which would turn an ambiguous table into two plausible-looking variables.
    sample = text[:65536]
    try:
        sep = csv.Sniffer().sniff(sample.splitlines()[0] if sample else "", delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    try:
        header = [h.strip() for h in next(csv.reader(io.StringIO(sample), delimiter=sep))]
    except StopIteration:
        raise TabularError("the file is empty") from None
    dup = sorted({h for h in header if header.count(h) > 1})
    if dup:
        raise TabularError(f"duplicate column names: {', '.join(repr(d) for d in dup)}")
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                         na_values=[""], sep=sep)
    except Exception as exc:  # noqa: BLE001 — pandas' own message is the useful one
        raise TabularError(f"not a readable CSV table ({exc})") from exc
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise TabularError("the table has no rows or no columns")
    for c in df.columns:
        df[c] = df[c].map(lambda x: x.strip() if isinstance(x, str) else x)
        df[c] = df[c].replace("", pd.NA)
    return df


def _pick_id(df: pd.DataFrame, kinds: dict[str, str]) -> tuple[str | None, list[str], list[str]]:
    """(id column, row-counter columns not lifted, extra unique text columns)."""
    n = len(df)
    unique = [c for c in df.columns if df[c].notna().all() and df[c].nunique() == n and n > 1]
    text_ids = [c for c in unique if kinds[c] == "text"]
    counters = [c for c in unique
                if kinds[c] in ("integer", "code") and c.lower() in _INDEX_NAMES]
    if text_ids:
        return text_ids[0], counters, text_ids[1:]
    if counters:
        return counters[0], counters[1:], []
    return None, [], []


def lift_csv(data: bytes) -> tuple[str, LiftReport]:
    """Lift a CSV into N-Triples. Returns (ntriples text, report)."""
    df = _read(data)
    digest = hashlib.sha256(data).hexdigest()
    ns = f"http://causalway.example.org/table/{digest[:12]}/"
    cls = URIRef(ns + CLASS_LOCAL)

    kinds_raw: dict[str, str] = {}
    cleaned: dict[str, pd.Series] = {}
    for c in df.columns:
        kinds_raw[c], cleaned[c] = _classify(df[c])

    id_col, counters, extra_ids = _pick_id(df, kinds_raw)
    empty = [c for c, k in kinds_raw.items() if k == "empty"]
    not_lifted = [c for c in df.columns if c in counters or c in empty]
    variables = [c for c in df.columns if c != id_col and c not in not_lifted]
    if not variables:
        raise TabularError("no column is left to use as a variable")

    report = LiftReport(rows=len(df), columns=len(variables), id_column=id_col,
                        not_lifted=not_lifted, start_excluded=list(extra_ids))
    lines: list[str] = []
    add = lambda s, p, o: lines.append(f"{s.n3()} {p.n3()} {o.n3()} .")  # noqa: E731

    add(cls, RDF.type, OWL.Class)
    add(cls, RDFS.label, Literal(CLASS_LABEL))
    add(cls, RDFS.comment, Literal("One row of an uploaded flat table."))

    taken: set[str] = set()
    props: dict[str, tuple[URIRef, URIRef | None]] = {}
    for c in variables:
        p = URIRef(ns + _local(c, taken))
        k = kinds_raw[c]
        dt = {"integer": XSD.integer, "double": XSD.double}.get(k, XSD.string)
        props[c] = (p, dt if k in ("integer", "double") else None)
        report.kinds[c] = "numeric" if k in ("integer", "double") else "categorical"
        report.prop_iris[c] = str(p)
        add(p, RDF.type, OWL.DatatypeProperty)
        add(p, RDFS.domain, cls)
        add(p, RDFS.range, dt)
        add(p, RDFS.label, Literal(_label(c)))
        add(p, RDFS.comment, Literal(f"Column '{c}' of the uploaded table."))

    missing = df[variables].isna()
    report.missing_cells = int(missing.to_numpy().sum())
    report.rows_with_missing = int(missing.any(axis=1).sum())
    if len(df) * len(variables) > LARGE_TABLE_CELLS:
        report.warning = (
            f"{len(df):,} rows × {len(variables)} columns is a large table for an "
            "in-memory graph: parsing and materialising it will take a while.")

    ids = df[id_col] if id_col else pd.Series(range(len(df)), index=df.index).astype(str)
    for i, (_, row_id) in enumerate(ids.items()):
        e = URIRef(ns + "row/" + quote(str(row_id), safe=""))
        add(e, RDF.type, cls)
        if id_col:
            add(e, RDFS.label, Literal(str(row_id)))
        for c in variables:
            val = cleaned[c].iat[i]
            if pd.isna(val):
                continue
            p, dt = props[c]
            if dt is XSD.double:
                o = Literal(float(val), datatype=XSD.double)
            elif dt is XSD.integer:
                o = Literal(int(val), datatype=XSD.integer)
            else:
                o = Literal(str(val))
            add(e, p, o)
    return "\n".join(lines) + "\n", report
