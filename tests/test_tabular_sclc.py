"""The strongest check of the CSV lift (`service/api/tabular.py`): one table, two graphs.

A local copy of the SCLC patient records (not distributed, see NOTICE) holds the
same 4 279 patients both as `kgs/csvs/SCLC_patients.csv` and as the hand-modelled
`kgs/ttls/SCLC_patients.ttl`, so materialising the lifted CSV and the TTL must give
the same multiset of rows. `conftest.py` skips this module when the files are absent.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

from causalway import bgp
from causalway.nodes import build_nodes
from causalway.sources import resolve_schema
from service.api.tabular import lift_csv

ROOT = Path(__file__).resolve().parents[1]


def _materialise(nt: str):
    with tempfile.NamedTemporaryFile("w", suffix=".nt", delete=False) as fh:
        fh.write(nt)
    schema = resolve_schema(fh.name)
    return schema, bgp.materialize(schema, build_nodes(schema))


def test_sclc_csv_lift_reproduces_the_sclc_graph():
    nt, report = lift_csv((ROOT / "kgs/csvs/SCLC_patients.csv").read_bytes())
    assert report.id_column == "index" and report.columns == 10
    _, lifted = _materialise(nt)

    ttl = resolve_schema(str(ROOT / "kgs/ttls/SCLC_patients.ttl"))
    original = bgp.materialize(ttl, build_nodes(ttl))

    a, b = lifted.df, original.df
    assert len(a) == len(b) == report.rows
    # Column names differ (`StudyObject.Age` vs `SCLCPatient.ageGroup`), so pair
    # each lifted column with the original column holding the same values.
    pairs = {}
    for col in a.columns:
        match = [c for c in b.columns if Counter(b[c].astype(str)) == Counter(a[col].astype(str))]
        assert match, f"no column of the TTL holds the values of {col}"
        pairs[col] = match[0]
    rows_a = Counter(map(tuple, a[list(pairs)].astype(str).to_numpy()))
    rows_b = Counter(map(tuple, b[list(pairs.values())].astype(str).to_numpy()))
    assert rows_a == rows_b
