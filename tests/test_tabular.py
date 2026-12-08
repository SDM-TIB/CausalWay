"""G11 tabular ingest: a CSV lifted to a one-class graph (`service/api/tabular.py`).

The lift's whole claim is that nothing downstream can tell a lifted table from a
knowledge graph. The strongest check available is the SCLC pair: the repository
holds the same 4 279 patients both as `kgs/csvs/SCLC_patients.csv` and as the
hand-modelled `kgs/ttls/SCLC_patients.ttl`, so materialising each must give the
same multiset of rows. The rest pins the decisions the module docstring makes.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import pytest

from causalway import bgp
from causalway.nodes import build_nodes
from causalway.sources import resolve_schema
from service.api.tabular import TabularError, lift_csv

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


def test_lift_is_a_function_of_the_bytes():
    data = (ROOT / "kgs/csvs/metabolic_clinic.csv").read_bytes()
    assert lift_csv(data)[0] == lift_csv(data)[0]


def test_types_ids_and_missing_cells():
    csv = "pid,name,flag,score,x\n" + "".join(
        f"{i},n{i},{i % 2},{'' if i % 7 == 0 else i * 1.5},{'NA' if i % 5 == 0 else 'y'}\n"
        for i in range(30)
    )
    nt, r = lift_csv(csv.encode())
    assert r.id_column == "name"                      # all-different text names the row
    assert r.kinds["flag"] == "categorical"           # 0/1 is a code, not a number
    assert r.kinds["score"] == "numeric"
    assert r.kinds["pid"] == "numeric"                # unique but not index-named: a variable
    assert r.missing_cells == 5 and r.rows_with_missing == 5  # 'NA' is a level, not missing
    _, mat = _materialise(nt)
    assert len(mat.df) == 25                        # an empty cell drops its row
    assert set(mat.df["StudyObject.x"]) == {"NA", "y"}


def test_index_counter_is_not_lifted_when_a_text_id_exists():
    csv = "index,Sample,g\n" + "".join(f"{i},S{i},{i % 3}\n" for i in range(20))
    _, r = lift_csv(csv.encode())
    assert r.id_column == "Sample" and r.not_lifted == ["index"]


@pytest.mark.parametrize("blob, msg", [
    (b"a,a\n1,2\n", "duplicate"),
    (b"", "empty"),
    (b"id,name\n1,p\n2,q\n", "no column"),
])
def test_unusable_tables_are_refused(blob, msg):
    with pytest.raises(TabularError, match=msg):
        lift_csv(blob)
