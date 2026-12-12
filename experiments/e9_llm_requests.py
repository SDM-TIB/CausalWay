"""E9 — What pushing Assumption 1 into GES-Prior saves in LLM requests.

E2 shows that, for accuracy, giving the constraint to the search is no better
than deleting forbidden edges from an unconstrained result. The reason
CausalWay pushes it down anyway is GES-Prior: it elicits one prior per variable
pair from an LLM *before* the search, and a pair whose two directions are both
forbidden is never sent (``algs/ges_prior/learn_bn.py::_estimate_priors``).
Deleting edges afterwards cannot get those requests back.

The count depends on the schema only, not on the data or on what the LLM says,
so no LLM is called: a stub client counts the prompts the real code path sends
(``estimate_priors`` — the function ``discover_structure`` calls) with and
without ``allowed``. Prompt characters are recorded as a token proxy; answer
tokens are not, because they need a real LLM.

Note the unit. E2's pruning rate is over *ordered* pairs; a request is per
*unordered* pair and is skipped only when both directions are forbidden, so the
share of requests saved is at most the pruning rate. With
``relation_direction="both"`` (what ``context_from_ttl`` uses) the constraint is
symmetric and the two are equal; the run confirms it on every KG.

KGs: the 120 KGBench KGs of E2 (same generator seeds) and the bundled clinic KG.

    python experiments/e9_llm_requests.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import OUT_DIR, context_from_ttl, quiet
from experiments.e2_constraint import CLASSES, N_ATTRS, ROWS, SEEDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(OUT_DIR, "e9_llm_requests.jsonl")
CLINIC = os.path.join(ROOT, "kgs/ttls/synthetic_clinic.ttl")


class CountingClient:
    """Stands in for the LLM: counts prompts, answers nothing parseable."""

    def __init__(self) -> None:
        self.requests = 0
        self.prompt_chars = 0
        self._lock = threading.Lock()

    def query_response(self, prompt: str) -> str:
        with self._lock:
            self.requests += 1
            self.prompt_chars += len(prompt)
        return ""


def count(ctx) -> dict:
    from algs.ges_prior.learn_bn import estimate_priors

    df = ctx.discrete_df
    var_meta = {c: c for c in df.columns}
    out = {}
    for arm, allowed in (("free", None), ("push", ctx.constraint_kept.allowed)):
        client = CountingClient()
        estimate_priors(df, var_meta=var_meta, llm_client=client, max_workers=1, allowed=allowed)
        out[f"requests_{arm}"] = client.requests
        out[f"prompt_chars_{arm}"] = client.prompt_chars
    n = len(df.columns)
    assert out["requests_free"] == n * (n - 1) // 2
    out["n_nodes"] = n
    out["pruning_rate"] = ctx.constraint_kept.stats()["pruning_rate"]
    out["requests_saved"] = 1 - out["requests_push"] / out["requests_free"]
    return out


def run_cell(c: int, n_rows: int, seed: int) -> dict:
    quiet()
    from experiments.kgbench import make_mechanism

    mech = make_mechanism(c, N_ATTRS, seed=1000 * c + seed)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "kg.ttl")
        mech.sample(n_rows, seed=seed).write_ttl(path)
        ctx, _ = context_from_ttl(path)
    return dict(kg="kgbench", n_classes=c, n_rows=n_rows, seed=seed, **count(ctx))


def main() -> None:
    import argparse

    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    quiet()
    os.makedirs(OUT_DIR, exist_ok=True)
    # The join of a 4,000-row KG dominates (up to a minute); the count itself is instant.
    grid = [(c, n, s) for c in CLASSES for n in ROWS for s in SEEDS]
    rows = list(Parallel(n_jobs=args.jobs)(delayed(run_cell)(*cell) for cell in grid))
    ctx, _ = context_from_ttl(CLINIC)
    rows.append(dict(kg="synthetic_clinic", n_classes=len(ctx.schema.classes), **count(ctx)))
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
