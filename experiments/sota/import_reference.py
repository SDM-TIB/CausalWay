"""One-time import of the KG grounding and the cached LLM answers from the reference experiments.

    python experiments/sota/import_reference.py --from /path/to/reference/project
    python experiments/sota/import_reference.py --from /path/to/reference/project --llm deepseek-v4.1-flash --skip-grounding

Writes
    experiments/sota/data/<dataset>.json   domain, variable -> Wikidata entity label, entity triples
    experiments/sota/cache/prior/*.json    GES-Prior pair answers  (of --llm only)
    experiments/sota/cache/chat/*/*.json   baseline answers        (of --llm only)

The grounding is trimmed to what the prompts read (no relational paths, aliases or
statements). Answers are copied whole, keyed as they were; ``run.py --offline`` then
reproduces every graph without an API key, and ``prune_cache.py`` later keeps only the
answers the published runs actually read.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE.parents[1]))

from algs.baselines.chat import LLMS, settings_of  # noqa: E402
from experiments.sota.benchmarks import BEELINE, GROUPS  # noqa: E402


def import_grounding(ref: Path) -> None:
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    for ds in dict.fromkeys(d for d, _ in GROUPS):
        k = json.loads((ref / "kgs" / "completed" / f"{ds}_knowledge.json").read_text())
        W = k["wikidata_knowledge"]
        var2label = {v: e for v, e in W["var2label"].items() if e}
        ents = set(var2label.values())
        trimmed = {"dataset": ds, "kg": "wikidata", "domain": k["domain"],
                   "qid": {v: q for v, q in k.get("wikidata", {}).items() if v in var2label},
                   "var2label": var2label,
                   "neighbor": {e: t for e, t in (W.get("neighbor") or {}).items() if e in ents}}
        (out / f"{ds}.json").write_text(json.dumps(trimmed, indent=1, ensure_ascii=False))
        print(f"{ds}: {len(var2label)} mapped variables, {sum(map(len, trimmed['neighbor'].values()))} triples")


def import_beeline(ref: Path) -> None:
    """Expression data (gzipped) and reference network of BEELINE instances 1-10 of GSD and HSC."""
    import gzip
    for ds in sorted(BEELINE):
        for i in range(1, 11):
            src = ref / "datasets" / "beeline" / "Curated" / ds / f"{ds}-2000-{i}"
            dst = HERE / "data" / "beeline" / ds / str(i)
            dst.mkdir(parents=True, exist_ok=True)
            with open(src / "ExpressionData.csv", "rb") as f, gzip.open(dst / "ExpressionData.csv.gz", "wb", 9) as g:
                shutil.copyfileobj(f, g)
            shutil.copy2(src / "refNetwork.csv", dst / "refNetwork.csv")
        print(f"{ds}: 10 BEELINE instances")


def import_answers(ref: Path, llm: str) -> None:
    """Copy the answers whose key settings are exactly `llm`'s (model *and* snapshot tag)."""
    want = settings_of(llm)
    n_prior = n_chat = 0
    dst = HERE / "cache" / "prior"
    dst.mkdir(parents=True, exist_ok=True)
    for f in (ref / "llm_priors" / "_cache").glob("*.json"):
        if json.loads(f.read_text()).get("llm") == want:
            shutil.copy2(f, dst / f.name)
            n_prior += 1
    for f in (ref / "baselines" / "_cache" / "llm").glob("*/*.json"):
        if json.loads(f.read_text()).get("llm") == want:
            d = HERE / "cache" / "chat" / f.parent.name
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d / f.name)
            n_chat += 1
    print(f"{llm} answers: {n_prior} prior, {n_chat} chat")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="ref", required=True, type=Path)
    ap.add_argument("--llm", default="glm-5.3-flash", choices=list(LLMS))
    ap.add_argument("--skip-answers", action="store_true")
    ap.add_argument("--skip-grounding", action="store_true")
    a = ap.parse_args()
    if not a.skip_grounding:
        import_grounding(a.ref)
        import_beeline(a.ref)
    if not a.skip_answers:
        import_answers(a.ref, a.llm)


if __name__ == "__main__":
    main()
