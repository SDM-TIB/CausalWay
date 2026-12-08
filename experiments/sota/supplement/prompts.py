"""Write one real request of every prompt family, as it was sent, for the supplement.

    python experiments/sota/supplement/prompts.py      # -> out/tables/prompts.tex

For each (method, round label) the first request that a GLM run on asia-1000 made is read
from the cache and printed verbatim (the prompts of the other datasets differ only in the
variables and their evidence). Long prompts are cut after ``MAX_LINES`` lines, and the cut
is marked; the full text of every request is in ``cache/``, under the key printed with it.
For pdflatex, accented letters are shown without their accents and every other run of
non-ASCII characters (Wikidata labels in Cyrillic, Arabic, ...) as "?"; the cache holds the
exact bytes.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE.parents[2]))

from experiments.sota.run import CACHE, METHODS, OUT_ROOT, out_dir  # noqa: E402

MAX_LINES = 45
LABEL_TEXT = {"pairs": "one variable pair", "expert": "one undirected CPDAG edge", "seq": "first turn",
              "orient": "orient an undirected edge", "ci": "a conditional-independence test",
              "edge-check": "check a directed edge", "cycle": "break a cycle"}


def first_requests() -> "OrderedDict[tuple, tuple]":
    seen: "OrderedDict[tuple, tuple]" = OrderedDict()
    for line in open(out_dir("glm-5.3-flash") / "runs.jsonl"):
        r = json.loads(line)
        if r.get("status") != "ok" or "calls" not in r or (r["dataset"], r["n"]) != ("asia", 1000):
            continue
        if r["method"] not in METHODS:                  # rows of retired arms stay in the log
            continue
        for _, label, store, key, *_ in r["calls"]:
            seen.setdefault((r["method"], label.split("-")[0] if label.startswith("ci") else label), (store, key))
    return OrderedDict(sorted(seen.items()))


def ascii_view(text: str) -> str:
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.sub(r"[^\x00-\x7f]+", "?", text)


def text_of(store: str, key: str) -> str:
    if store == "prior":
        return json.loads((CACHE / "prior" / f"{key}.json").read_text())["prompt"]
    rec = json.loads((CACHE / "chat" / key[:2] / f"{key}.json").read_text())
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in rec["messages"])


def main() -> None:
    parts = []
    for (method, label), (store, key) in first_requests().items():
        lines = ascii_view(text_of(store, key)).replace("\t", "    ").splitlines()
        cut = len(lines) - MAX_LINES
        body = "\n".join(lines[:MAX_LINES]) + (f"\n[... {cut} more lines, see cache/{store}/ ...]" if cut > 0 else "")
        parts.append(f"\\paragraph{{{method}: {LABEL_TEXT.get(label, label)}}} "
                     f"\\texttt{{{store}/{key[:16]}\\ldots}}\n"
                     f"\\begin{{lstlisting}}\n{body}\n\\end{{lstlisting}}\n")
    out = OUT_ROOT / "tables" / "prompts.tex"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(parts))
    print(f"{len(parts)} prompts -> {out}")


if __name__ == "__main__":
    main()
