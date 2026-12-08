"""HyKG-CF: one LLM-proposed edge list, merged with a data-driven DAG.

Phase 1 (once per dataset; the prompt does not depend on the sample): one LLM call lists
    the variables and, per variable, the KG triples of its entity as <domain_knowledge>,
    and asks for every evidence-backed causal link as (cause, effect, confidence) tuples.
Phase 2 (per sample): add the LLM edges highest-confidence first, skipping any that would
    close a cycle; then add the edges of the GES DAG that do not close a cycle.

The data-driven graph is GES with the dataset's BIC score, oriented by a consistent
extension (``algs.ges_prior.operators.graph._to_dag``), handed in by the caller so that
its cost is counted once, as the method's own compute.

Parallelism: a single call, one round.
"""

from __future__ import annotations

import re
from typing import List, Tuple

import numpy as np

from .chat import Chat
from .problem import Names, Problem

__all__ = ["hykg_cf", "parse_edges", "creates_cycle"]

TEMPLATE = """<role>
Act as an expert in the domain of "{domain}", focusing on identifying causal relationships between [variables]: {variables}.
</role>

<context>
<task>
Your task is to infer causal relationships among a given set of [variables] based on scientific evidence -not speculation.
The meaning of [variables] is described in the <domain_knowledge> that describes the human-understandable meaning of [variables].
</task>
<domain_knowledge>
{domain_knowledge}
</domain_knowledge>
</context>

<objectives>
- Analyze all these [variables] in the <context> to identify all causal relationships among the [variables].
- Every causal link must be supported by real scientific evidence. Evidence citation must include at least one of:
   - Full study title
   - DOI
- Every causal link must has a estimated confidential score, a float rank from 0 to 1, the higher the trustable the causal relationship.
- Do **not** guess or invent citations. If uncertain, leave the relationship out.
</objectives>

<format>
- Return only a Python list of tuples inside a code block.
- Each tuple must be: `({{cause}}, {{effect}}, {{confidence}})` where {{cause}} and {{effect}} are classes represent cause class and effect class, respecitvely, and {{confidence}} is the estimated confidential score of the causal link from {{cause}} to {{effect}}.
</format>

<instructions>
- Examine and understand the <domain_knowledge> of each variable in [variables] carefully.
- Identify all causal relationships among the [variables] as described in <objectives>.
- Output the final results following the format described in <format>.
- An example of output:
```[(A, B, 0.6),
(B, C, 0.7),
(A, D, 0.9),
(C, D, 0.55)]```
- Except the list of tuple, do not including any extra text or comments of citations.
- Do not inlude any comment with #.
</instructions>
"""

TUPLE_RE = re.compile(r"\(\s*['\"]?([^'\"]+?)['\"]?\s*,\s*['\"]?([^'\"]+?)['\"]?\s*,\s*([\d\.]+)\s*\)")


def parse_edges(text: str) -> List[Tuple[str, str, float]]:
    """(source, target, weight) tuples of the answer, '#' comments removed."""
    cleaned = "\n".join(line.split("#", 1)[0] for line in text.split("\n"))
    edges, seen = [], set()
    for u, v, w in TUPLE_RE.findall(cleaned):
        u, v = u.strip().strip("`"), v.strip().strip("`")
        try:
            w = float(w)
        except ValueError:
            continue
        if u and v and (u, v) not in seen:
            seen.add((u, v))
            edges.append((u, v, w))
    return edges


def build_prompt(problem: Problem, names: Names) -> str:
    variables = sorted(problem.variables, key=lambda v: names[v].lower())
    domain_knowledge = "\n".join(f"{names[v]}: {problem.context(v)};" for v in variables if problem.has_context(v))
    return TEMPLATE.format(domain=problem.domain, variables=", ".join(names[v] for v in variables),
                           domain_knowledge=domain_knowledge)


def creates_cycle(adj: np.ndarray, i: int, j: int) -> bool:
    """Would adding i -> j to the directed graph `adj` close a cycle (is i reachable from j)?"""
    if i == j:
        return True
    seen, stack = {j}, [j]
    while stack:
        u = stack.pop()
        if u == i:
            return True
        for w in np.flatnonzero(adj[u]):
            if w not in seen:
                seen.add(int(w))
                stack.append(int(w))
    return False


def merge(variables: List[str], edges, ges_dag: np.ndarray) -> Tuple[np.ndarray, int]:
    """LLM edges (highest confidence first) then GES edges, each only if the graph stays acyclic."""
    idx = {v: i for i, v in enumerate(variables)}
    adj = np.zeros((len(variables),) * 2, dtype=int)
    for u, v, _ in sorted(edges, key=lambda e: e[2], reverse=True):     # stable: ties keep answer order
        i, j = idx[u], idx[v]
        if not adj[i, j] and not creates_cycle(adj, i, j):
            adj[i, j] = 1
    n_llm = int(adj.sum())
    for i, j in np.argwhere(ges_dag):
        if not adj[i, j] and not creates_cycle(adj, i, j):
            adj[i, j] = 1
    return adj, n_llm


def hykg_cf(problem: Problem, chat: Chat, ges_dag: np.ndarray) -> dict:
    """{"adj": DAG, diagnostics}. ``ges_dag``: the GES DAG of the same sample."""
    names = Names(problem)
    text = chat(build_prompt(problem, names), validate=lambda t: len(parse_edges(t)) > 0)
    raw = parse_edges(text)
    edges = [(names.var(u), names.var(v), w) for u, v, w in raw]
    edges = [(u, v, w) for u, v, w in edges if u and v and u != v]
    adj, n_llm = merge(problem.variables, edges, ges_dag)
    return {"adj": adj, "n_llm_parsed": len(raw), "n_llm_edges": len(edges), "n_llm_kept": n_llm,
            "n_ges_edges": int(np.asarray(ges_dag).sum()), "n_ges_added": int(adj.sum()) - n_llm}
