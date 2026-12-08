"""GES-Prior's entity-grounded pair prompt, as used by the comparison in ``experiments/sota``.

Studio asks the LLM about two *variables* (``llm_prior.py``: a variable name, a free-text
context per variable, and optional relational knowledge). The comparison asks about two
knowledge-graph *entities*: each variable is named by the label of the entity it is
linked to, and the evidence is that entity's KG triples (``algs.baselines.problem``),
because the benchmarks' own variable names can trigger a graph the LLM memorised. The
three probabilities asked for, and the way they become the priors, are the same:

    M[a, b] = M[b, a] = P(A - B) * P(A <-> B | A - B)
    D[a, b] = P(A -> B | A <-> B),  D[b, a] = 1 - D[a, b]
    B = M * D

A pair gets no prior (``has`` False, weight 0 in the score) when a variable has no entity,
when both variables share one entity, or when no answer parses. The output is the
``{"M", "B", "D", "has"}`` contract of ``learn_bn.discover_structure``.

Only the "context" evidence level is implemented (KG triples of both entities, no relational
paths between them): it is the setting the comparison reports.

Parallelism: every pair's prompt is fixed before any answer is read, so all pairs are one
round, whatever the number of variables.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from typing import Dict, Optional

import numpy as np

from .llm_prior import extract_probabilities

__all__ = ["entity_prompt", "pair_prompt", "parse_probabilities", "estimate_kg_priors", "PROB_KEYS"]

PROB_KEYS = ("P(A - B)", "P(A <-> B | A - B)", "P(A -> B | A <-> B)")
PATHS_NOT_PROVIDED = "(not provided)"

# Spelled out line by line: several lines end in a space, and the answers are cached under
# the exact prompt text, so an editor that strips trailing whitespace must not touch it.
_TEMPLATE = (
    '\n'
    '<system role>\n'
    'You are an expert researcher in Causal Discovery. \n'
    'Your task is to assess association, causation, and causal direction between two entities within a specific domain.\n'
    'You must reason step by step, distinguish correlation from causation, and quantify uncertainty.\n'
    '</system role>\n'
    '\n'
    '<domain>\n'
    '{domain}\n'
    '</domain>\n'
    '\n'
    '<entity pair>\n'
    '    <entity A>{entity_a}</entity A>\n'
    '    <entity B>{entity_b}</entity B>\n'
    '</entity pair>\n'
    '\n'
    '<knowledge>\n'
    '    <context>\n'
    '{context}\n'
    '    </context>\n'
    '    \n'
    '    <relational paths between A and B>\n'
    '{relational_paths}\n'
    '    </relational paths between A and B>\n'
    '</knowledge>\n'
    '\n'
    '<task instruction>\n'
    'Perform a step-by-step reasoning. Evaluate the relationship between <entity A> and <entity B>. \n'
    '<knowledge> provides all information about <entity A> and <entity B>: entities are enclosed by ``; context of entities are provided in <context>; edge labels in <relational paths between A and B> are enclosed by [].\n'
    'You must quantify three specific conditional probabilities based on the information in <knowledge>:\n'
    '\n'
    '1. P(A - B): The probability that A and B are statistically assiciated.\n'
    '2. P(A <-> B | A - B): Given A and B are associated, the probability that A and B are causally related.\n'
    '3. P(A -> B | A <-> B): Given A and B are causally related, the probability that A is the cause and B is the effect.\n'
    '</task instruction>\n'
    '\n'
    '<output format>\n'
    'Return ONLY a valid JSON object — no prose, no markdown fences, no commentary. \n'
    'Constraints: All probabilities are floats in [0.0, 1.0].\n'
    '```\n'
    '{{\n'
    '    "reasoning log": {{\n'
    '        "association evidence": str,\n'
    '        "causal evidence": str,\n'
    '        "directional evidence": str\n'
    '    }},\n'
    '    "probabilities": {{\n'
    '        "P(A - B)": float,\n'
    '        "P(A <-> B | A - B)": float,\n'
    '        "P(A -> B | A <-> B)": float\n'
    '    }}\n'
    '}}\n'
    '```\n'
    '</output format>\n'
    ''
)


def entity_prompt(domain: str, entity_a: str, entity_b: str, context: str, relational_paths: str,
                  repeat: bool = True) -> str:
    """The prompt text; ``repeat`` appends a second copy (prompt repetition)."""
    prompt = _TEMPLATE.format(domain=domain, entity_a=entity_a, entity_b=entity_b, context=context,
                              relational_paths=relational_paths)
    if repeat:
        prompt += "\n" + prompt
    return prompt


def pair_prompt(problem, var_a: str, var_b: str) -> str:
    """The "context" prompt of one variable pair of an ``algs.baselines.problem.Problem``."""
    from algs.baselines.problem import render_context
    ea, eb = problem.entities[var_a], problem.entities[var_b]
    context = (render_context(ea, problem.neighbors.get(var_a, [])) + "\n\n"
               + render_context(eb, problem.neighbors.get(var_b, [])))
    return entity_prompt(problem.domain, f"`{ea}`", f"`{eb}`", context, PATHS_NOT_PROVIDED)


def parse_probabilities(text: str) -> Optional[Dict[str, float]]:
    """The three probabilities of an answer, or None if any is missing or outside [0, 1]."""
    probs = extract_probabilities(text) or {}
    try:
        values = [float(probs[k]) for k in PROB_KEYS]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(0.0 <= v <= 1.0 for v in values):
        return None
    return dict(zip(PROB_KEYS, values))


def estimate_kg_priors(problem, chat, workers: int = 1) -> dict:
    """Priors of every variable pair of `problem`, asked through `chat` (``algs.baselines.chat.Chat``).

    Returns ``{"variables", "M", "D", "B", "has", "n_pairs", "n_failed"}``; NaN where a pair has no
    prior. ``workers`` > 1 sends the pairs concurrently (live mode); the trace records them as one
    round either way.
    """
    from algs.baselines.chat import CacheMiss, LLMFailure
    V = problem.variables
    d = len(V)
    A, C, D = (np.full((d, d), np.nan) for _ in range(3))
    todo = []
    for i, j in combinations(range(d), 2):
        ea, eb = problem.entities.get(V[i]), problem.entities.get(V[j])
        if ea and eb and ea != eb:
            todo.append((i, j))

    def ask(ij):
        i, j = ij
        try:
            return ij, chat.prior(pair_prompt(problem, V[i], V[j]), parse_probabilities)
        except LLMFailure:
            return ij, None

    with chat.parallel("pairs"):
        if workers > 1:
            with ThreadPoolExecutor(workers) as ex:
                results = list(ex.map(ask, todo))
        else:
            results = [ask(ij) for ij in todo]

    n_failed = 0
    for (i, j), rec in results:
        if rec is None:
            n_failed += 1
            continue
        pa, pc, pd_ = (rec["probabilities"][k] for k in PROB_KEYS)
        A[i, j] = A[j, i] = pa
        C[i, j] = C[j, i] = pc
        D[i, j], D[j, i] = pd_, 1.0 - pd_
    M = A * C
    return {"variables": list(V), "M": M, "D": D, "B": M * D, "has": np.isfinite(M),
            "n_pairs": len(todo), "n_failed": n_failed}
