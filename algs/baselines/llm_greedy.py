"""LLM-greedy: "Causal Discovery with Language Models as Imperfect Experts" (Long et al., 2023).

1. Data step: the GES CPDAG of the sample (handed in by the caller).
2. Expert step: for every undirected CPDAG edge {a, b} the LLM chooses between
   "(A) a <verb> b" and "(B) b <verb> a". Likelihood models (``scoring``):
     "logprob"  P(A) / P(B) from the log-probabilities of the first answer token, read at
                temperature 1 (the paper's scoring);
     "fixed"    the chosen option gets 0.8, the other 0.2;
     "sample"   for LLMs whose API returns no log-probabilities (GLM): P(A) is the share of
                "(A)" among N_SAMPLES answers sampled at temperature 1, a Monte Carlo estimate
                of what "logprob" reads. A sample that starts with prose is re-asked with room
                for the whole answer; one that names no option abstains.
3. Noisy-expert posterior with the uniform MEC prior: for a set of arcs S,
       P(S | answers) = sum_{G in MEC, G contains S} L(G) / sum_{G in MEC} L(G),
       L(G) = prod_{answered edges} (p if G agrees with the answer else 1 - p).
4. Greedy search (S_size strategy, tolerance ``tol``): repeatedly fix the answered arc that
   leaves the smallest MEC while the cumulative probability of being right stays above
   1 - tol.
5. Output: the union of the DAGs left in the MEC (edges still undirected keep both directions).

Prompt: the KG evidence of both variables first, then the two options naming the variables
by their entity labels. The verb is drawn from VERBS with a seed fixed by (dataset, edge).

Parallelism: every question is about one CPDAG edge and is fixed before any answer is read
(the CPDAG comes from the data alone), so all first requests form one round. The
re-asks with a larger token budget depend on the first answer and form a second round.
"""

from __future__ import annotations

import hashlib
import random
from typing import List, Tuple

import numpy as np
from scipy.special import expit

from .chat import CacheMiss, Chat, LLMFailure
from .problem import Names, Problem

__all__ = ["llm_greedy", "TOL"]

TOL = 0.1
P_CHOSEN = 0.8
MAX_MEC = 200_000

VERBS = ["provokes", "triggers", "causes", "leads to", "induces", "results in", "brings about", "yields",
         "generates", "initiates", "produces", "stimulates", "instigates", "fosters", "engenders", "promotes",
         "catalyzes", "gives rise to", "spurs", "sparks"]

PROMPT_TEMPLATE = """You are an expert on {domain}.

Knowledge-graph information about the two variables:
{context_a}

{context_b}

Among these two options which one is the most likely true:
(A) {a} {verb} {b}
(B) {b} {verb} {a}
The answer is:
Please answer with only (A) or (B)."""

LOGPROB_PARAMS = {"logprobs": True, "top_logprobs": 5, "temperature": 1.0, "max_tokens": 8}
P_CLIP = 1e-6
N_SAMPLES = 10
# GLM reasons before it answers: the reasoning tokens need room before "(A)"
SAMPLE_PARAMS = {"temperature": 1.0, "max_tokens": 8192}
SAMPLE_FALLBACK_TOKENS = 512


def edge_verb(dataset: str, a: str, b: str) -> str:
    seed = int(hashlib.sha1(f"{dataset}|{a}|{b}".encode()).hexdigest()[:8], 16)
    return random.Random(seed).choice(VERBS)


def build_prompt(problem: Problem, names: Names, a: str, b: str) -> str:
    na, nb = names[a], names[b]
    return PROMPT_TEMPLATE.format(domain=problem.domain, a=na, b=nb, verb=edge_verb(problem.name, a, b),
                                  context_a=f"{na}: {problem.context(a)}", context_b=f"{nb}: {problem.context(b)}")


def parse_choice(text: str):
    """'A' / 'B' (the first option named in the answer), or None."""
    t = text.strip().upper()
    for prefix in ("(A)", "A)", "A.", "A\n"):
        if t.startswith(prefix) or t == "A":
            return "A"
    for prefix in ("(B)", "B)", "B.", "B\n"):
        if t.startswith(prefix) or t == "B":
            return "B"
    ia, ib = text.find("(A)"), text.find("(B)")
    if ia < 0 and ib < 0:
        return None
    if ib < 0 or (0 <= ia < ib):
        return "A"
    return "B"


def option_logprobs(rec: dict):
    """(log P(A), log P(B)) of the first answer token that names an option, or None."""
    for tok in rec.get("logprobs") or []:
        lp = {"A": [], "B": []}
        for t, v in tok["top"] or [[tok["token"], tok["logprob"]]]:
            o = t.strip().lstrip("(").rstrip(").").upper()
            if o in lp:
                lp[o].append(v)
        if lp["A"] or lp["B"]:
            f = lambda xs: float(np.logaddexp.reduce(xs)) if xs else -1e4
            return f(lp["A"]), f(lp["B"])
    return None


def _valid(rec: dict) -> bool:
    return parse_choice(rec["response"]) is not None


def _sampled_p(problem: Problem, names: Names, edges, chat: Chat) -> List[float]:
    """P(A) per edge: the share of "(A)" among the samples that choose; 0.5 if all abstain."""
    prompts = [build_prompt(problem, names, a, b) for a, b in edges]
    picks = {}
    retry = []
    with chat.parallel("expert"):
        for e, prompt in enumerate(prompts):
            for k in range(1, N_SAMPLES + 1):
                try:
                    picks[e, k] = parse_choice(chat.record(prompt, validate=_valid, attempt=k,
                                                           **SAMPLE_PARAMS)["response"])
                except (LLMFailure, CacheMiss):
                    retry.append((e, k))
    if retry:
        params = {**SAMPLE_PARAMS, "max_tokens": max(SAMPLE_FALLBACK_TOKENS, SAMPLE_PARAMS["max_tokens"])}
        with chat.parallel("expert-reask"):
            for e, k in retry:
                try:
                    picks[e, k] = parse_choice(chat.record(prompts[e], validate=_valid, attempt=k,
                                                           **params)["response"])
                except (LLMFailure, CacheMiss):
                    picks[e, k] = None
    out = []
    for e in range(len(edges)):
        s = [picks[e, k] for k in range(1, N_SAMPLES + 1)]
        na, nb = s.count("A"), s.count("B")
        out.append(na / (na + nb) if na + nb else 0.5)
    return out


def lm_probs(problem: Problem, undirected: List[Tuple[str, str]], chat: Chat, scoring: str = "sample"):
    """Likelihoods {arc: P(answer | arc)} and the answered arcs."""
    names = Names(problem)
    if scoring == "sample":
        ps = _sampled_p(problem, names, undirected, chat)
    else:
        ps = []
        with chat.parallel("expert"):
            for a, b in undirected:
                rec = chat.record(build_prompt(problem, names, a, b),
                                  validate=lambda r: option_logprobs(r) is not None, **LOGPROB_PARAMS)
                la, lb = option_logprobs(rec)
                ps.append(float(expit(la - lb)))
    likelihoods, observations = {}, []
    for (a, b), p_a in zip(undirected, ps):
        p_a = float(np.clip(p_a, P_CLIP, 1 - P_CLIP))
        if scoring == "fixed":
            p_a = P_CHOSEN if p_a >= 0.5 else 1 - P_CHOSEN
        likelihoods[(a, b)], likelihoods[(b, a)] = p_a, 1 - p_a
        observations.append((a, b) if p_a >= 0.5 else (b, a))
    return likelihoods, observations


def cpdag_to_pdag(cpdag: np.ndarray, V: List[str]):
    from causaldag import PDAG
    und = (cpdag == 1) & (cpdag.T == 1)
    arcs = {(V[i], V[j]) for i, j in np.argwhere((cpdag == 1) & ~und)}
    edges = {(V[i], V[j]) for i, j in np.argwhere(np.triu(und, 1))}
    nodes = {x for e in arcs | edges for x in e}
    return PDAG(nodes=nodes, arcs=arcs, edges={frozenset(e) for e in edges}), sorted(edges)


def greedy_search_mec_size(mec: List[frozenset], observations, likelihoods, tol: float = TOL):
    """The S_size greedy search over the MEC with the posterior of the module docstring."""
    L = np.array([np.prod([likelihoods[o] if o in dag else 1 - likelihoods[o] for o in observations])
                  for dag in mec])
    Z = L.sum()
    alive = np.ones(len(mec), dtype=bool)
    contains = {o: np.array([o in dag for dag in mec]) for o in observations}
    p_correct, n_decisions = 1.0, 0
    while p_correct > 1 - tol and alive.sum() > 1:
        best = None
        n_alive = int(alive.sum())
        for o in observations:
            sub = alive & contains[o]
            size = int(sub.sum())
            if size == 0 or size == n_alive:     # the arc is already fixed (or excluded): no decision
                continue
            prob = L[sub].sum() / Z
            if p_correct * prob > 1 - tol and (best is None or size < best[1]):
                best = (o, size, prob)
        if best is None:
            break
        alive &= contains[best[0]]
        p_correct *= best[2]
        n_decisions += 1
    return [mec[k] for k in np.flatnonzero(alive)], p_correct, n_decisions


def llm_greedy(problem: Problem, chat: Chat, cpdag: np.ndarray, tols=(TOL,), scoring: str = "sample") -> list:
    """One result {"adj", diagnostics} per tolerance in `tols` (the answers and the MEC are shared).

    ``cpdag``: the GES CPDAG of the sample (``cpdag[i, j] = cpdag[j, i] = 1``: undirected).
    """
    V = problem.variables
    pdag, undirected = cpdag_to_pdag(np.asarray(cpdag), V)
    likelihoods, observations = lm_probs(problem, undirected, chat, scoring)
    mec = [frozenset(d) for d in pdag.all_dags()] if undirected else [frozenset(pdag.arcs)]
    if len(mec) > MAX_MEC:
        raise RuntimeError(f"MEC too large to enumerate ({len(mec)} DAGs)")
    if not mec:
        mec = [frozenset(pdag.arcs)]
    idx = {v: i for i, v in enumerate(V)}
    out = []
    for tol in tols:
        new_mec, p_correct, n_dec = greedy_search_mec_size(mec, observations, likelihoods, tol)
        adj = np.zeros((len(V),) * 2, dtype=int)
        for dag in new_mec:
            for a, b in dag:
                adj[idx[a], idx[b]] = 1
        out.append({"adj": adj, "tol": tol, "n_undirected": len(undirected), "mec_size": len(mec),
                    "mec_size_final": len(new_mec), "n_decisions": n_dec, "p_correct": p_correct,
                    "scoring": scoring})
    return out
