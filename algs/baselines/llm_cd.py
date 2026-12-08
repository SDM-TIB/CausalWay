"""LLM-CD: "Causal Discovery through Synergizing Large Language Model and Data-Driven Reasoning"
(Du et al., KDD 2025), on top of the stock causal-learn.

1. Skeleton (stable PC, ``alpha``): a CI test whose p-value is within LLM_THRESHOLD of alpha
   is decided by the LLM (independence score >= 0.5 means independent).
2. Orientation: unshielded colliders (uc_sepset, priority 2) + Meek rules.
3. Every fully directed edge a -> b: the LLM gives a KEEP / FLIP / REMOVE distribution and
   the argmax is applied (no parsable answer: KEEP).
4. Every undirected edge {a, b}: the LLM orients it (1: a -> b, 0: b -> a; no answer: a -> b).
5. Cycles are broken one at a time: the LLM picks "Remove: x and y" or "Reverse: x and y"
   for an edge of the cycle; an answer that names no edge of the cycle removes its closing
   edge.

Departures from the authors' code, all decided before any result: chi-square for discrete
and Fisher-z for continuous data (the original always used chi-square); the pipeline runs
once (the original ran it twice on unchanged data and kept the second graph); cycles are
broken until the graph is acyclic and "Reverse" flips the named edge; the prompts name the
dataset's domain instead of a hard-coded clinical one and drop dataset-specific rules.

Parallelism, per step:
* skeleton: within one depth level the graph is not changed until the level ends (stable
  PC), so the LLM-decided tests of a level are independent: one round per level;
* steps 3 and 4 read only the PC output: all their calls are one round;
* step 5 is sequential: each cycle is found after the previous answer was applied.
"""

from __future__ import annotations

import json
import re
from itertools import combinations
from typing import List, Optional

import networkx as nx
import numpy as np

from .chat import CacheMiss, Chat, LLMFailure
from .problem import Names, Problem

__all__ = ["llm_cd", "ALPHA"]

ALPHA = 0.05
LLM_THRESHOLD = 0.001
VERB = "results in"


def _descriptions(problem: Problem, names: Names, variables) -> str:
    return "".join(f"  {problem.line(names, v)}\n" for v in variables)


def ci_prompt(problem: Problem, names: Names, x: str, y: str, S: List[str]) -> str:
    desc = _descriptions(problem, names, [x, y] + list(S))
    x, y, S = names[x], names[y], [names[s] for s in S]
    data = [x, y, S]
    return f"""If you are an expert in statistics and {problem.domain}, now, please do your best to complete the following task.

    # Variable Description
{desc}
   # Task: Conditional Independence Judgment.

    **Are Variable {x} and Variable {y} independent given the condition {S}?**

    - Based on your observation and analysis of the provided data, combined with your experiential knowledge, score the independence of Variable {x} and Variable {y} under the given condition {S}.
    - The score should reflect the probability that the stated independence holds.
    - This is a closed system, only considering the variables involved in {data}.

    # About Output

    In this part, you can think through the problem step by step, but you do not need to output your thought process.
    Hint: Based on your prior knowledge, you need to score whether the conditional independence holds or not, and the score can only be from [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0].

    In this section, you need to report the final scoring situation.
    - The score should be chosen from the interval of 0.1-1.0. The higher the value, the greater the likelihood that the conditional independence holds.
    - A score of 0.1 indicates that the probability of conditional independence holding is very low; 1 indicates that conditional independence definitely holds.
    - Only consider the variables involved in {data}.
    - If the condition {S} is empty, consider only the independence of Variable {x} and Variable {y}.

    ```
    Your final output should follow **this template: **
    **"___"**
    ```
    """


def edge_check_prompt(problem: Problem, names: Names, a: str, b: str) -> str:
    desc = _descriptions(problem, names, [a, b])
    a, b = names[a], names[b]
    return f"""You are an expert in statistics with a sub-specialist interest in causal inference. Your task is to explore the hypothesis space of
    the relationships that might exist between a number of variables relating to {problem.domain}.

    #Variable Description
{desc}
   # Task
    Please think through the process step by step to arrive at the correct answer, and use the following options to represent the probabilities of different relationships:
    - KEEP: "{a} {VERB} {b} is correct and the current direction should be kept."
    - FLIP: "FLIP the direction of this relationship. There is evidence to suggest that it is plausible that changing {b} {VERB} a change to {a}."
    - REMOVE: "Remove this relationship completely; that is, no causal relationship exists between {a} and {b}."

    # About Output
    In this section, you need to report the final probability distribution and your confidence in this answer.
    - The sum of all probabilities should be equal to 1.
    - Do not provide any explanation; simply output the result in standard JSON format, without any extra characters, such as '```' and 'json', otherwise it will not be processed.
    - Maintain the integrity of variable names.
    - The provided answer is reasonable and accurate, correlation between two variables does not imply causality.
    - The confidence indicates how likely you think your answer is true

    ## Examples:
    Input: Assume there is a pre-existing causal relationship [lung cancer,Ages 70-75], where lung cancer causes Ages 70-75. Please adjust and refine based on your knowledge and experience.
    Output: Answer and Confidence: {{"KEEP": 1, "FLIP": 96, "REMOVE": 3}}, 0.54

    Based on the information and examples above, think step by step and answer the following questions.
    Input: Assume there is a pre-existing causal relationship {[a, b]}, where {a} causes {b}. Please adjust and refine based on your knowledge and experience.
    Output: Answer and Confidence: ___, ___
    """


def redirect_prompt(problem: Problem, names: Names, a: str, b: str) -> str:
    desc = _descriptions(problem, names, [a, b])
    a, b = names[a], names[b]
    return f"""If you are an expert in statistics and {problem.domain}, now, please do your best to complete the following task.

    # Variable Description
{desc}
   # Task: Redirect the Undirected Edge.
    **Based on your expertise, please redirect the undirected edge between two nodes, node {a} and node {b} **
    - These variables come from the domain of {problem.domain}.
    - This is a closed system, only considering the variables involved in {[a, b]}.


    # About Output
    Based on your prior knowledge, you can think through the problem step by step,
    and then direct the undirected edge between {a} and {b}.

    In this section, you need to report the final direction situation and your confidence in this answer.
    - If {a} {VERB} {b}, then output value 1.
    - if {b} {VERB} {a}, then output value 0.
    - Do not output your thought process, only output the final value 0 or 1.
    - Maintain the integrity of variable names.
    - The provided answer is reasonable and accurate, correlation between two variables does not imply causality.
    - The confidence indicates how likely you think your answer is true.

    ```
    Your final output should follow **this template: **
    **"Answer and Confidence: ___, ___"**
    ```
    ## Examples:
    Input: please redirect the undirected edge between two nodes, node Ages over 80 and node lang cancer
    0utput: Answer and Confidence: 1, 0.85

    Based on the information and examples above, think step by step and answer the following questions.
    Input: please redirect the undirected edge between two nodes, node {a} and node {b}
    0utput: Answer and Confidence: ___, ___
    """


def decycle_prompt(problem: Problem, names: Names, cycle: List[str]) -> str:
    desc = _descriptions(problem, names, list(dict.fromkeys(cycle)))
    cycle = [names[v] for v in cycle]
    return f"""You are an expert in statistics with a sub-specialist interest in causal inference. Your task is to explore the hypothesis space of
    the relationships that might exist between a number of variables relating to {problem.domain}.

    #Variable Description
{desc}
   # Task
    These variables  in {cycle} are the variables of a causal graph, each element is considered a node, and with arrows pointing from left to right, they form a cycle. Given this cycle,
    based on your expertise in {problem.domain}, please analyze this cycle and propose how to modify the connections to eliminate the cycle.

    # About Output
    Remove edges between variables that do not have causal relationships, or reverse the causal direction between variables to make the causal relationships more reasonable, in order to eliminate cycles.
    - Do not provide any explanation.
    - Simply output the result in standard template, without any extra characters, such as '```' and 'json', otherwise it will not be processed.

    Your final output template should be **one of the following options:**
    **Remove: {cycle[0]} and {cycle[1]}**
    **Reverse: {cycle[1]} and {cycle[2]}**

    Based on the information and examples above, think step by step and answer the following questions.
    Input: Here is a cycle {cycle}. Please either remove or reverse an edge to break the cycle.
    Output:
    """


def parse_ci_score(text: str) -> Optional[float]:
    m = re.search(r"[-+]?\d*\.\d+|\d+", text)
    if not m:
        return None
    v = float(m.group())
    return v if 0.0 <= v <= 1.0 else None


def parse_edge_check(text: str) -> Optional[str]:
    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        d = {str(k).strip().upper(): float(v) for k, v in d.items()}
    except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
        return None
    d = {k: v for k, v in d.items() if k in ("KEEP", "FLIP", "REMOVE")}
    return max(d, key=d.get) if d else None


def parse_redirect(text: str) -> Optional[int]:
    m = re.search(r"(\d+(\.\d+)?)\s*,", text) or re.search(r"(?:Answer[^:\d]*:\s*)?\b([01])\b", text)
    if not m:
        return None
    v = float(m.group(1))
    return int(v) if v in (0.0, 1.0) else None


def parse_decycle(text: str, names: Names):
    """('Remove' | 'Reverse', x, y) with x, y variables, or None."""
    m = re.search(r"(Remove|Reverse)\s*:\s*([^\n]+)", text, re.IGNORECASE)
    if not m:
        return None
    parts = [p.strip().strip("*`'\"[]. ")
             for p in re.split(r"\s+and\s+", m.group(2).strip().strip("*`'\""), maxsplit=1)]
    if len(parts) != 2:
        return None
    x, y = names.var(parts[0]), names.var(parts[1])
    if x is None or y is None:
        return None
    return m.group(1).capitalize(), x, y


def _ask(chat: Chat, prompt: str, parser, stats: dict, key: str):
    """Parsed answer, or None when the LLM never gave a parsable one (counted in stats).

    Offline, an answer that never parsed was never cached, so a cache miss here is read as
    that failure; ``chat.stats["cache_misses"]`` records how often this happened.
    """
    try:
        return parser(chat(prompt, validate=lambda t: parser(t) is not None))
    except (LLMFailure, CacheMiss):
        stats[key] += 1
        return None


def _skeleton(data: np.ndarray, indep_test, problem: Problem, names: Names, chat: Chat, stats: dict,
              alpha: float):
    """Stable PC skeleton; CI tests with |p - alpha| < LLM_THRESHOLD are decided by the LLM."""
    from causallearn.graph.GraphClass import CausalGraph
    from causallearn.utils.PCUtils.Helper import append_value

    V = problem.variables
    d = data.shape[1]
    cg = CausalGraph(d, V)
    cg.set_ind_test(indep_test)
    depth = -1
    while cg.max_degree() - 1 > depth:
        depth += 1
        edge_removal = []
        with chat.parallel(f"ci-depth-{depth}"):
            for x in range(d):
                Neigh_x = cg.neighbors(x)
                if len(Neigh_x) < depth - 1:
                    continue
                for y in Neigh_x:
                    sepsets = set()
                    Neigh_x_noy = np.delete(Neigh_x, np.where(Neigh_x == y))
                    for S in combinations(Neigh_x_noy, depth):
                        p = cg.ci_test(x, y, S)
                        independent = p > alpha and (p - alpha) > LLM_THRESHOLD
                        if not independent and abs(p - alpha) < LLM_THRESHOLD:
                            stats["n_ci_llm"] += 1
                            score = _ask(chat, ci_prompt(problem, names, V[x], V[y], [V[s] for s in S]),
                                         parse_ci_score, stats, "n_ci_llm_failed")
                            independent = score is not None and score >= 0.5
                        if independent:
                            edge_removal.append((x, y))
                            edge_removal.append((y, x))
                            sepsets.update(S)
                    if (x, y) in edge_removal or not cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y]):
                        append_value(cg.sepset, x, y, tuple(sepsets))
                        append_value(cg.sepset, y, x, tuple(sepsets))
        for x, y in set(edge_removal):
            e = cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y])
            if e is not None:
                cg.G.remove_edge(e)
    return cg


def llm_cd(problem: Problem, chat: Chat, alpha: float = ALPHA) -> dict:
    """{"adj": DAG, diagnostics}."""
    from causallearn.utils.cit import CIT
    from causallearn.utils.PCUtils import Meek, UCSepset

    V = problem.variables
    names = Names(problem)
    df = problem.data
    discrete = problem.datatype == "discrete"
    if discrete:
        data = df.apply(lambda c: c.cat.codes if hasattr(c, "cat") else c).to_numpy(dtype=int)
    else:
        data = df.to_numpy(dtype=float)
    stats = {"ci_test": "chisq" if discrete else "fisherz", "n_ci_llm": 0, "n_ci_llm_failed": 0,
             "n_keep": 0, "n_flip": 0, "n_remove": 0, "n_edge_llm_failed": 0, "n_redirect_llm_failed": 0,
             "n_cycles": 0, "n_cycle_fallback": 0, "n_decycle_llm_failed": 0}

    cg = _skeleton(data, CIT(data, stats["ci_test"]), problem, names, chat, stats, alpha)
    cg = Meek.meek(UCSepset.uc_sepset(cg, 2))
    G = cg.G.graph              # G[j, i] = 1, G[i, j] = -1: i -> j; both -1: i -- j; both 1: i <-> j
    d = len(V)
    directed = [(i, j) for i in range(d) for j in range(d) if G[j, i] == 1 and G[i, j] == -1]
    undirected = [(i, j) for i in range(d) for j in range(i + 1, d)
                  if (G[i, j] == -1 and G[j, i] == -1) or (G[i, j] == 1 and G[j, i] == 1)]
    stats.update({"n_pc_directed": len(directed), "n_pc_undirected": len(undirected)})

    adj = np.zeros((d, d), dtype=int)
    with chat.parallel("orient"):
        for i, j in directed:
            choice = _ask(chat, edge_check_prompt(problem, names, V[i], V[j]), parse_edge_check, stats,
                          "n_edge_llm_failed") or "KEEP"
            stats[f"n_{choice.lower()}"] += 1
            if choice == "KEEP":
                adj[i, j] = 1
            elif choice == "FLIP":
                adj[j, i] = 1
        for i, j in undirected:
            val = _ask(chat, redirect_prompt(problem, names, V[i], V[j]), parse_redirect, stats,
                       "n_redirect_llm_failed")
            if val == 0:
                adj[j, i] = 1
            else:
                adj[i, j] = 1
    for _ in range(3 * d * d):
        try:
            cyc = nx.find_cycle(nx.DiGraph(adj))
        except nx.NetworkXNoCycle:
            break
        stats["n_cycles"] += 1
        nodes = [V[u] for u, _ in cyc]
        cycle = nodes + [nodes[0]]
        cyc_edges = {(V[u], V[w]) for u, w in cyc}
        ans = _ask(chat, decycle_prompt(problem, names, cycle), lambda t: parse_decycle(t, names), stats,
                   "n_decycle_llm_failed")
        applied = False
        if ans is not None:
            op, x, y = ans
            if (x, y) in cyc_edges or (y, x) in cyc_edges:
                u, w = (V.index(x), V.index(y)) if (x, y) in cyc_edges else (V.index(y), V.index(x))
                adj[u, w] = 0
                if op == "Reverse":
                    adj[w, u] = 1
                applied = True
        if not applied:
            stats["n_cycle_fallback"] += 1
            u, w = cyc[-1][:2]
            adj[u, w] = 0
    return {"adj": adj, **stats}
