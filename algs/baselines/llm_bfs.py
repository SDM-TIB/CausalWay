"""LLM-BFS: "Efficient Causal Graph Discovery Using Large Language Models" (Jiralerspong et al., 2024).

1. One conversation per instance. The first user turn lists the variables with their KG
   evidence and asks for the variables no other variable affects (the BFS roots).
2. Breadth-first search: for each visited variable, ask in the same conversation, given the
   graph built so far, which variables it causes; unvisited children join the frontier.
3. ``include_statistics=True``: each expansion prompt also gives the Pearson correlations of
   the visited variable with the others. Only numeric columns are used, so continuous data
   get statistics and categorical data do not (then the conversation, and hence the
   answer, is identical on every sample of a dataset).

Answers must be inside <Answer>...</Answer>; a missing tag is re-asked once per try in a
side turn that is not kept in the history, up to 3 tries, after which the answer is empty.
The output may contain cycles: the method never enforces acyclicity.

Parallelism: none. Every request carries the conversation so far, including the previous
answer, so each call is its own round (the Chat's default). This is a property of the
method, not of the port.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .chat import Chat
from .problem import Names, Problem

__all__ = ["llm_bfs"]

RETRY_PROMPT = 'Please provide your answer within <Answer>...</Answer> tags, with variable names separated by ", ".'
PROMPT_FORMAT = ('Think step by step. Then, provide your final answer (variable names only) within the tags '
                 '<Answer>...</Answer>, seperated by ", ". ')
PROMPT_INIT = ('Now you are going to use the data to construct a causal graph. You will start with identifying '
               'the variable(s) that are unaffected by any other variables.\n' + PROMPT_FORMAT)


def _first_message_history(domain: str) -> List[dict]:
    return [
        {"role": "system", "content": f"You are an expert on {domain}."},
        {"role": "user", "content": f"You are a helpful assistant to experts in {domain} research. "
                                    "Our goal is to construct a causal graph between the following variables.\n"},
    ]


def _data_prompt(to_visit: str, corr, names: Names) -> str:
    if corr is None or to_visit not in corr.columns:
        return ""
    prompt = (f"Addtionally, the Pearson correlation coefficient between {names[to_visit]} and other variables "
              "are as follows:\n")
    for var in corr:
        if var == to_visit:
            continue
        prompt += f"{names[var]}: {corr[var][to_visit]:.2f}\n"
    return prompt


def _has_answer(text: str) -> bool:
    return "<Answer>" in text and "</Answer>" in text


def _parse(text: str, names: Names) -> List[str]:
    raw = text.split("<Answer>")[-1].split("</Answer>")[0]
    out = []
    for tok in raw.replace("\n", ",").split(","):
        var = names.var(tok.strip().strip("`'\"*. "))
        if var is not None and var not in out:
            out.append(var)
    return out


def _query_and_parse(history: List[dict], chat: Chat, names: Names, stats: dict, max_tries: int = 3):
    """Ask, commit the answer to the history, return the parsed variables.

    A try is the question plus, if the answer has no <Answer> tag, one format reminder.
    Tries 2 and 3 are new requests (the try number enters the cache key only). If no try
    gives an <Answer>, "<Answer></Answer>" is committed and counted as a parse failure.
    """
    for t in range(1, max_tries + 1):
        answer = chat(history, attempt=t)
        if _has_answer(answer):
            history.append({"role": "assistant", "content": answer})
            return _parse(answer, names)
        stats["format_retries"] += 1
        retry = chat(history + [{"role": "assistant", "content": answer},
                                {"role": "user", "content": RETRY_PROMPT}], attempt=t)
        if _has_answer(retry):
            history.append({"role": "assistant", "content": retry})
            return _parse(retry, names)
    stats["parse_failures"] += 1
    history.append({"role": "assistant", "content": "<Answer></Answer>"})
    return []


def _known_graph(predict_graph: Dict[str, List[str]], names: Names) -> str:
    return "".join(f"{names[head]} causes " + ", ".join(names[t] for t in tails) + "\n"
                   for head, tails in predict_graph.items() if tails)


def llm_bfs(problem: Problem, chat: Chat, include_statistics: bool = True) -> dict:
    """{"adj": adjacency (may be cyclic), diagnostics}."""
    df = problem.data
    nodes = problem.variables
    names = Names(problem)
    corr = df.select_dtypes(include="number").corr() if include_statistics else None
    stats = {"format_retries": 0, "parse_failures": 0}

    history = _first_message_history(problem.domain)
    for var in nodes:
        history[1]["content"] += f"{problem.line(names, var)}\n"
    history[1]["content"] += PROMPT_INIT

    independent = _query_and_parse(history, chat, names, stats)
    unvisited = [v for v in nodes if v not in independent]
    frontier: List[str] = []
    predict_graph: Dict[str, List[str]] = {}

    def expand(to_visit: str, first_pass: bool) -> None:
        prompt = "Given " + ", ".join(names[v] for v in independent) + " is(are) not affected by any other variable"
        if first_pass and not predict_graph:
            prompt += ".\n"
        else:
            prompt += " and the following causal relationships.\n" + _known_graph(predict_graph, names)
        prompt += f"Select variables that are caused by {names[to_visit]}.\n"
        prompt += _data_prompt(to_visit, corr, names)
        prompt += PROMPT_FORMAT
        history.append({"role": "user", "content": prompt})
        answer = [v for v in _query_and_parse(history, chat, names, stats) if v not in independent]
        predict_graph[to_visit] = answer
        for v in answer:
            if v in unvisited and v not in frontier:
                frontier.append(v)

    for to_visit in independent:
        expand(to_visit, first_pass=True)
    while frontier:
        to_visit = frontier.pop(0)
        unvisited.remove(to_visit)
        expand(to_visit, first_pass=False)

    adj = np.zeros((len(nodes), len(nodes)), dtype=int)
    for head, tails in predict_graph.items():
        for tail in tails:
            if tail != head:
                adj[nodes.index(head), nodes.index(tail)] = 1
    return {"adj": adj, "n_roots": len(independent), "n_turns": sum(m["role"] == "user" for m in history),
            "n_unvisited": len(unvisited), "statistics": corr is not None and not corr.empty, **stats}
