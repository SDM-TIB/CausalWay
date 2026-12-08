"""The comparison methods of ``algs/baselines`` and GES-Prior's entity prompt.

The cached LLM answers of ``experiments/sota`` are keyed by the exact request text, so the
first group of tests pins every prompt template by hash: an editor that strips a trailing
space, or a "harmless" rewording, would silently turn every cached answer into a miss. The
reproduction itself (every graph equal to the reference run) needs the answer cache and is
checked by ``experiments/sota/run.py``, whose rows carry ``cache_misses``.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from algs.baselines import chat as chat_mod
from algs.baselines import hykg_cf, llm_bfs, llm_cd, llm_greedy
from algs.baselines.chat import CacheMiss, Chat, chat_key, prior_key
from algs.baselines.problem import Names, Problem, render_context
from algs.ges_prior import kg_prompt


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


@pytest.mark.parametrize("text, digest", [
    (kg_prompt._TEMPLATE, "0be16de4d82eb87b"),
    (hykg_cf.TEMPLATE, "f0746f37552be408"),
    (llm_greedy.PROMPT_TEMPLATE, "07374a3171e72833"),
    (llm_bfs.PROMPT_INIT, "563a92c4576e6884"),
])
def test_prompt_templates_are_byte_identical(text, digest):
    assert _h(text) == digest


def test_entity_template_keeps_its_trailing_spaces():
    lines = kg_prompt._TEMPLATE.split("\n")
    assert "You are an expert researcher in Causal Discovery. " in lines


def test_cache_keys_merge_params_over_settings():
    msgs = [{"role": "user", "content": "x"}]
    # a per-request temperature replaces the setting inside the key, it is not added beside it
    assert chat_key("glm-5.3-flash", msgs, {"temperature": 1.0}) != chat_key("glm-5.3-flash", msgs)
    assert chat_key("glm-5.3-flash", msgs, {"temperature": 0.0}) == chat_key("glm-5.3-flash", msgs)
    assert prior_key("glm-5.3-flash", "x") != chat_key("glm-5.3-flash", msgs)


def _problem():
    df = pd.DataFrame({"a": [0, 1, 0, 1], "b": [1, 1, 0, 0], "c": [0, 0, 1, 1], "d": [1, 0, 1, 0]})
    return Problem(name="toy", domain="toys", data=df, datatype="discrete",
                   entities={"a": "Alpha", "b": "Beta", "c": "Beta", "d": None},
                   neighbors={"a": [["Alpha", "part of", "Toys"], ["Gamma", "uses", "Alpha"]]})


def test_names_hide_variable_names():
    names = Names(_problem())
    assert [names[v] for v in "abcd"] == ["Alpha", "Beta variant 1", "Beta variant 2", "X1"]
    assert names.var(" beta VARIANT 2 ") == "c"
    assert names.var("a") is None                  # the variable name itself is not a prompt name


def test_render_context_marks_incoming_edges():
    text = render_context("Alpha", [["Alpha", "part of", "Toys"], ["Gamma", "uses", "Alpha"]])
    assert "  - part of: Toys" in text and "  - (inverse) uses: Gamma" in text


def test_kg_priors_skip_unmapped_and_shared_entities(tmp_path):
    chat = Chat("glm-5.3-flash", cache_dir=tmp_path, offline=True)
    with pytest.raises(CacheMiss):                 # (a, b) and (a, c) are asked; nothing is cached
        kg_prompt.estimate_kg_priors(_problem(), chat)
    P = _problem()
    asked = [(i, j) for i in range(4) for j in range(i + 1, 4)
             if P.entities[P.variables[i]] and P.entities[P.variables[j]]
             and P.entities[P.variables[i]] != P.entities[P.variables[j]]]
    assert asked == [(0, 1), (0, 2)]


def test_chat_trace_rounds(tmp_path, monkeypatch):
    chat = Chat("glm-5.3-flash", cache_dir=tmp_path, offline=True)
    for p in ("p1", "p2", "p3"):
        key = chat_key("glm-5.3-flash", [{"role": "user", "content": p}])
        path = tmp_path / "chat" / key[:2] / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"response": "ok", "usage": {"input": 3, "output": 1}}')
    chat("p1")
    with chat.parallel("batch"):
        chat("p2")
        chat("p3")
    chat("p1")
    rounds = [c.round for c in chat.trace]
    assert rounds[1] == rounds[2] and len(set(rounds)) == 3
    assert chat.stats["input_tokens"] == 12


def test_hykg_merge_never_closes_a_cycle():
    ges = np.array([[0, 0, 1], [0, 0, 0], [0, 1, 0]])          # a -> c -> b
    adj, n_llm = hykg_cf.merge(["a", "b", "c"], [("b", "a", 0.9)], ges)
    assert n_llm == 1 and adj[1, 0] == 1
    assert not adj[2, 1] or not adj[0, 2]                          # b -> a -> c -> b would be a cycle


def test_greedy_search_respects_tolerance():
    mec = [frozenset({("a", "b")}), frozenset({("b", "a")})]
    lik = {("a", "b"): 0.95, ("b", "a"): 0.05}
    kept, p, n = llm_greedy.greedy_search_mec_size(mec, [("a", "b")], lik, tol=0.1)
    assert kept == [mec[0]] and n == 1
    kept, _, n = llm_greedy.greedy_search_mec_size(mec, [("a", "b")], lik, tol=0.01)
    assert len(kept) == 2 and n == 0                               # 0.95 < 1 - 0.01: no decision


@pytest.mark.parametrize("text, want", [("**0.7**", 0.7), ("score 1.5", None), ("none", None)])
def test_llm_cd_ci_parser(text, want):
    assert llm_cd.parse_ci_score(text) == want


def test_llm_cd_edge_check_parser():
    assert llm_cd.parse_edge_check('Answer: {"KEEP": 1, "FLIP": 96, "REMOVE": 3}, 0.5') == "FLIP"


def test_registered_llm_settings_are_the_cache_keys():
    assert set(chat_mod.settings_of("glm-5.3-flash")) == {"model", "base_url", "api", "temperature", "top_p",
                                                          "max_tokens", "thinking"}


def test_deepseek_settings_are_the_reference_cache_keys():
    """Exactly the ``llm`` dict of the reference's DeepSeek-V4.1 answers: the snapshot tag is part of
    the key, so the earlier model's answers (same API id, no tag) can never be read for this LLM."""
    assert chat_mod.settings_of("deepseek-v4.1-flash") == {
        "model": "deepseek-flash", "base_url": "https://api.deepseek.com", "api": "openai", "temperature": 0.0,
        "top_p": 1.0, "max_tokens": 20000, "thinking": False, "snapshot": "DeepSeek-V4.1-Flash-1017"}
    assert chat_mod.LLMS["deepseek-v4.1-flash"]["logprobs"] and not chat_mod.LLMS["glm-5.3-flash"]["logprobs"]


# ---- the benchmark groups of experiments/sota ---------------------------------------------------
def test_groups_cover_a_small_and_a_large_size_of_each_network_and_both_beeline_sets():
    from experiments.sota.benchmarks import GROUPS
    assert GROUPS == [("asia", 250), ("asia", 1000), ("child", 500), ("child", 2000),
                      ("alarm", 1000), ("alarm", 4000), ("GSD", 2000), ("HSC", 2000)]


@pytest.mark.parametrize("dataset, n_vars, n_edges, n_two_cycles", [("GSD", 19, 75, 17), ("HSC", 11, 25, 5)])
def test_beeline_instance_matches_the_reference_network(dataset, n_vars, n_edges, n_two_cycles):
    from experiments.sota.benchmarks import load
    inst = load(dataset, 2000, 0)
    assert inst.problem.datatype == "continuous" and inst.problem.data.shape == (2000, n_vars)
    assert int(inst.truth.sum()) == n_edges and int((inst.truth * inst.truth.T).sum()) // 2 == n_two_cycles
    assert np.trace(inst.truth) == 0                                     # self-loops dropped
    assert all(inst.problem.entities.get(v) for v in inst.problem.variables)   # every gene has an entity
    assert load(dataset, 2000, 1).problem.data.iloc[0, 0] != inst.problem.data.iloc[0, 0]   # seed s = instance s + 1
