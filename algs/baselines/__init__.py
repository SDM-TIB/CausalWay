"""Comparison methods for the GES-Prior experiments (``experiments/sota``).

Four LLM-based causal-discovery methods and three data-driven ones, ported so
that every number in the comparison is produced by code in this repository:

    llm_bfs      LLM-BFS     (Jiralerspong et al., 2024)  one conversation, breadth-first
    hykg_cf      HyKG-CF     one LLM edge list merged with the GES DAG
    llm_greedy   LLM-greedy  (Long et al., 2023)          LLM as an imperfect expert inside the MEC
    llm_cd       LLM-CD      (Du et al., KDD 2025)        PC with LLM-decided tests and edge checks
    data_driven  PC, NOTEARS, DAG-GNN with a tunable threshold

Like ``algs/ges_prior`` these modules do not know about RDF: a method receives
a :class:`problem.Problem` (data, variable names as the prompt shows them, and
per-variable text evidence) and a :class:`chat.Chat`. The Chat is what makes the
comparison reproducible and timeable: every answer is cached on disk under a key
of (LLM settings, request), and every call is recorded in a trace together with
the *round* it belongs to, i.e. the set of calls that do not wait for each
other's answers (``chat.py`` explains how the rounds turn into a wall-clock
bound for parallel querying).

The prompts are kept byte for byte as they were when the cached answers were
collected; a changed prompt is a cache miss, which the offline runner reports
instead of silently re-querying.
"""
