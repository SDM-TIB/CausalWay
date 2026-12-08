"""What an LLM-based discovery method is given: data, prompt names, and per-variable KG evidence.

The LLM never sees a benchmark's variable names (``tub``, ``HYPOVOLEMIA``), which can
trigger a graph the model memorised. Every prompt names a variable by the label of
the knowledge-graph entity it is linked to (:class:`Names`), and the evidence for a
variable is that entity's KG triples, rendered by :func:`render_context`. GES-Prior's
"context" prompt (``algs/ges_prior/kg_prompt.py``) and every baseline use the same
rendering, so the methods compete on how they *use* the same knowledge.

Two naming edge cases, decided before any result was seen:

* several variables linked to one entity (two isoforms of a gene) become
  "<label> variant 1", "<label> variant 2"; GES-Prior gives such pairs no prior,
  since the KG cannot tell them apart;
* a variable with no entity becomes an anonymous "X1", "X2", ... and has no
  evidence; GES-Prior gives its pairs no prior at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

__all__ = ["Problem", "Names", "render_context", "NO_KG_ENTITY", "NO_KG_CONTEXT"]

NO_KG_ENTITY = "(no entity in the knowledge graph)"
NO_KG_CONTEXT = "(no information about this entity in the knowledge graph)"

Triple = List[str]


def _wrap(entity: str) -> str:
    return f"`{entity}`"


def render_context(entity: str, triples: List[Triple]) -> str:
    """KG triples of one entity, grouped by predicate; incoming edges marked "(inverse)"."""
    if not triples:
        return f"Context of entity {_wrap(entity)}: {NO_KG_CONTEXT}"
    grouped: Dict[str, List[str]] = {}
    for s, p, o in triples:
        if o == entity and s.lower() != entity.lower():     # incoming edge
            grouped.setdefault(f"(inverse) {p}", []).append(s)
        else:
            grouped.setdefault(p, []).append(o)
    lines = [f"Context of entity {_wrap(entity)}:"]
    lines += [f"  - {p}: {', '.join(objs)}" for p, objs in grouped.items()]
    return "\n".join(lines)


@dataclass
class Problem:
    """One discovery instance as the methods see it.

    ``name`` identifies the dataset (it seeds LLM-greedy's choice of verb, so it must
    stay stable); ``datatype`` is "discrete" or "continuous" and picks the CI test and
    the base score.
    """

    name: str
    domain: str
    data: pd.DataFrame
    datatype: str
    entities: Dict[str, Optional[str]]                 # variable -> KG entity label (None: unmapped)
    neighbors: Dict[str, List[Triple]] = field(default_factory=dict)   # variable -> its entity's triples

    @property
    def variables(self) -> List[str]:
        return list(self.data.columns)

    @property
    def score(self) -> str:
        return "bic-d" if self.datatype == "discrete" else "bic-g"

    def context(self, var: str) -> str:
        """The KG evidence of a variable (its entity's triples), or NO_KG_ENTITY."""
        ent = self.entities.get(var)
        if not ent:
            return NO_KG_ENTITY
        return render_context(ent, self.neighbors.get(var, []))

    def has_context(self, var: str) -> bool:
        return bool(self.entities.get(var)) and bool(self.neighbors.get(var))

    def line(self, names: "Names", var: str) -> str:
        """"name: evidence" of a variable, as the baselines list it."""
        return f"{names[var]}: {self.context(var)}"


class Names:
    """Prompt name of every variable, and the way back from a name in an answer.

    ``names[var]`` is the name the LLM sees; ``names.var(text)`` maps a name it wrote
    back to the variable (case-insensitive), or None.
    """

    def __init__(self, problem: Problem):
        V = problem.variables
        ents = [problem.entities.get(v) for v in V]
        count: Dict[str, int] = {}
        for e in ents:
            if e:
                count[e.lower()] = count.get(e.lower(), 0) + 1
        seen: Dict[str, int] = {}
        k_anon, self.of = 0, {}
        for v, e in zip(V, ents):
            if not e:
                k_anon += 1
                self.of[v] = f"X{k_anon}"
            elif count[e.lower()] > 1:
                seen[e.lower()] = seen.get(e.lower(), 0) + 1
                self.of[v] = f"{e} variant {seen[e.lower()]}"
            else:
                self.of[v] = e
        self._var = {n.lower(): v for v, n in self.of.items()}
        if len(self._var) != len(V):
            raise ValueError(f"prompt names are not unique: {self.of}")

    def __getitem__(self, var: str) -> str:
        return self.of[var]

    def var(self, name: str) -> Optional[str]:
        return self._var.get(name.strip().lower())
