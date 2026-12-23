"""Forward-chaining production rule engine with conflict resolution and audit log."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from caco_kg.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

Pattern = tuple[str, str, str]
Triple = tuple[str, str, str]


def _is_var(term: str) -> bool:
    return term.startswith("?")


@dataclass(frozen=True)
class Rule:
    """A production rule ``IF body_1 AND ... THEN head`` over triple patterns."""

    rule_id: str
    name: str
    body: tuple[Pattern, ...]
    head: Pattern
    priority: int = 1

    @property
    def specificity(self) -> int:
        """Number of conjunctive conditions (higher means more specific)."""
        return len(self.body)


@dataclass
class RuleFire:
    """Audit record for one matched rule instantiation."""

    rule_id: str
    bindings: dict[str, str]
    derived_triple: Triple


@dataclass
class InferenceResult:
    """Summary of a forward-chaining run."""

    rounds: int = 0
    total_fired: int = 0
    derived_triples: list[Triple] = field(default_factory=list)
    audit: list[RuleFire] = field(default_factory=list)
    elapsed_ms: float = 0.0


class RuleEngine:
    """Forward-chaining engine with specificity-priority conflict resolution.

    Derived facts are stored in a separate auxiliary fact set so multi-hop search
    hop semantics are never polluted by materialized shortcut edges.
    """

    def __init__(self, rules: list[Rule], max_partial_bindings: int = 30000) -> None:
        if max_partial_bindings <= 0:
            raise ValueError("max_partial_bindings must be positive")
        self.rules = list(rules)
        self.max_partial_bindings = max_partial_bindings

    @staticmethod
    def _resolve(term: str, binding: dict[str, str]) -> str:
        return binding[term] if _is_var(term) and term in binding else term

    def _candidate_facts(
        self,
        kg: KnowledgeGraph,
        s: str,
        r: str,
        extra_by_rel: dict[str, list[Triple]],
    ) -> list[Triple]:
        """Collect candidate triples given already-resolved subject and relation."""
        out: list[Triple] = []
        if not _is_var(s):
            for er, ev in kg.adj.get(s, []):
                if _is_var(r) or er == r:
                    out.append((s, er, ev))
            if not _is_var(r):
                for ts, tr, to in extra_by_rel.get(r, []):
                    if ts == s:
                        out.append((ts, tr, to))
            else:
                for triples in extra_by_rel.values():
                    out.extend(t for t in triples if t[0] == s)
            return out

        # Subject is an unbound variable: iterate graph adjacency plus derived facts
        for u, edges in kg.adj.items():
            for er, ev in edges:
                if _is_var(r) or er == r:
                    out.append((u, er, ev))
        if not _is_var(r):
            out.extend(extra_by_rel.get(r, []))
        else:
            for triples in extra_by_rel.values():
                out.extend(triples)
        return out

    def _match_pattern(
        self,
        kg: KnowledgeGraph,
        pattern: Pattern,
        binding: dict[str, str],
        extra_by_rel: dict[str, list[Triple]],
    ) -> list[dict[str, str]]:
        s, r, o = pattern
        s_res = self._resolve(s, binding)
        r_res = self._resolve(r, binding)

        results: list[dict[str, str]] = []
        for ts, tr, to in self._candidate_facts(kg, s_res, r_res, extra_by_rel):
            nb = dict(binding)
            ok = True
            for term, val in ((s, ts), (r, tr), (o, to)):
                if _is_var(term):
                    prev = nb.get(term)
                    if prev is not None and prev != val:
                        ok = False
                        break
                    nb[term] = val
                elif term != val:
                    ok = False
                    break
            if ok:
                results.append(nb)
        return results

    @staticmethod
    def _substitute(pattern: Pattern, binding: dict[str, str]) -> Triple:
        return (
            RuleEngine._resolve(pattern[0], binding),
            RuleEngine._resolve(pattern[1], binding),
            RuleEngine._resolve(pattern[2], binding),
        )

    def forward_chain(
        self,
        kg: KnowledgeGraph,
        max_rounds: int = 6,
    ) -> InferenceResult:
        """Run forward chaining until fixpoint or ``max_rounds`` is reached."""
        start = time.perf_counter()
        extra_by_rel: dict[str, list[Triple]] = defaultdict(list)
        derived_set: set[Triple] = set()
        result = InferenceResult()
        triggered: set[tuple[str, tuple[tuple[str, str], ...]]] = set()

        for round_idx in range(1, max_rounds + 1):
            agenda: list[tuple[tuple[int, int, int], int, Rule, dict[str, str]]] = []
            for r_idx, rule in enumerate(self.rules):
                bindings_list = [{}]
                for pattern in rule.body:
                    next_bindings: list[dict[str, str]] = []
                    for b in bindings_list:
                        next_bindings.extend(
                            self._match_pattern(kg, pattern, b, extra_by_rel)
                        )
                    if len(next_bindings) > self.max_partial_bindings:
                        logger.warning(
                            "Rule %s partial bindings capped at %d",
                            rule.rule_id,
                            self.max_partial_bindings,
                        )
                        next_bindings = next_bindings[: self.max_partial_bindings]
                    bindings_list = next_bindings
                    if not bindings_list:
                        break
                for b in bindings_list:
                    key = (rule.rule_id, tuple(sorted(b.items())))
                    if key in triggered:
                        continue
                    triggered.add(key)
                    order = (-rule.specificity, -rule.priority, r_idx)
                    agenda.append((order, r_idx, rule, b))

            if not agenda:
                result.rounds = round_idx - 1
                break

            agenda.sort(key=lambda item: item[0])
            added_this_round = 0
            for _, _, rule, b in agenda:
                dt = self._substitute(rule.head, b)
                result.audit.append(RuleFire(rule.rule_id, dict(b), dt))
                result.total_fired += 1
                if dt not in derived_set:
                    derived_set.add(dt)
                    extra_by_rel[dt[1]].append(dt)
                    result.derived_triples.append(dt)
                    added_this_round += 1
            result.rounds = round_idx
            if added_this_round == 0:
                break

        result.elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "Rule engine finished: rounds=%d, fired=%d, new_facts=%d, %.2f ms",
            result.rounds,
            result.total_fired,
            len(result.derived_triples),
            result.elapsed_ms,
        )
        return result


def default_domain_rules() -> list[Rule]:
    """Academic-domain production rules used for verification and auditing."""
    return [
        Rule(
            "R_inv_wrote",
            "Inverse authorship",
            (("?p", "authored_by", "?a"),),
            ("?a", "wrote", "?p"),
            priority=10,
        ),
        Rule(
            "R_author_country",
            "Researcher institution country",
            (("?a", "affiliated_with", "?i"), ("?i", "located_in", "?c")),
            ("?a", "works_in_country", "?c"),
            priority=8,
        ),
        Rule(
            "R_topic_field",
            "Topic broader field",
            (("?t", "in_subfield", "?s"), ("?s", "in_field", "?f")),
            ("?t", "belongs_to_field", "?f"),
            priority=7,
        ),
        Rule(
            "R_coauthor",
            "Co-authorship relation",
            (("?p", "authored_by", "?a1"), ("?p", "authored_by", "?a2")),
            ("?a1", "co_author_with", "?a2"),
            priority=3,
        ),
    ]


def match_rules_to_dict(inf: InferenceResult) -> dict[str, Any]:
    """Convert inference result to a JSON-friendly summary."""
    return {
        "rounds": inf.rounds,
        "total_fired": inf.total_fired,
        "num_new_facts": len(inf.derived_triples),
        "elapsed_ms": round(inf.elapsed_ms, 3),
        "derived_sample": [
            {"s": t[0], "r": t[1], "o": t[2], "src": "rule"}
            for t in inf.derived_triples[:30]
        ],
    }
