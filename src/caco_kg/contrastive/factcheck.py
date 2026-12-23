"""Fact-consistency verification for KG paths and generated RAG answers."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher
from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.qa.schema import RELATION_END_TYPE, RELATION_START_TYPE, RELATION_TEXT
from caco_kg.utils import char_bigram_dice, normalize_text, word_tokens

logger = logging.getLogger(__name__)


@dataclass
class FactCheckResult:
    """Result of fact-consistency verification."""

    passed: bool
    score: float
    issues: list[str] = field(default_factory=list)
    checks: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to JSON dictionary."""
        return {
            "passed": self.passed,
            "score": round(float(self.score), 4),
            "issues": list(self.issues),
            "checks": {k: round(float(v), 4) for k, v in self.checks.items()},
        }


def verify_path_edges(
    kg: KnowledgeGraph, nodes: Sequence[str]
) -> tuple[bool, list[str], list[str]]:
    """Verify each consecutive pair in ``nodes`` is connected by an edge in ``kg``."""
    issues: list[str] = []
    provenance: list[str] = []
    if len(nodes) < 2:
        return False, ["empty_or_singleton_path"], []
    for u, v in zip(nodes[:-1], nodes[1:], strict=False):
        rels = [r for r, w in kg.adj.get(u, []) if w == v]
        if not rels:
            issues.append(f"missing_edge:{u}->{v}")
            provenance.append("missing")
        else:
            # Prefer non-inverse explicit relation for provenance reporting
            rels_sorted = sorted(
                rels, key=lambda r: (kg.get_provenance(u, r, v) != "asserted", r)
            )
            provenance.append(kg.get_provenance(u, rels_sorted[0], v))
    return len(issues) == 0, issues, provenance


def find_path_relations(kg: KnowledgeGraph, nodes: Sequence[str]) -> list[str]:
    """Choose relation labels along path consistent with intended next step order."""
    rels: list[str] = []
    for u, v in zip(nodes[:-1], nodes[1:], strict=False):
        options = [r for r, w in kg.adj.get(u, []) if w == v]
        rels.append(sorted(options)[0] if options else "unknown")
    return rels


def check_kg_path(
    kg: KnowledgeGraph,
    query_text: str,
    nodes: Sequence[str],
    answer_type: str,
    expected_hop: int,
    encoder: ContrastiveEncoder | None = None,
    bridge_text: str | None = None,
    inferred_rel_seq: Sequence[str] | None = None,
    min_intent_sim: float = -0.15,
    min_anchor_overlap: float = 0.25,
) -> FactCheckResult:
    """Fact-consistency verification for a candidate KG reasoning path.

    Four independent checks are combined:
    1. Graph validity: every edge exists in the KG (asserted or ontology/rule
    materialized).
    2. Structural signature: path length equals ``expected_hop``, start type matches
    schema
       of first relation (when relation sequence known), and terminal node type equals
       ``answer_type``.
    3. Relation-intent consistency: similarity between question text and concatenated
       relation semantics of the traversed edges (in contrastive space when encoder
       given).
    4. Bridge surface grounding: when question explicitly names a bridge entity string,
       that surface name must actually appear along the path nodes (independent of the
       potentially noisy upstream entity-linker IDs).

    The verifier NEVER accesses ``item.gold_answers`` or ground-truth labels.
    """
    issues: list[str] = []
    if len(nodes) != expected_hop + 1:
        issues.append("hop_count_mismatch")
        return FactCheckResult(False, 0.0, issues, {"hop_ok": 0.0})

    ok_edges, edge_issues, prov = verify_path_edges(kg, nodes)
    if not ok_edges:
        issues.extend(edge_issues)
        return FactCheckResult(False, 0.0, issues, {"edge_valid": 0.0})

    if kg.node_type(nodes[-1]) != answer_type:
        issues.append("answer_type_mismatch")
        return FactCheckResult(False, 0.1, issues, {"edge_valid": 1.0, "type_ok": 0.0})

    rels = (
        list(inferred_rel_seq)
        if inferred_rel_seq is not None
        else find_path_relations(kg, nodes)
    )
    rel_text_concat = " ".join(RELATION_TEXT.get(r, r) for r in rels)
    intent_sim = 1.0
    if encoder is not None:
        qv = encoder.encode_queries([query_text])[0]
        dv = encoder.encode_docs([rel_text_concat])[0]
        intent_sim = float(np.dot(qv, dv))
    else:
        intent_sim = char_bigram_dice(query_text, rel_text_concat)

    schema_score = 0.0
    for depth, rel in enumerate(rels):
        if rel in RELATION_START_TYPE:
            u_t = kg.node_type(nodes[depth])
            v_t = kg.node_type(nodes[depth + 1])
            s_ok = (u_t == RELATION_START_TYPE[rel]) or (depth > 0)
            v_ok = v_t == RELATION_END_TYPE[rel]
            schema_score += 1.0 if (s_ok and v_ok) else 0.0

    # Anchor grounding on surface strings (independent of upstream linker IDs)
    anchor_score = 1.0
    if bridge_text:
        path_names = " ".join(kg.name(n) for n in nodes[1:])
        anchor_score = char_bigram_dice(bridge_text, path_names)
        if normalize_text(bridge_text) in normalize_text(path_names):
            anchor_score = 1.0
        if anchor_score < min_anchor_overlap:
            issues.append(f"bridge_grounding_low:{anchor_score:.2f}")

    if intent_sim < min_intent_sim:
        issues.append(f"intent_mismatch:{intent_sim:.3f}")

    combined = (
        0.45 * max(0.0, min(1.0, (intent_sim + 1.0) / 2.0))
        + 0.35 * anchor_score
        + 0.20 * (1.0 - len(set(prov) - {"asserted"}) * 0.05)
    )
    checks = {
        "edge_valid": 1.0,
        "type_ok": 1.0,
        "intent_sim": intent_sim,
        "anchor_overlap": anchor_score,
        "schema_ratio": schema_score / max(1, len(rels)),
        "inferred_edges_ratio": sum(1 for p in prov if p != "asserted")
        / max(1, len(prov)),
    }
    passed = bool(
        ok_edges and intent_sim >= min_intent_sim and anchor_score >= min_anchor_overlap
    )
    return FactCheckResult(passed, combined, issues, checks)


ABSTAIN_PATTERNS = re.compile(
    r"(证据不足|无法确定|不知道|资料不足|没有足够|无法回答|i don't know|"
    r"not enough information|"
    r"insufficient information|cannot determine|unknown|unanswerable|no information)",
    re.IGNORECASE,
)


def is_abstention(text: str) -> bool:
    """Return True if model output explicitly declines to assert an answer."""
    t = (text or "").strip()
    if not t:
        return True
    return bool(ABSTAIN_PATTERNS.search(t))


def content_overlap_ratio(answer: str, reference: str) -> float:
    """Fraction of answer content tokens covered by the reference text."""
    ans_toks = [
        t for t in word_tokens(normalize_text(answer)) if len(t) >= 2 or ord(t[0]) > 127
    ]
    if not ans_toks:
        norm_a = normalize_text(answer).replace(" ", "")
        return (
            1.0
            if norm_a and norm_a in normalize_text(reference).replace(" ", "")
            else 0.0
        )
    ref_norm = normalize_text(reference).replace(" ", "")
    ref_tok_set = set(word_tokens(normalize_text(reference)))
    hit = sum(1 for t in ans_toks if t in ref_tok_set or t in ref_norm)
    return hit / len(ans_toks)


def check_text_support(
    query_text: str,
    answer_text: str,
    reference_texts: Sequence[str],
    encoder: ContrastiveEncoder | None = None,
    hasher: TextHasher | None = None,
    min_overlap: float = 0.5,
    min_semantic_sim: float = 0.05,
) -> FactCheckResult:
    """Verify whether a generated answer is supported by the retrieved references.

    Uses lexical span coverage (answer tokens appearing in reference passages) together
    with contrastive semantic consistency between the question-answer pair and the best
    supporting passage. Never uses gold labels — only retrieved references and the
    candidate generated answer.
    """
    if is_abstention(answer_text):
        return FactCheckResult(True, 1.0, [], {"abstained": 1.0})

    clean_answer = clean_generated_answer(answer_text)
    joined_ref = "\n".join(reference_texts)
    if not joined_ref.strip():
        return FactCheckResult(False, 0.0, ["no_retrieved_reference"], {"overlap": 0.0})

    overlap = content_overlap_ratio(clean_answer, joined_ref)
    norm_ans = normalize_text(clean_answer)
    norm_ref = normalize_text(joined_ref)
    substring_hit = bool(norm_ans and norm_ans in norm_ref)

    best_sem = 0.0
    if reference_texts:
        if encoder is not None:
            qv = encoder.encode_queries([f"{query_text} {clean_answer}"])[0]
            dvs = encoder.encode_docs(list(reference_texts))
            sims = dvs @ qv
            best_sem = float(np.max(sims))
        else:
            h = hasher or TextHasher()
            qv = h.encode(f"{query_text} {clean_answer}")
            dvs = h.encode_batch(list(reference_texts))
            best_sem = float(np.max(dvs @ qv))

    issues: list[str] = []
    if not (overlap >= min_overlap or substring_hit):
        issues.append(f"low_lexical_support:{overlap:.2f}")
    if best_sem < min_semantic_sim and not substring_hit:
        issues.append(f"low_semantic_consistency:{best_sem:.3f}")

    passed = len(issues) == 0
    score = 0.6 * min(1.0, overlap) + 0.4 * max(0.0, min(1.0, best_sem))
    return FactCheckResult(
        passed,
        score,
        issues,
        {
            "lexical_overlap": overlap,
            "substring_hit": 1.0 if substring_hit else 0.0,
            "semantic_sim": best_sem,
        },
    )


def clean_generated_answer(text: str) -> str:
    """Extract concise answer span from model JSON or free-form text."""
    t = (text or "").strip()
    if t.startswith("{") and '"answer"' in t:
        import json

        try:
            obj = json.loads(t)
            if isinstance(obj.get("answer"), str):
                t = obj["answer"]
        except (ValueError, json.JSONDecodeError) as exc:
            logger.debug(
                "Generated text was not strict JSON, stripping prefix only: %s", exc
            )
    t = re.sub(r"^(answer|答案|回答)\s*[:：]\s*", "", t, flags=re.IGNORECASE)
    t = t.strip().strip('"').strip("'").strip("。").strip(".")
    return t
