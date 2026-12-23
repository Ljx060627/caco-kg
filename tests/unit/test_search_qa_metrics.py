"""Unit tests for search kernels, heuristic features, QA schema and metrics."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_pattern_items

from caco_kg.eval.metrics import (
    auc_score,
    expected_calibration_error,
    retrieval_metrics,
    text_f1_em,
)
from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.llm.simulator import SimulatedGuidance
from caco_kg.qa.benchmark import (
    compose_answer_set,
    find_witness_path,
    split_by_start_entity,
    verify_no_entity_leakage,
)
from caco_kg.qa.schema import PATTERNS, TRAVERSABLE_RELATIONS, pattern_by_id
from caco_kg.qa.verbalizer import verbalize_path
from caco_kg.search.heuristics import SearchContext
from caco_kg.search.kernels import (
    build_feature_vector,
    legal_actions,
    run_astar,
    run_bfs,
    run_mcts,
)


def _ctx(kg: KnowledgeGraph, **kw) -> SearchContext:
    defaults = dict(
        kg=kg,
        qid="q_test",
        question_text="论文《PaperTitle_0》引用的论文《PaperTitle_3》发表在哪个会议或期刊？",
        start_id="P0",
        answer_type="Venue",
        max_hop=2,
        bridge_text="PaperTitle_3",
        max_expansions=60,
    )
    defaults.update(kw)
    return SearchContext(**defaults)


def test_schema_patterns_and_composition(mini_kg: KnowledgeGraph) -> None:
    assert len(PATTERNS) == 10
    for p in PATTERNS:
        assert p.hop == len(p.relations)
        assert set(p.relations) <= TRAVERSABLE_RELATIONS
        assert 2 <= p.hop <= 4
    assert pattern_by_id("T1").hop == 2
    with pytest.raises(KeyError):
        pattern_by_id("T999")
    ans = compose_answer_set(mini_kg, "P0", ("cites", "published_in"))
    assert len(ans) >= 1
    assert all(mini_kg.node_type(a) == "Venue" for a in ans)
    wp = find_witness_path(mini_kg, "P0", ("cites", "published_in"))
    assert len(wp) == 3 and wp[0] == "P0" and wp[-1] in ans


def test_verbalizer_outputs_bilingual_explanations(mini_kg: KnowledgeGraph) -> None:
    from caco_kg.contrastive.factcheck import find_path_relations

    wp = find_witness_path(mini_kg, "P0", ("cites", "published_in"))
    rels = find_path_relations(mini_kg, wp)
    prov = [
        mini_kg.get_provenance(a, r, b)
        for a, r, b in zip(wp[:-1], rels, wp[1:], strict=True)
    ]
    out = verbalize_path(mini_kg, wp, prov)
    assert isinstance(out, dict) and len(out) >= 1
    joined = " ".join(str(v) for v in out.values())
    assert mini_kg.name(wp[0]) in joined


def test_legal_actions_respects_types_and_simple_path(mini_kg: KnowledgeGraph) -> None:
    ctx = _ctx(mini_kg)
    acts = legal_actions(ctx, "P0", ("P0",))
    assert acts
    for rel, v in acts:
        assert rel in TRAVERSABLE_RELATIONS
        assert v != "P0"  # simple path excludes revisiting start
    acts_no_revisit = legal_actions(ctx, "P3", ("P0", "P3"))
    assert all(v != "P0" for _, v in acts_no_revisit)


def test_search_kernels_bfs_astar_mcts_find_exact_hop(mini_kg: KnowledgeGraph) -> None:
    ctx1 = _ctx(mini_kg, max_expansions=200)
    r_bfs = run_bfs(ctx1, pool_size=3)
    assert r_bfs.expansions > 0
    assert isinstance(r_bfs.candidates, list)
    assert r_bfs.candidates[0].nodes[-1] != "P0"
    assert r_bfs.candidates[0].nodes and len(r_bfs.candidates[0].nodes) - 1 <= 2

    ctx2 = _ctx(mini_kg, max_expansions=200)
    r_ast = run_astar(ctx2, pool_size=3)
    assert r_ast.expansions <= 200
    assert len(r_ast.candidates) >= 1
    for c in r_ast.candidates:
        assert len(c.nodes) - 1 == 2  # exact hop length
        assert mini_kg.node_type(c.nodes[-1]) == "Venue"

    ctx3 = _ctx(mini_kg, max_expansions=80)
    r_mcts = run_mcts(ctx3, simulations=40, pool_size=2)
    assert r_mcts.expansions <= 80 + 40
    assert r_mcts.elapsed_ms >= 0.0

    # Budget exhaustion branch
    ctx_small = _ctx(mini_kg, max_expansions=1)
    r_small = run_astar(ctx_small)
    assert r_small.budget_exhausted or r_small.expansions <= 1


def test_feature_vector_shape_and_cache(mini_kg: KnowledgeGraph) -> None:
    ctx = _ctx(mini_kg)
    v1 = build_feature_vector(ctx, "P0", "cites", "P3", 1, 1)
    assert v1.ndim == 1 and len(v1) >= 8
    v2 = build_feature_vector(ctx, "P0", "cites", "P3", 1, 1)
    np.testing.assert_allclose(v1, v2)
    ctx.clear_feature_cache()
    ctx.gate_llm = True
    v3 = build_feature_vector(ctx, "P0", "cites", "P3", 1, 1)
    assert v3.shape == v1.shape


def test_split_by_start_entity_has_no_leakage(mini_kg: KnowledgeGraph) -> None:
    items = make_pattern_items(mini_kg, [f"T{i}" for i in range(1, 9)], per_pattern=40)
    splits = split_by_start_entity(items, 0.6, 0.2, seed=2026)
    assert set(splits.keys()) == {"train", "val", "test"}
    ok = verify_no_entity_leakage(splits)
    assert ok is True
    assert sum(len(v) for v in splits.values()) == len(items)


def test_auc_ece_and_text_metrics() -> None:
    assert auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert auc_score([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    ece, bins = expected_calibration_error([0.9, 0.1], [0, 1], n_bins=10)
    assert ece == pytest.approx(0.9)
    assert isinstance(bins, list)
    f1, em, ab = text_f1_em("Paris", ["Paris"])
    assert f1 == pytest.approx(1.0) and em == pytest.approx(1.0) and not ab
    f1_zh, _, _ = text_f1_em("巴黎", ["巴黎"])
    assert f1_zh == pytest.approx(1.0)
    _, _, ab2 = text_f1_em("UNKNOWN", ["Paris"])
    assert ab2 is True
    rm = retrieval_metrics([["d1", "d2"], ["d3", "d1"]], [{"d1"}, {"d1"}], ks=(1, 2))
    assert rm["Recall@1"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        retrieval_metrics([], [])


def test_simulated_guidance_determinism_and_hallucination_flip() -> None:
    from caco_kg.llm.simulator import (
        GuidanceCandidate,
        guidance_stats_dict,
        semantic_base_score,
    )

    cands = [
        GuidanceCandidate("c1", "cites", "P3", "PaperTitle_3", "Paper"),
        GuidanceCandidate("c2", "published_in", "V0", "Venue_0", "Venue"),
    ]
    g0 = SimulatedGuidance(hallucination_rate=0.0, noise_std=0.0)
    g0b = SimulatedGuidance(hallucination_rate=0.0, noise_std=0.0)
    s0 = g0.score_batch("q1", "引用", "Venue", 1, 2, cands)
    assert s0 == g0b.score_batch("q1", "引用", "Venue", 1, 2, cands)
    assert all(0.0 <= v <= 1.0 for v in s0.values())
    s_one = g0.score_one(
        "q1", "引用", "Venue", 1, 2, "P0", "cites", "P3", "PaperTitle_3", "Paper"
    )
    assert 0.0 <= s_one <= 1.0
    # Cache hit branch
    s_one2 = g0.score_one(
        "q1", "引用", "Venue", 1, 2, "P0", "cites", "P3", "PaperTitle_3", "Paper"
    )
    assert s_one == s_one2

    g1 = SimulatedGuidance(hallucination_rate=1.0, noise_std=0.0)
    s1 = g1.score_batch("q1", "引用", "Venue", 1, 2, cands)
    for cid in s0:
        assert s1[cid] == pytest.approx(1.0 - s0[cid], abs=1e-6)
    st = guidance_stats_dict(g1)
    assert st["sim_flip_rate_observed"] == pytest.approx(1.0)
    assert (
        semantic_base_score(
            "引用论文发表在哪个会议", "published_in", "Venue_0", "Venue", "Venue", 1
        )
        > 0
    )
    with pytest.raises(ValueError):
        SimulatedGuidance(hallucination_rate=1.5)
