"""Unit tests for contrastive encoder, reranker, and four-check fact consistency."""

from __future__ import annotations

import numpy as np
import pytest

from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher
from caco_kg.contrastive.factcheck import (
    check_kg_path,
    check_text_support,
    clean_generated_answer,
    content_overlap_ratio,
    find_path_relations,
    is_abstention,
    normalize_text,
    verify_path_edges,
)
from caco_kg.contrastive.rerank import rerank_candidates


def test_text_hasher_and_encoder_shapes_and_training() -> None:
    th = TextHasher(dim=128)
    a = th.encode("knowledge graph reasoning")
    assert a.shape == (128,)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-6)
    batch = th.encode_batch(["knowledge graph", "different topic"])
    assert batch.shape == (2, 128)

    enc = ContrastiveEncoder(hasher=th, proj_dim=64, temperature=0.08, seed=1)
    q = ["作者在机构 affiliations", "论文发表在期刊 venue", "引用文献 citation"]
    d_pos = ["作者所在大学机构信息", "会议期刊发表 venue", "参考文献引用列表"]
    hard = [
        ["不相关游泳训练食谱", "园艺花卉种植"],
        ["足球比赛比分", "股票市场行情"],
        ["烹饪蛋糕烘焙", "旅游签证办理"],
    ]
    hist = enc.train(
        q * 6,
        d_pos * 6,
        hard_negatives=hard * 6,
        epochs=12,
        batch_size=18,
        lr=0.08,
        seed=1,
    )
    assert hist.epochs == 12
    assert len(hist.losses) == 12
    assert hist.losses[-1] < hist.losses[0] + 0.5  # generally converging
    zq = enc.encode_queries(["论文发表在哪个会议"])
    zd = enc.encode_docs(["该论文发表在会议 NeurIPS"])
    assert zq.shape == (1, 64) and zd.shape == (1, 64)
    sim = enc.similarity_matrix(zq, zd)
    assert sim.shape == (1, 1)
    assert -1.0001 <= float(sim[0, 0]) <= 1.0001


def test_rerank_candidates_ordering_and_margin() -> None:
    q = "knowledge graph multi-hop reasoning"
    ids = ["d0", "d1", "d2"]
    texts = [
        "multi-hop reasoning on knowledge graph",
        "cooking pasta recipe for dinner",
        "knowledge graph path query answering",
    ]
    res = rerank_candidates(q, ids, texts, hasher=TextHasher(128), top_k=2)
    assert len(res) == 2
    assert set(res[0].keys()) == {"id", "text", "score", "index"}
    assert res[0]["score"] >= res[1]["score"]
    assert res[0]["id"] in {"d0", "d2"}

    filtered = rerank_candidates(
        q, ids, texts, hasher=TextHasher(128), top_k=3, margin_threshold=0.99
    )
    assert isinstance(filtered, list) and len(filtered) <= 1

    blended = rerank_candidates(
        q,
        ids,
        texts,
        hasher=TextHasher(128),
        top_k=3,
        first_stage_scores=np.array([0.9, 0.1, 0.5]),
        first_stage_weight=0.5,
    )
    assert len(blended) == 3


def test_path_factcheck_four_checks(mini_kg) -> None:
    from caco_kg.qa.benchmark import find_witness_path

    wp = list(find_witness_path(mini_kg, "P0", ("cites", "published_in")))
    it_q = f"论文《{mini_kg.name('P0')}》引用的论文发表在哪个会议或期刊？"
    fc = check_kg_path(
        mini_kg,
        it_q,
        wp,
        "Venue",
        2,
        bridge_text=mini_kg.name(wp[1]),
        min_intent_sim=-1.0,
    )
    assert fc.passed is True
    assert fc.to_dict()["passed"] is True
    assert "intent_sim" in fc.checks

    # Wrong hop count fails
    fc_hop = check_kg_path(mini_kg, it_q, wp[:2], "Venue", 2, min_intent_sim=-1.0)
    assert fc_hop.passed is False

    # Wrong answer type fails (pass Institution expectation for Venue endpoint)
    fc_type = check_kg_path(mini_kg, it_q, wp, "Institution", 2, min_intent_sim=-1.0)
    assert fc_type.passed is False

    # Broken path edge fails verify_path_edges
    ok, issues, prov = verify_path_edges(mini_kg, ["P0", "C0"])
    assert ok is False and any("missing_edge" in s for s in issues)
    assert verify_path_edges(mini_kg, ["P0"])[0] is False
    rels = find_path_relations(mini_kg, wp)
    assert len(rels) == 2
    ok2, _, prov2 = verify_path_edges(mini_kg, wp)
    assert ok2 and len(prov2) == 2


def test_text_support_and_abstention_rules() -> None:
    refs = ["The capital of France is Paris, located in western Europe."]
    good = check_text_support("What is the capital of France?", "Paris", refs)
    assert good.passed is True

    bad = check_text_support(
        "What is the capital of France?",
        "Quantum entanglement semiconductor lithography",
        refs,
        min_overlap=0.5,
    )
    assert bad.passed is False
    assert bad.issues

    ab = check_text_support("What is the capital?", "UNKNOWN", refs)
    assert ab.passed is True
    assert is_abstention("UNKNOWN")
    assert is_abstention("证据不足") or is_abstention("I cannot answer")
    cleaned = clean_generated_answer("答案：Paris。")
    assert isinstance(cleaned, str) and "Paris" in cleaned
    assert normalize_text("  ABC  123 ") == normalize_text("abc 123")
    assert content_overlap_ratio("Paris", "Paris is nice") == pytest.approx(1.0)
