"""Unit tests for offline RAG improvements: duplicate-masking, span ranker, spans."""

from __future__ import annotations

import numpy as np
import pytest

from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher
from caco_kg.eval.metrics import text_f1_em
from caco_kg.rag.offline_generator import (
    SPAN_FEATURE_NAMES,
    OfflineSimulatedLLMClient,
    candidate_feature_rows,
    extract_candidate_spans,
    extract_span_features,
    fit_span_ranker,
)
from caco_kg.rag.rag_pipeline import RAGConfig, RAGPipeline
from caco_kg.rag.retrieval import Passage
from caco_kg.utils import normalize_text, word_tokens


def _tiny_pool() -> list[Passage]:
    return [
        Passage(
            "d1",
            "珀西·雪莱 写了政治诗歌，他的代表作是《暴政的假面游行》。",
            "p1",
            "zh",
            {},
        ),
        Passage(
            "d2",
            "格兰杰市场的人口预计为 2,000 人，最初建于1808年名为 屠夫市场。",
            "p2",
            "zh",
            {},
        ),
        Passage("d3", "纽卡斯尔最早有移民点是 哈德良桥，跨越 泰恩河。", "p3", "zh", {}),
        Passage("d4", "光合作用是植物利用光能合成有机物的过程。", "p4", "zh", {}),
        Passage(
            "d5",
            "The quick brown fox jumps over the lazy dog near the river.",
            "p5",
            "en",
            {},
        ),
        Passage("d6", "罗马帝国在五世纪灭亡，泰恩河在英国北部。", "p6", "zh", {}),
        Passage(
            "d7", "Markets in Newcastle opened in 1835 near the river.", "p7", "en", {}
        ),
    ]


class _TwoStepFakeLLM:
    """Fake client: first draft unsupported, second draft supported span."""

    def __init__(self, good_answer: str) -> None:
        self.good = good_answer
        self.calls = 0

    def complete_raw(
        self, system_prompt: str, user_prompt: str, max_tokens: int | None = None
    ) -> tuple[str, bool]:
        self.calls += 1
        if self.calls == 1:
            return '{"answer": "ZZZ_UNGROUNDED_999"}', False
        return f'{{"answer": "{self.good}"}}', False


def test_extract_candidate_spans_no_cross_boundary_splice() -> None:
    spans = extract_candidate_spans(
        "最初建于1808年名为 屠夫市场，人口预计为 2,000 人。"
    )
    assert "年名" not in spans
    assert "屠夫市场" in spans
    assert "2,000" in spans
    src = "最初建于1808年名为 屠夫市场，人口预计为 2,000 人。"
    for s in spans:
        assert s in src


def test_fit_span_ranker_learns_separable_signal() -> None:
    rng = np.random.default_rng(0)
    n = 300
    X = rng.normal(size=(n, len(SPAN_FEATURE_NAMES)))
    X[:, -1] = 1.0
    pos_i = SPAN_FEATURE_NAMES.index("pre10_bg_cov")
    neg_i = SPAN_FEATURE_NAMES.index("digit_on_nonnum_q")
    logits = 4.0 * X[:, pos_i] - 3.0 * X[:, neg_i]
    y = (logits > np.median(logits)).astype(float)
    w, loss = fit_span_ranker(X, y, l2=0.1, epochs=200, lr=0.03)
    assert w.shape == (len(SPAN_FEATURE_NAMES),)
    assert w[pos_i] > 0.5
    assert w[neg_i] < -0.3
    assert loss < 0.55


def test_fit_span_ranker_listwise_groups() -> None:
    x0 = np.zeros((4, len(SPAN_FEATURE_NAMES)))
    x0[:, -1] = 1.0
    x0[0, 0] = 2.0
    x0[3, 0] = 2.0
    y = np.array([1.0, 0.0, 0.0, 1.0])
    g = np.array([0, 0, 1, 1])
    w, loss = fit_span_ranker(x0, y, l2=0.01, epochs=300, lr=0.05, groups=g)
    assert w[0] > 1.0
    assert np.isfinite(loss)


def test_extract_span_features_and_weighted_client_scoring() -> None:
    text = "在现在的纽卡斯尔最早有移民点是 哈德良桥，跨越 泰恩河。"
    vec = extract_span_features(
        "纽卡斯尔的最早移民地是什么？", "哈德良桥", "哈德良桥", text, text, 0, None
    )
    assert vec.shape == (len(SPAN_FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))

    wrong_w = np.zeros(5)
    with pytest.raises(ValueError, match="span_ranker_weights"):
        OfflineSimulatedLLMClient(span_ranker_weights=wrong_w, seed=2026)

    w_vec = np.zeros(len(SPAN_FEATURE_NAMES))
    i_loc = SPAN_FEATURE_NAMES.index("local_bg_cov")
    i_sent = SPAN_FEATURE_NAMES.index("sent_bg_cov")
    i_echo = SPAN_FEATURE_NAMES.index("echo_in_q")
    w_vec[i_loc] = 5.0
    w_vec[i_sent] = 2.0
    w_vec[i_echo] = -4.0
    client = OfflineSimulatedLLMClient(
        span_ranker_weights=w_vec, corpus_idf=None, seed=2026
    )
    assert client.config_dict()["uses_span_ranker_weights"] is True
    q = "哈德良桥的移民地是什么？"
    cands = client._score_spans_in_passages(q, [text])
    assert len(cands) >= 1
    scores = [s for s, _ in cands]
    assert scores == sorted(scores, reverse=True)

    rows = candidate_feature_rows(q, [text], None, 4.0)
    best_by_sn: dict[str, float] = {}
    span_map: dict[str, str] = {}
    for sn, sp, fv in rows:
        sc = float(fv @ w_vec)
        if sn not in best_by_sn or sc > best_by_sn[sn] + 1e-9:
            best_by_sn[sn] = sc
            span_map[sn] = sp
    ranked = sorted(
        ((v, span_map[k]) for k, v in best_by_sn.items()), key=lambda x: -x[0]
    )
    best_score, best_span = ranked[0]
    assert cands[0][1] == best_span
    assert abs(cands[0][0] - best_score) < 1e-9


def test_thai_combining_marks_preserved_in_normalize_and_f1() -> None:
    norm = normalize_text("และเป็น ตลาด")
    assert norm == "และเป็น ตลาด"
    assert "และเป็น" in word_tokens("และเป็น ตลาด")
    f1, em, ab = text_f1_em("เป็น", ["เป็น"])
    assert (f1, em, ab) == (1.0, 1.0, False)


def test_positive_group_ids_mask_matrix_contract() -> None:
    from unittest import mock

    import caco_kg.contrastive.encoder as enc_mod

    enc = ContrastiveEncoder(
        hasher=TextHasher(64), proj_dim=32, temperature=0.07, seed=42
    )
    qs = ["\u7ebd\u5361\u65af\u5c14\u5e02\u573a"] * 4
    ds = [
        "doc_l_1 1808",
        "butcher market 1808",
        "doc_l_2 river",
        "Tyne bridge",
    ]
    captured: list[np.ndarray] = []
    real_where = np.where

    def spy_where(cond, x=None, y=None):
        if (
            x is not None
            and y is not None
            and isinstance(cond, np.ndarray)
            and cond.dtype == bool
            and cond.shape == (4, 4)
            and np.isscalar(x)
            and x <= -1e8
        ):
            captured.append(np.array(cond, dtype=bool))
        return real_where(cond, x, y)

    with mock.patch.object(enc_mod.np, "where", spy_where):
        enc.train(
            qs,
            ds,
            epochs=1,
            batch_size=4,
            lr=0.02,
            seed=42,
            positive_group_ids=[0, 0, 1, 1],
        )
    assert len(captured) == 1
    m = captured[0]
    assert m[0, 1] and m[1, 0]
    assert m[2, 3] and m[3, 2]
    assert not m[0, 0] and not m[1, 1] and not m[2, 2] and not m[3, 3]
    assert not m[0, 2] and not m[0, 3]

    with pytest.raises(ValueError, match="positive_group_ids"):
        enc.train(
            qs,
            ds,
            epochs=1,
            batch_size=4,
            positive_group_ids=[0, 1],
        )


def test_caco_full_revision_uses_expanded_context() -> None:
    pool = _tiny_pool()
    cfg = RAGConfig(
        top_k=3,
        candidate_k=7,
        rerank_topn=7,
        filter_margin=999.0,
        factcheck_min_overlap=0.5,
        factcheck_min_sim=0.0,
        max_context_chars=2000,
    )
    fake_llm = _TwoStepFakeLLM("屠夫市场")
    pipe = RAGPipeline(pool, cfg, llm_client=fake_llm)  # type: ignore[arg-type]
    rec = pipe.answer("屠夫市场最初建于哪一年？", method="caco_full")
    assert rec["revised"] is True
    assert len(rec["retrieved"]) >= cfg.top_k + 3
    assert fake_llm.calls == 2
