"""Unit tests for the RAG retrieval/generation pipeline with offline client injec"""

from __future__ import annotations

from caco_kg.rag.offline_generator import OfflineSimulatedLLMClient
from caco_kg.rag.rag_pipeline import RAGConfig, RAGPipeline
from caco_kg.rag.retrieval import Passage


def _mini_passages() -> list[Passage]:
    pairs = [
        (
            "巴黎是法国的首都，塞纳河流经巴黎市中心。",
            "Paris is the capital of France and the Seine flows through it.",
        ),
        (
            "东京是日本的首都，位于本州岛关东平原。",
            "Tokyo is the capital of Japan, located on Honshu island.",
        ),
        (
            "光合作用在植物叶绿体中将光能转化为化学能。",
            (
                "Photosynthesis converts "
                "light energy into chemical "
                "energy in chloroplasts."
            ),
        ),
        (
            "水的化学式是 H2O，由一个氧原子和两个氢原子组成。",
            (
                "Water has chemical formula "
                "H2O with two hydrogen atoms "
                "and one oxygen atom."
            ),
        ),
        (
            "长城位于中国北方，是著名的古代军事防御工程。",
            (
                "The Great Wall is in "
                "northern China and is an "
                "ancient defensive structure."
            ),
        ),
        (
            "亚马逊河是世界上流量最大的河流，位于南美洲。",
            "The Amazon River in South America has the largest discharge of any river.",
        ),
        (
            "地球围绕太阳公转一周大约需要365天。",
            "The Earth revolves around the Sun once in about 365 days.",
        ),
        (
            "珠穆朗玛峰是世界上海拔最高的山峰，高度约8848米。",
            "Mount Everest is the highest mountain in the world at about 8848 meters.",
        ),
    ]
    out: list[Passage] = []
    for i, (zh, en) in enumerate(pairs):
        out.append(Passage(f"zh_{i}", zh, f"标题{i}", "zh"))
        out.append(Passage(f"en_{i}", en, f"Title {i}", "en"))
    for k in range(4):
        out.append(
            Passage(
                f"noise_{k}",
                f"无关噪声段落{k}：足球赛事比分与天气播报。",
                "noise",
                "zh",
            )
        )
    return out


def test_rag_pipeline_fit_retrieve_and_all_modes() -> None:
    passages = _mini_passages()
    gen = OfflineSimulatedLLMClient(
        memory_pairs=[("法国的首都是哪里？", "巴黎"), ("日本的首都是哪里？", "东京")],
        distractor_pool=["火星殖民地", "木星大红斑", "量子芯片"],
        draft_fabrication_prob=0.7,
        rev_distractor_prob=0.0,
        seed=11,
    )
    cfg = RAGConfig(
        top_k=3, candidate_k=10, filter_margin=0.15, factcheck_min_overlap=0.3
    )
    pipe = RAGPipeline(passages, cfg, llm_client=gen)
    stats = pipe.fit_contrastive(
        [
            ("法国的首都是哪里？", passages[0].text, passages[1].text),
            ("日本的首都是哪里？", passages[2].text, passages[3].text),
            ("水的化学式是什么？", passages[6].text, passages[7].text),
            ("最高的山峰是什么？", passages[14].text, passages[15].text),
        ],
        epochs=5,
        seed=11,
    )
    assert stats["epochs"] == 5
    assert stats["n_train_pairs"] == 4

    for mode in ("bm25", "base_vec", "contrastive"):
        top = pipe.retrieve("法国的首都是哪里？", mode=mode, top_k=3)
        assert 1 <= len(top) <= 3
        assert "doc_id" in top[0] and "score" in top[0]

    for method in ("native_llm", "bm25", "base_vec", "contrastive", "caco_full"):
        rec = pipe.answer("法国的首都是哪里？", method=method)
        for key in ("method", "final_answer", "draft_answer", "abstained", "llm_calls"):
            assert key in rec
        if method == "caco_full":
            # When draft is ungrounded and revised, llm_calls reaches 2 or abstention
            assert rec["llm_calls"] >= 1
            if rec["revised"]:
                assert rec["llm_calls"] >= 2
                if not rec["abstained"]:
                    assert rec["final_check"]["passed"] is True


def test_rag_pipeline_default_no_live_key_uses_simulation_safe_config() -> None:
    passages = _mini_passages()
    cfg = RAGConfig.from_dict({"rag_top_k": 2, "filter_margin": 0.2})
    assert cfg.top_k == 2
    p = RAGPipeline(passages, cfg, llm_client=None)
    # Without configured llm_client and without live flag, pipeline handles gracefully
    rec = p.retrieve("水", mode="bm25", top_k=2)
    assert isinstance(rec, list)
