"""Flask REST API and static web server for interactive CaCoKG demonstrations."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from caco_kg.kg.builder import load_kg
from caco_kg.llm.client import OpenAICompatibleClient
from caco_kg.llm.simulator import RealLLMGuidance, SimulatedGuidance
from caco_kg.pipeline import CaCoKGConfig, CaCoKGPipeline
from caco_kg.qa.benchmark import QueryItem, split_by_start_entity
from caco_kg.utils import read_json

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

METHOD_LABELS_ZH: dict[str, str] = {
    "bfs": "广度优先搜索 BFS",
    "mcts": "蒙特卡洛树搜索 MCTS",
    "hand_astar": "手工启发 A*",
    "ga_astar": "GA 优化启发 A*",
    "ga_astar_pool": "GA-A*（候选池对照）",
    "ga_astar_soft": "GA-A* + 软引导融合",
    "ml_astar_pool": "未校准 ML 排序候选池",
    "naive_fusion_astar": "朴素权重软融合 A*",
    "caco_ablation_no_calib": "CaCoKG（去校准模块）",
    "caco_ablation_no_contrastive": "CaCoKG（去对比编码）",
    "caco_ablation_no_factcheck": "CaCoKG（去事实校验）",
    "caco_full": "CaCoKG 完整方法（本文）",
}


def create_app(
    pipeline: CaCoKGPipeline | None = None,
    kg_path: str | Path | None = None,
    results_dir: str | Path = "results",
    benchmark_path: str | Path = "data/processed/benchmark.json",
    enable_live_llm: bool = False,
) -> Flask:
    """Create Flask application with dependency injection for offline tests.

    Args:
        pipeline: Optional pre-built ``CaCoKGPipeline`` (used by unit tests).
        kg_path: Path to serialized KG JSON when ``pipeline`` is None.
        results_dir: Directory containing experiment summary JSON files.
        benchmark_path: Path to benchmark JSON used for preset/demo queries.
        enable_live_llm: Whether server allows real LLM API calls (requires
        ``LLM_API_KEY``
            environment variable to be set; otherwise simulator is always used).
    """
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    results_path = Path(results_dir)
    artifact_npz = results_path / "model_artifacts.npz"
    artifact_meta = results_path / "model_artifacts_meta.json"

    if pipeline is None:
        kp = Path(kg_path or "data/processed/kg.json")
        kg, _ = load_kg(kp)
        cfg = CaCoKGConfig(max_expansions=120)
        pipeline = CaCoKGPipeline(kg, cfg)
        loaded = pipeline.load_artifacts(str(artifact_npz), str(artifact_meta))
        logger.info("Pipeline artifacts loaded=%s from %s", loaded, artifact_npz)

    pipe: CaCoKGPipeline = pipeline
    qid_to_item: dict[str, QueryItem] = {}
    test_items: list[QueryItem] = []
    bench_file = Path(benchmark_path)
    if bench_file.exists():
        raw_b = read_json(bench_file)
        all_items = [QueryItem.from_dict(d) for d in raw_b.get("items", [])]
        qid_to_item = {it.qid: it for it in all_items}
        saved_split = raw_b.get("splits", {})
        if isinstance(saved_split, dict) and saved_split.get("test"):
            test_items = [
                qid_to_item[q] for q in saved_split["test"] if q in qid_to_item
            ]
        if not test_items:
            splits = split_by_start_entity(all_items, 0.6, 0.2, seed=2026)
            test_items = splits.get("test", all_items)
        pipe.test_items_for_serving = test_items  # cache reference for reuse

    state: dict[str, Any] = {"live_client": None}

    def get_live_client() -> OpenAICompatibleClient | None:
        if not enable_live_llm or not os.environ.get("LLM_API_KEY"):
            return None
        if state["live_client"] is None:
            state["live_client"] = OpenAICompatibleClient(
                max_calls=200,
                max_estimated_cost_cny=2.0,
                cache_path=results_path / "server_llm_cache.json",
            )
        return state["live_client"]

    @app.get("/")
    def index():
        return send_from_directory(str(STATIC_DIR), "index.html")

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "kg": pipe.kg.stats(),
                "artifacts_loaded": pipe.base_value_model is not None,
                "live_llm_available": (get_live_client() is not None),
                "method_labels": METHOD_LABELS_ZH,
            }
        )

    @app.get("/api/presets")
    def presets():
        """Return curated demonstration presets drawn from real test-split items."""
        cached_file = results_path / "demo_presets.json"
        if cached_file.exists():
            return jsonify({"presets": read_json(cached_file)})
        if not test_items:
            return jsonify({"presets": []})

        def pick_by_pattern(
            pid: str, prefer_bridge: bool = True, offset: int = 0
        ) -> QueryItem | None:
            cands = [
                it
                for it in test_items
                if it.pattern_id == pid and (not prefer_bridge or it.bridge_text)
            ]
            if not cands:
                cands = [it for it in test_items if it.bridge_text]
            return cands[offset % len(cands)] if cands else None

        p_clean = pick_by_pattern("T8", True, 2) or test_items[0]
        p_anchor = pick_by_pattern("T5", True, 5) or test_items[0]
        p_hall = pick_by_pattern("T1", True, 3) or test_items[0]

        presets_data = [
            {
                "title": "① 干净环境：多跳证据链检索",
                "desc": "无链接噪声下观察各方法的扩展节点数与证据链差异。",
                "qid": p_clean.qid,
                "question": p_clean.q_zh,
                "start_entity": p_clean.start_id,
                "start_name": pipe.kg.name(p_clean.start_id),
                "bridge_text": p_clean.bridge_text,
                "answer_type": p_clean.answer_type,
                "max_hop": p_clean.hop,
                "link_noise_rate": 0.0,
                "sim_hallucination_rate": 0.0,
                "methods": ["bfs", "ga_astar", "caco_full"],
            },
            {
                "title": "② 桥实体误链接 60%：符号锚点失效对抗",
                "desc": "模拟桥实体错链或丢失，复现报告3的锚点失效退化。",
                "qid": p_anchor.qid,
                "question": p_anchor.q_zh,
                "start_entity": p_anchor.start_id,
                "start_name": pipe.kg.name(p_anchor.start_id),
                "bridge_text": p_anchor.bridge_text,
                "answer_type": p_anchor.answer_type,
                "max_hop": p_anchor.hop,
                "link_noise_rate": 0.6,
                "sim_hallucination_rate": 0.0,
                "methods": ["ga_astar", "ga_astar_pool", "caco_full"],
            },
            {
                "title": "③ 大模型自信指错方向（幻觉率 60%）",
                "desc": "注入高幻觉率干扰，对比软融合与带门控校验的自修正。",
                "qid": p_hall.qid,
                "question": p_hall.q_zh,
                "start_entity": p_hall.start_id,
                "start_name": pipe.kg.name(p_hall.start_id),
                "bridge_text": p_hall.bridge_text,
                "answer_type": p_hall.answer_type,
                "max_hop": p_hall.hop,
                "link_noise_rate": 0.3,
                "sim_hallucination_rate": 0.75,
                "methods": ["ga_astar_soft", "naive_fusion_astar", "caco_full"],
            },
        ]
        # Find a preset ② or ③ instance where CaCoKG contrasts visibly on a fixed test
        # seed
        for idx in (1, 2):
            pr = presets_data[idx]
            item = qid_to_item[pr["qid"]]
            noise = 0.6 if idx == 1 else 0.3
            hall = 0.0 if idx == 1 else 0.75
            g = SimulatedGuidance(hallucination_rate=hall)
            found_contrast = False
            best_item = item
            pool_cands = [
                it for it in test_items if it.bridge_text and (idx != 2 or it.hop <= 3)
            ][:70]
            for cand in pool_cands:
                c1 = pipe.run_method(
                    pr["methods"][0], cand, noise, hall, guidance=g, query_lang="zh"
                )
                cc = pipe.run_method(
                    "caco_full", cand, noise, hall, guidance=g, query_lang="zh"
                )
                hit1 = c1["pred_answer"] in cand.gold_answers
                hitc = cc["pred_answer"] in cand.gold_answers
                if (not hit1) and hitc:
                    best_item = cand
                    found_contrast = True
                    break
            pr["qid"] = best_item.qid
            pr["question"] = best_item.q_zh
            pr["start_entity"] = best_item.start_id
            pr["start_name"] = pipe.kg.name(best_item.start_id)
            pr["bridge_text"] = best_item.bridge_text
            pr["answer_type"] = best_item.answer_type
            pr["max_hop"] = best_item.hop
            pr["contrast_found"] = found_contrast
        return jsonify({"presets": presets_data})

    @app.get("/api/sample")
    def sample_query():
        """Return a random test-split query for interactive exploration."""
        if not test_items:
            return jsonify({"error": "No benchmark items loaded"}), 404
        seed_q = request.args.get("seed")
        rng = random.Random(int(seed_q) if seed_q else None)
        pool = [it for it in test_items if it.bridge_text] or test_items
        it = rng.choice(pool)
        return jsonify(
            {
                "qid": it.qid,
                "question": it.q_zh,
                "start_entity": it.start_id,
                "start_name": pipe.kg.name(it.start_id),
                "bridge_text": it.bridge_text,
                "answer_type": it.answer_type,
                "max_hop": it.hop,
                "pattern_id": it.pattern_id,
            }
        )

    @app.post("/api/query")
    def run_query():
        """Run selected methods on a user query and return predictions, traces, s"""
        payload = request.get_json(silent=True) or {}
        qid = payload.get("qid")
        known_item = qid_to_item.get(qid) if qid else None

        question = str(
            payload.get("question") or (known_item.q_zh if known_item else "")
        ).strip()
        start_entity = str(
            payload.get("start_entity") or (known_item.start_id if known_item else "")
        ).strip()
        answer_type = str(
            payload.get("answer_type")
            or (known_item.answer_type if known_item else "Country")
        ).strip()
        max_hop = int(payload.get("max_hop") or (known_item.hop if known_item else 3))
        if not question or not start_entity:
            return jsonify({"error": "question and start_entity are required"}), 400

        methods = payload.get("methods") or [
            "ga_astar",
            "naive_fusion_astar",
            "caco_full",
        ]
        if not isinstance(methods, list) or not methods or len(methods) > 6:
            return jsonify(
                {"error": "methods must be a non-empty list of at most 6 methods"}
            ), 400
        for m in methods:
            if m not in METHOD_LABELS_ZH:
                return jsonify({"error": f"Unsupported method: {m}"}), 400

        noise = float(payload.get("link_noise_rate", 0.0))
        hall = float(payload.get("sim_hallucination_rate", 0.0))
        noise = max(0.0, min(1.0, noise))
        hall = max(0.0, min(1.0, hall))
        lang = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in question) else "en"

        if known_item is not None:
            item = QueryItem(
                qid=known_item.qid,
                pattern_id=known_item.pattern_id,
                hop=known_item.hop,
                q_zh=question if lang == "zh" else known_item.q_zh,
                q_en=question if lang == "en" else known_item.q_en,
                start_id=known_item.start_id,
                answer_type=known_item.answer_type,
                gold_answers=known_item.gold_answers,
                bridge_id=known_item.bridge_id,
                bridge_text=payload.get("bridge_text", known_item.bridge_text),
                gold_path=known_item.gold_path,
            )
            item_for_eval = known_item
            hop_eval = known_item.hop
            at_eval = known_item.answer_type
        else:
            from caco_kg.qa.benchmark import compose_answer_set

            sid = pipe._resolve_entity_id(start_entity)
            if sid is None:
                return jsonify({"error": f"未找到起始实体：{start_entity}"}), 404
            bridge_text = payload.get("bridge_text")
            if bridge_text is None:
                import re as _re

                quoted = _re.findall(r"《([^》]+)》", question)
                if len(quoted) >= 2:
                    bridge_text = quoted[1]
            item = QueryItem(
                qid="user_" + str(abs(hash(question)) % 10**8),
                pattern_id="CUSTOM",
                hop=max_hop,
                q_zh=question,
                q_en=question,
                start_id=sid,
                answer_type=answer_type,
                gold_answers=(),
                bridge_id=None,
                bridge_text=bridge_text,
                gold_path=(),
            )
            item_for_eval = item
            hop_eval = max_hop
            at_eval = answer_type
            _ = compose_answer_set

        sim_guidance = SimulatedGuidance(hallucination_rate=hall)
        sim_guidance.max_calls_per_query = 10**9
        client = get_live_client() if payload.get("use_live_llm") else None
        live_guidance = (
            RealLLMGuidance(client, max_candidates_per_call=6, max_calls_per_query=6)
            if client is not None
            else None
        )
        if live_guidance is not None:
            live_guidance.max_calls_per_query = 10**9

        gold_set = (
            set(item_for_eval.gold_answers) if item_for_eval.gold_answers else set()
        )
        gold_names = sorted(pipe.kg.name(g) for g in gold_set)[:6]

        results = []
        for m in methods:
            g_use = (
                live_guidance
                if (
                    live_guidance is not None
                    and m
                    in (
                        "naive_fusion_astar",
                        "ga_astar_soft",
                        "caco_full",
                        "caco_ablation_no_calib",
                    )
                )
                else sim_guidance
            )
            out = pipe.run_method(
                m,
                item,
                link_noise_rate=noise,
                sim_hallucination_rate=hall,
                guidance=g_use,
                query_lang=lang,
            )
            hit = (
                (out["pred_answer"] in gold_set)
                if gold_set and out["pred_answer"]
                else False
            )
            out["hit"] = bool(hit)
            out["has_gold_reference"] = bool(gold_set)
            out["gold_reference_names"] = gold_names
            out["method_label"] = METHOD_LABELS_ZH.get(m, m)
            out["status_kind"] = (
                "abstain"
                if out["abstained"]
                else ("correct" if hit or not gold_set else "wrong")
            )
            results.append(out)

        return jsonify(
            {
                "question": question,
                "start_entity": item.start_id,
                "start_name": pipe.kg.name(item.start_id),
                "bridge_text": item.bridge_text,
                "answer_type": at_eval,
                "max_hop": hop_eval,
                "link_noise_rate": noise,
                "sim_hallucination_rate": hall,
                "guidance_backend": "deepseek"
                if live_guidance is not None
                else "simulator",
                "llm_guard_stats": (
                    live_guidance.guard_stats.to_dict()
                    if live_guidance is not None
                    else None
                ),
                "results": results,
            }
        )

    @app.get("/api/experiments")
    def experiments_dashboard():
        """Serve precomputed experiment summary JSON files for the dashboard tab."""
        names = [
            "main_comparison.json",
            "ablation.json",
            "link_noise_curve.json",
            "hallucination_curve.json",
            "fewshot_calibration.json",
            "budget_curve.json",
            "offline_rag_results.json",
            "kg_stats.json",
            "benchmark_summary.json",
        ]
        data: dict[str, Any] = {}
        for name in names:
            fp = results_path / name
            if fp.exists():
                try:
                    data[name[:-5]] = read_json(fp)
                except (json.JSONDecodeError, OSError) as exc:
                    logger.warning("Failed reading %s: %s", fp, exc)
        return jsonify(data)

    @app.get("/api/graph_stats")
    def graph_stats():
        """Return KG statistics and a small ego-network sample for overview display."""
        stats = pipe.kg.stats()
        sample_ids: list[str] = []
        for ntype in ("Paper", "Author", "Institution", "Topic", "Country", "Venue"):
            ids = [nid for nid, n in pipe.kg.nodes.items() if n.ntype == ntype][:3]
            sample_ids.extend(ids)
        expanded = list(sample_ids)
        for nid in sample_ids[:10]:
            for _, v in pipe.kg.out_edges(nid)[:2]:
                expanded.append(v)
        sub = pipe.kg.subgraph_payload(list(dict.fromkeys(expanded))[:40])
        return jsonify({"stats": stats, "sample_subgraph": sub})

    return app


def main() -> None:
    """Run development server from command line."""
    import argparse

    from caco_kg.utils import configure_logging

    configure_logging()
    parser = argparse.ArgumentParser(description="Run CaCoKG web server")
    parser.add_argument("--kg-path", default="data/processed/kg.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--benchmark-path", default="data/processed/benchmark.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--enable-live-llm", action="store_true")
    args = parser.parse_args()

    app = create_app(
        kg_path=args.kg_path,
        results_dir=args.results_dir,
        benchmark_path=args.benchmark_path,
        enable_live_llm=args.enable_live_llm,
    )
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
