"""Offline integration tests for Flask REST API and static web frontend."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import MagicMock

from caco_kg.cli import cmd_serve
from caco_kg.server.app import STATIC_DIR, create_app
from caco_kg.utils import write_json


def test_cli_serve_handler_uses_factory_without_binding_port(monkeypatch) -> None:
    fake_app = MagicMock()
    import caco_kg.server.app as srv_app

    monkeypatch.setattr(srv_app, "create_app", lambda **kw: fake_app)
    ns_serve = argparse.Namespace(
        kg_path="k.json",
        results_dir="r",
        benchmark_path="b.json",
        enable_live_llm=False,
        host="127.0.0.1",
        port=5099,
    )
    assert cmd_serve(ns_serve) == 0
    fake_app.run.assert_called_once()


def test_frontend_assets_target_offline_experiments() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "offline_rag_results" in app_js
    assert "live_rag_results" not in app_js
    assert "live_llm_kg" not in app_js
    assert "DeepSeek 真实 API" not in index_html
    assert "离线" in index_html and "app.js" in index_html


def test_flask_api_endpoints_offline(
    fitted_pipe, train_val_test_items, tmp_path: Path
) -> None:
    _, _, te = train_val_test_items
    bench_file = tmp_path / "bench.json"
    items_payload = [it.to_dict() for it in te[:20]]
    write_json(
        bench_file,
        {
            "items": items_payload,
            "splits": {
                "test": [d["qid"] for d in items_payload],
                "train": [],
                "val": [],
            },
        },
    )
    write_json(
        tmp_path / "demo_presets.json",
        [
            {
                "id": "p1",
                "question": te[0].q_zh,
                "start_entity": fitted_pipe.kg.name(te[0].start_id),
                "answer_type": te[0].answer_type,
            }
        ],
    )
    write_json(tmp_path / "kg_stats.json", {"num_entities": len(fitted_pipe.kg.nodes)})
    write_json(
        tmp_path / "offline_rag_results.json",
        {
            "overall": {"M3": {"F1": 0.5, "HR": 0.1}},
            "retrieval_overall": {"M1": {"HitRate@5": 0.6}},
        },
    )

    app = create_app(
        pipeline=fitted_pipe,
        results_dir=str(tmp_path),
        benchmark_path=str(bench_file),
        enable_live_llm=False,
    )
    client = app.test_client()

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "text/html" in r_index.content_type

    for asset in ("app.js", "styles.css"):
        r_asset = client.get(f"/static/{asset}")
        assert r_asset.status_code == 200

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    jh = r_health.get_json()
    assert jh["status"] == "ok" and jh["live_llm_available"] is False

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.get_json()["presets"]) == 1

    r_sample = client.get("/api/sample?n=2")
    assert r_sample.status_code == 200

    r_stats = client.get("/api/graph_stats")
    assert r_stats.status_code == 200

    it = te[0]
    r_query = client.post(
        "/api/query",
        json={
            "question": it.q_zh,
            "start_entity": fitted_pipe.kg.name(it.start_id),
            "answer_type": it.answer_type,
            "max_hop": it.hop,
            "bridge_text": it.bridge_text or "",
            "link_noise_rate": 0.2,
            "sim_hallucination_rate": 0.3,
            "methods": ["ga_astar", "caco_full"],
        },
    )
    assert r_query.status_code == 200
    jq = r_query.get_json()
    assert "results" in jq and len(jq["results"]) == 2
    assert jq["guidance_backend"] == "simulator"

    # Invalid payload branch -> 4xx handled error response, not crash
    r_bad = client.post("/api/query", json={"question": ""})
    assert 400 <= r_bad.status_code < 500

    # Unsupported method validation
    r_bad_m = client.post(
        "/api/query",
        json={"question": it.q_zh, "start_entity": it.start_id, "methods": ["nope"]},
    )
    assert 400 <= r_bad_m.status_code < 500

    r_exp = client.get("/api/experiments")
    assert r_exp.status_code == 200
    je = r_exp.get_json()
    assert "offline_rag_results" in je
