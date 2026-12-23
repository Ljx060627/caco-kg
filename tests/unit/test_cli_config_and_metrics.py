"""Unit tests for CLI command handlers, config helpers, metrics aggregation, and"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests

from caco_kg import cli
from caco_kg.config import deep_update, load_config, load_yaml
from caco_kg.eval.metrics import summarize_kg_records
from caco_kg.kg.builder import _get_with_backoff, _short_id
from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.utils import write_json


def test_config_helpers(tmp_path: Path) -> None:
    base = {"a": {"x": 1, "y": 2}, "b": [1, 2]}
    out = deep_update(base, {"a": {"y": 20, "z": 30}, "c": 3})
    assert out == {"a": {"x": 1, "y": 20, "z": 30}, "b": [1, 2], "c": 3}
    assert base["a"]["y"] == 2  # original untouched

    yml = tmp_path / "ok.yaml"
    yml.write_text("rag:\n  top_k: 5\n", encoding="utf-8")
    assert load_yaml(yml) == {"rag": {"top_k": 5}}
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_yaml(empty) == {}
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yaml(bad)

    assert load_config(tmp_path / "nonexistent.yaml", {"k": 1}) == {"k": 1}
    assert load_config(yml, {"rag": {"min_sim": 0.2}}) == {
        "rag": {"top_k": 5, "min_sim": 0.2}
    }


def test_builder_short_id_and_backoff_without_network(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _s: None)
    assert _short_id("https://openalex.org/W123/") == "W123"
    assert _short_id("W9") == "W9"

    r_ok = MagicMock(status_code=200, headers={})
    r_ok.json.return_value = {"results": [1, 2]}
    sess = MagicMock()
    sess.get.return_value = r_ok
    assert _get_with_backoff(sess, {"page": 1}, max_retries=2)["results"] == [1, 2]

    # 429 then 200 honors Retry-After
    r429 = MagicMock(status_code=429, text="rate limit", headers={"Retry-After": "0"})
    sess2 = MagicMock()
    sess2.get.side_effect = [r429, r_ok]
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    assert _get_with_backoff(sess2, {}, max_retries=3) == {"results": [1, 2]}
    assert sess2.get.call_count == 2

    # 400 fails immediately
    r400 = MagicMock(status_code=400, text="bad filter", headers={})
    sess3 = MagicMock()
    sess3.get.return_value = r400
    with pytest.raises(RuntimeError):
        _get_with_backoff(sess3, {}, max_retries=3)
    assert sess3.get.call_count == 1

    # Connection errors exhausted -> RuntimeError; also test OPENALEX_API_KEY branch
    monkeypatch.setenv("OPENALEX_API_KEY", "dummy-openalex-key")
    sess4 = MagicMock()
    sess4.get.side_effect = requests.ConnectionError("offline")
    with pytest.raises(RuntimeError):
        _get_with_backoff(sess4, {"x": 1}, max_retries=2)
    assert "api_key" in sess4.get.call_args.kwargs["params"]


def test_summarize_kg_records_branches_and_pattern_summary() -> None:
    recs = [
        {
            "method": "caco_full",
            "pattern_id": "T1",
            "max_hop": 2,
            "pred_answer": "V1",
            "gold_answers": ["V1"],
            "path_verified": True,
            "expansions": 20,
            "best_path": ["P0", "P3", "V1"],
            "elapsed_ms": 5.0,
        },
        {
            "method": "caco_full",
            "pattern_id": "T1",
            "max_hop": 2,
            "pred_answer": "WRONG_NODE",
            "gold_answers": ["V1"],
            "path_verified": True,
            "expansions": 30,
            "best_path": ["P0", "P4", "WRONG_NODE"],
            "elapsed_ms": 8.0,
        },
        {
            "method": "caco_full",
            "pattern_id": "T1",
            "max_hop": 2,
            "pred_answer": None,
            "gold_answers": ["V1"],
            "expansions": 60,
            "budget_exhausted": True,
            "elapsed_ms": 10.0,
        },
        {
            "method": "caco_full",
            "pattern_id": "T1",
            "max_hop": 2,
            "pred_answer": "V1",
            "gold_answers": ["V1"],
            "path_verified": False,
            "expansions": 15,
            "best_path": ["P0", "X", "V1"],
            "elapsed_ms": 6.0,
        },
    ]
    s = summarize_kg_records(recs)
    assert s["n"] == 4
    assert s["Acc"] == pytest.approx(0.5)
    assert s["HR"] == pytest.approx(0.5)  # wrong answer + unverified answer
    assert s["AbstainRate"] == pytest.approx(0.25)
    assert 0.0 <= s["Redundancy"] <= 1.0

    with pytest.raises(ValueError):
        summarize_kg_records([])


def test_graph_extra_methods_for_coverage() -> None:
    kg = KnowledgeGraph()
    kg.add_node("A", "Paper", "Alpha", {"extra_prop": 1})
    kg.add_node("A", "Paper", "Alpha2")  # idempotent update branch
    kg.add_node("B", "Venue", "Beta")
    kg.add_edge("A", "published_in", "B")
    assert kg.name("A") == "Alpha2"
    assert kg.out_degree("A", {"cites"}) == 0
    assert all(r != "cites" for r, _ in kg.in_edges("B"))
    st = kg.subgraph_payload(
        ["A", "B"], highlight_nodes=["A"], highlight_edges=[("A", "published_in", "B")]
    )
    assert len(st["nodes"]) == 2
    assert kg.stats()["num_edges"] == 1


def test_utils_write_json_numpy_types(tmp_path: Path) -> None:
    out = tmp_path / "sub" / "num.json"
    write_json(out, {"f": np.float32(0.5), "i": np.int64(3), "a": np.array([1, 2])})
    import json

    d = json.loads(out.read_text(encoding="utf-8"))
    assert d == {"f": 0.5, "i": 3, "a": [1, 2]}


def test_cli_parser_and_command_handlers(
    tmp_path: Path, mini_kg: KnowledgeGraph, monkeypatch, capsys
) -> None:
    p = cli.build_parser()
    args_serve = p.parse_args(["serve", "--port", "5099"])
    assert args_serve.command == "serve" and args_serve.port == 5099
    assert p.parse_args(["demo"]).command == "demo"
    assert p.parse_args(["benchmark", "--quick"]).quick is True
    assert p.parse_args(["fetch-data", "--output-dir", "out"]).output_dir == "out"

    # Benchmark and fetch-data with mocked subprocess.run
    import subprocess

    monkeypatch.setattr(
        subprocess, "run", lambda cmd, check=False: SimpleNamespace(returncode=0)
    )
    ns_bench = argparse.Namespace(
        config="c.yaml",
        kg_path="k.json",
        benchmark_path="b.json",
        output_dir="o",
        seeds="2026",
        quick=True,
    )
    assert cli.cmd_benchmark(ns_bench) == 0
    ns_fetch = argparse.Namespace(config="c.yaml", output_dir="o")
    assert cli.cmd_fetch_data(ns_fetch) == 0

    # Real demo handler on mini_kg (loads YAML config, mini KG, runs real pipeline)
    import caco_kg.kg.builder as bld

    monkeypatch.setattr(cli, "load_kg", lambda _p: (mini_kg, {}))
    cfg_yml = tmp_path / "default.yaml"
    cfg_yml.write_text("max_expansions: 40\n", encoding="utf-8")
    real_read_json = cli.read_json
    from caco_kg.qa.benchmark import compose_answer_set, find_witness_path
    from caco_kg.qa.schema import pattern_by_id

    pat = pattern_by_id("T1")
    gold = sorted(compose_answer_set(mini_kg, "P0", pat.relations))
    item = {
        "qid": "q_demo",
        "pattern_id": "T1",
        "hop": 2,
        "q_zh": f"论文《{mini_kg.name('P0')}》引用的论文发表在哪个会议或期刊？",
        "q_en": "Which venue?",
        "start_id": "P0",
        "answer_type": "Venue",
        "gold_answers": gold,
        "bridge_id": None,
        "bridge_text": mini_kg.name("P3"),
        "gold_path": list(find_witness_path(mini_kg, "P0", pat.relations)),
    }
    monkeypatch.setattr(cli, "read_json", lambda _p: {"items": [item]})
    monkeypatch.chdir(tmp_path)
    rc = cli.main(
        [
            "demo",
            "--config",
            str(cfg_yml),
            "--artifacts",
            str(tmp_path),
            "--question",
            item["q_zh"],
            "--start-entity",
            "P0",
            "--answer-type",
            "Venue",
            "--max-hop",
            "2",
            "--bridge-text",
            item["bridge_text"],
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "Question:" in captured.out
    _ = (bld, real_read_json)
