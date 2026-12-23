"""Integration tests for end-to-end CaCoKG pipeline and artifact persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from caco_kg.eval.runner import run_kg_methods
from caco_kg.pipeline import CaCoKGConfig


@pytest.mark.parametrize(
    "method",
    [
        "bfs",
        "mcts",
        "hand_astar",
        "ga_astar",
        "ga_astar_pool",
        "ml_astar_pool",
        "ga_astar_soft",
        "naive_fusion_astar",
        "caco_ablation_no_calib",
        "caco_ablation_no_contrastive",
        "caco_ablation_no_factcheck",
        "caco_full",
    ],
)
def test_all_twelve_kg_methods_execute_and_return_valid_records(
    fitted_pipe, train_val_test_items, method: str
) -> None:
    _, _, te = train_val_test_items
    assert len(te) >= 2
    r = fitted_pipe.run_method(
        method, te[0], link_noise_rate=0.2, sim_hallucination_rate=0.2, budget=50
    )
    for key in (
        "pred_answer",
        "abstained",
        "path_verified",
        "expansions",
        "best_path",
        "elapsed_ms",
    ):
        assert key in r
    assert r["expansions"] >= 0
    assert isinstance(r["best_path"], list)


def test_pipeline_answer_question_artifacts_and_runner(
    fitted_pipe, train_val_test_items, tmp_path: Path
) -> None:
    tr, va, te = train_val_test_items
    assert tr and va
    it = te[0]
    ans = fitted_pipe.answer_question(
        question=it.q_zh,
        start_entity=fitted_pipe.kg.name(it.start_id),
        answer_type=it.answer_type,
        max_hop=it.hop,
        methods=["ga_astar", "caco_full"],
        bridge_text=it.bridge_text or None,
        link_noise_rate=0.1,
    )
    assert isinstance(ans, dict)
    assert "results" in ans or "methods" in ans or len(ans) >= 1

    npz_p = tmp_path / "m.npz"
    meta_p = tmp_path / "m.json"
    fitted_pipe.save_artifacts(str(npz_p), str(meta_p))
    assert npz_p.exists() and meta_p.exists()

    pipe2 = type(fitted_pipe)(fitted_pipe.kg, CaCoKGConfig(max_expansions=60))
    assert pipe2.load_artifacts(str(npz_p), str(meta_p)) is True
    # Missing file returns False rather than crashing
    assert (
        pipe2.load_artifacts(
            str(tmp_path / "missing.npz"), str(tmp_path / "missing.json")
        )
        is False
    )

    summary, by_pattern, records = run_kg_methods(
        fitted_pipe,
        te[:6],
        ["hand_astar", "caco_full"],
        link_noise_rate=0.2,
        sim_hallucination_rate=0.2,
        collect_by_pattern=True,
    )
    assert set(summary.keys()) == {"hand_astar", "caco_full"}
    assert len(records) == 12
    assert "Acc" in summary["caco_full"]
