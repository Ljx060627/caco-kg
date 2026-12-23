"""Shared offline fixtures for unit and integration tests (no network access)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from caco_kg.calib.fewshot import CalibratedValueAdapter
from caco_kg.calib.value_model import LogisticValueModel
from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.pipeline import CaCoKGConfig, CaCoKGPipeline
from caco_kg.qa.benchmark import QueryItem, compose_answer_set, find_witness_path
from caco_kg.qa.schema import pattern_by_id


def build_mini_kg() -> KnowledgeGraph:
    """Construct a deterministic typed mini-OpenAlex graph covering all 10 patterns."""
    kg = KnowledgeGraph()
    for i in range(4):
        kg.add_node(f"C{i}", "Country", f"Country_{i}")
    for i in range(8):
        kg.add_node(f"I{i}", "Institution", f"University_{i}")
        kg.add_edge(f"I{i}", "located_in", f"C{i % 4}")
    for i in range(6):
        kg.add_node(f"V{i}", "Venue", f"Venue_{i}")
    for i in range(2):
        kg.add_node(f"F{i}", "Field", f"Field_{i}")
    for i in range(6):
        kg.add_node(f"Sub{i}", "Subfield", f"Subfield_{i}")
        kg.add_edge(f"Sub{i}", "in_field", f"F{i % 2}")
    for i in range(12):
        kg.add_node(f"Top{i}", "Topic", f"Topic_{i}")
        kg.add_edge(f"Top{i}", "in_subfield", f"Sub{i % 6}")
    for j in range(12):
        kg.add_node(f"Au{j}", "Author", f"Researcher_{j}")
        kg.add_edge(f"Au{j}", "affiliated_with", f"I{j % 8}")
        kg.add_edge(f"Au{j}", "affiliated_with", f"I{(j + 3) % 8}")
    for k in range(40):
        kg.add_node(f"P{k}", "Paper", f"PaperTitle_{k}")
    for k in range(40):
        for a in (f"Au{k % 12}", f"Au{(k + 5) % 12}"):
            kg.add_edge(f"P{k}", "authored_by", a)
            kg.add_edge(a, "wrote", f"P{k}")
        for target in ((k + 3) % 40, (k + 7) % 40):
            kg.add_edge(f"P{k}", "cites", f"P{target}")
            kg.add_edge(f"P{target}", "cited_by", f"P{k}", source="inverse:cites")
        kg.add_edge(f"P{k}", "published_in", f"V{k % 6}")
        kg.add_edge(f"P{k}", "has_topic", f"Top{k % 12}")
        kg.add_edge(f"P{k}", "has_topic", f"Top{(k + 4) % 12}")
    return kg


def make_pattern_items(
    kg: KnowledgeGraph,
    pattern_ids: list[str],
    per_pattern: int = 12,
    lang_offset: int = 0,
) -> list[QueryItem]:
    """Build valid QueryItem instances with exact gold answer sets and witness paths."""
    out: list[QueryItem] = []
    for pid in pattern_ids:
        pat = pattern_by_id(pid)
        starts = [nid for nid, n in kg.nodes.items() if n.ntype == pat.start_type]
        made = 0
        for idx in range(lang_offset, len(starts)):
            if made >= per_pattern:
                break
            sid = starts[idx]
            gold = compose_answer_set(kg, sid, pat.relations)
            if not gold:
                continue
            wp = find_witness_path(kg, sid, pat.relations, answer_set=gold)
            bridge_id = (
                wp[pat.bridge_pos]
                if pat.bridge_pos and len(wp) > pat.bridge_pos
                else None
            )
            bridge_text = kg.name(bridge_id) if bridge_id else ""
            zt = pat.templates_zh[made % len(pat.templates_zh)].format(
                s=kg.name(sid), b=bridge_text
            )
            et = pat.templates_en[made % len(pat.templates_en)].format(
                s=kg.name(sid), b=bridge_text
            )
            out.append(
                QueryItem(
                    qid=f"{pid}_{sid}",
                    pattern_id=pid,
                    hop=pat.hop,
                    q_zh=zt,
                    q_en=et,
                    start_id=sid,
                    answer_type=pat.answer_type,
                    gold_answers=tuple(sorted(gold)),
                    bridge_id=bridge_id,
                    bridge_text=bridge_text,
                    gold_path=tuple(wp),
                )
            )
            made += 1
    return out


@pytest.fixture(scope="session")
def mini_kg() -> KnowledgeGraph:
    return build_mini_kg()


@pytest.fixture(scope="session")
def pattern_ids_src() -> list[str]:
    return [f"T{i}" for i in range(1, 9)]


@pytest.fixture(scope="session")
def train_val_test_items(
    mini_kg: KnowledgeGraph,
) -> tuple[list[QueryItem], list[QueryItem], list[QueryItem]]:
    # Build more candidates per pattern then split deterministically by start entity
    all_src = make_pattern_items(
        mini_kg, [f"T{i}" for i in range(1, 9)], per_pattern=40
    )
    all_tgt = make_pattern_items(mini_kg, ["T9", "T10"], per_pattern=30)
    by_start: dict[str, list[QueryItem]] = {}
    for it in all_src + all_tgt:
        by_start.setdefault(it.start_id, []).append(it)
    starts = sorted(by_start)
    rng = random.Random(2026)
    rng.shuffle(starts)
    n_tr = int(len(starts) * 0.55)
    n_va = int(len(starts) * 0.20)
    tr_starts = set(starts[:n_tr])
    va_starts = set(starts[n_tr : n_tr + n_va])
    te_starts = set(starts[n_tr + n_va :])
    tr = [it for s in sorted(tr_starts) for it in by_start[s]]
    va = [it for s in sorted(va_starts) for it in by_start[s]]
    te = [it for s in sorted(te_starts) for it in by_start[s]]
    return tr, va, te


@pytest.fixture(scope="session")
def fitted_pipe(mini_kg: KnowledgeGraph, train_val_test_items) -> CaCoKGPipeline:
    tr, va, _ = train_val_test_items
    pipe = CaCoKGPipeline(mini_kg, CaCoKGConfig(max_expansions=60, seed=2026))
    pipe.fit_contrastive(tr[:40], epochs=4)
    pipe.fit_value_model(tr[:30], epochs=40)
    pipe.fit_calibration_on_validation(va[:25])
    pipe.fit_ga(
        va[:20], robust=False, pop_size=6, generations=2, n_val_queries=8, seed=2026
    )
    pipe.fit_ga(
        va[:20], robust=True, pop_size=6, generations=2, n_val_queries=8, seed=2026
    )
    return pipe


@pytest.fixture()
def toy_classifier_and_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 9))
    # Feature 0 and 2 drive labels strongly; linearly separable-ish signal
    logits = 2.5 * X[:, 0] - 1.8 * X[:, 2] + 0.4
    y = (logits + rng.normal(scale=0.6, size=len(X)) > 0).astype(np.int32)
    vm = LogisticValueModel(l2=0.05, lr=0.15, epochs=150).fit(X[:100], y[:100])
    adapter = CalibratedValueAdapter(vm)
    return vm, adapter, X[100:], y[100:]
