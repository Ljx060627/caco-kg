"""Unit tests for KnowledgeGraph, RDFS materialization, rules, and entity linking."""

from __future__ import annotations

from pathlib import Path

import pytest

from caco_kg.kg.builder import build_openalex_kg, load_kg, save_kg
from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.kg.linking import EntityLinker
from caco_kg.kg.rules import Rule, RuleEngine, default_domain_rules


def test_graph_basic_operations_and_provenance() -> None:
    kg = KnowledgeGraph()
    with pytest.raises(ValueError):
        kg.add_node("", "Paper", "bad")
    kg.add_node("P1", "Paper", "Alpha")
    kg.add_node("P2", "Paper", "Beta")
    kg.add_node("V1", "Venue", "ICML")
    assert kg.add_edge("P1", "cites", "P2") is True
    assert kg.add_edge("P1", "cites", "P2") is False  # duplicate
    with pytest.raises(KeyError):
        kg.add_edge("P1", "cites", "P_missing")
    kg.add_edge("P2", "published_in", "V1", source="openalex")
    assert kg.has_edge("P1", "cites", "P2")
    assert kg.get_provenance("P2", "published_in", "V1") == "openalex"
    assert kg.out_edges("P1", rel_filter={"cites"}) == [("cites", "P2")]
    assert ("cites", "P1") in kg.in_edges("P2")
    assert kg.node_type("P1") == "Paper"
    assert kg.name("V1") == "ICML"
    assert kg.out_degree("P1", {"cites"}) == 1
    assert kg.out_degree("P1") >= 1
    triples = kg.to_rdf_triples(include_type=True)
    assert ("P1", "cites", "P2") in triples
    assert any(r == "rdf:type" or r.endswith("type") for _, r, _ in triples)
    st = kg.stats()
    assert st["num_entities"] == 3
    # subgraph payload structure
    sub = kg.subgraph_payload(
        ["P1", "P2"], highlight_nodes={"P1"}, highlight_edges={("P1", "cites")}
    )
    assert "nodes" in sub and "links" in sub and len(sub["links"]) >= 1


def test_materialize_rdfs_inverse_subclass_and_domain() -> None:
    kg = KnowledgeGraph()
    kg.add_node("a1", "Scholar", "A One")
    kg.add_node("w1", "Work", "Paper A")
    kg.add_edge("a1", "writes", "w1")
    # subclass chain Scholar -> Person
    res = kg.materialize_rdfs(
        subclass=[("Scholar", "Person")],
        domain={"writes": "Scholar"},
        range_types={"writes": "Work"},
        inverse={"writes": "writtenBy"},
        traversable_inverses={"writtenBy"},
    )
    assert isinstance(res, dict)
    # Inverse materialized into traversable adjacency
    assert kg.has_edge("w1", "writtenBy", "a1")
    assert kg.get_provenance("w1", "writtenBy", "a1").startswith("ontology:inverseOf")
    # Subclass inferred types recorded in node props (not polluting hop edges with
    # rdf:type)
    inferred = kg.nodes["a1"].props.get("inferred_types", [])
    assert "Person" in inferred
    d = kg.shortest_dist_to_type("Work", max_depth=3)
    assert d.get("w1") == 0 and "a1" in d


def test_rule_engine_forward_chain_keeps_derived_facts_separate(
    mini_kg: KnowledgeGraph,
) -> None:
    kg = mini_kg
    edge_count_before = sum(len(v) for v in kg.adj.values())
    rules = default_domain_rules()
    assert len(rules) >= 1
    engine = RuleEngine(rules, max_partial_bindings=50000)
    res = engine.forward_chain(kg, max_rounds=3)
    assert res.rounds >= 1
    assert res.total_fired >= len(res.derived_triples) > 0
    # Search hop adjacency must remain unpolluted by rule shortcuts
    assert sum(len(v) for v in kg.adj.values()) == edge_count_before
    # Custom specific rule to test priority/specificity properties
    r1 = Rule(
        "R_test",
        "Test rule",
        (("?x", "cites", "?y"),),
        ("?y", "cited_by", "?x"),
        priority=2,
    )
    assert r1.specificity == 1
    r_eng = RuleEngine([r1])
    res2 = r_eng.forward_chain(kg, max_rounds=1)
    assert res2.total_fired >= 1


def test_entity_linking_exact_fuzzy_and_noise(mini_kg: KnowledgeGraph) -> None:
    linker = EntityLinker(mini_kg)
    cands = linker.candidates_for_text("PaperTitle_3", expected_type="Paper", top_k=5)
    assert cands and cands[0].node_id == "P3"
    import random

    rng = random.Random(42)
    clean = linker.link_mention(
        "PaperTitle_5", expected_type="Paper", rng=rng, noise_rate=0.0
    )
    assert clean is not None and clean.node_id == "P5"
    # Force 100% noise with drop ratio 0 (pure substitution / wrong link branch)
    noisy_sub = [
        linker.link_mention(
            "PaperTitle_5",
            expected_type="Paper",
            rng=random.Random(s),
            noise_rate=1.0,
            drop_prob_ratio=0.0,
        )
        for s in range(8)
    ]
    # Either returns an alternative candidate (different node or lower confidence) or
    # None for drop
    for c in noisy_sub:
        if c is not None:
            assert c.node_id in mini_kg.nodes
    noisy_drop = linker.link_mention(
        "PaperTitle_5", rng=random.Random(3), noise_rate=1.0, drop_prob_ratio=1.0
    )
    assert noisy_drop is None
    assert (
        linker.link_mention("!!!nonexistent___zzz!!!", rng=rng, noise_rate=0.0) is None
    )


def test_kg_serialization_roundtrip_and_offline_openalex_builder(
    tmp_path: Path, mini_kg: KnowledgeGraph
) -> None:
    p = tmp_path / "kg.json"
    save_kg(mini_kg, p, extra={"version": "test"})
    loaded, extra = load_kg(p)
    assert len(loaded.nodes) == len(mini_kg.nodes)
    assert loaded.has_edge("P0", "cites", "P3")
    assert extra.get("version") == "test"

    works = [
        {
            "id": "https://openalex.org/W1",
            "display_name": "Contrastive reasoning for knowledge graphs",
            "publication_year": 2023,
            "authorships": [
                {
                    "author": {
                        "id": "https://openalex.org/A1",
                        "display_name": "Alice",
                    },
                    "institutions": [
                        {
                            "id": "https://openalex.org/I1",
                            "display_name": "SCUT",
                            "country_code": "CN",
                        }
                    ],
                }
            ],
            "primary_location": {
                "source": {"id": "https://openalex.org/S1", "display_name": "NeurIPS"}
            },
            "referenced_works": ["https://openalex.org/W2"],
            "topics": [
                {
                    "id": "https://openalex.org/T1",
                    "display_name": "KG",
                    "subfield": {"id": "1702", "display_name": "AI"},
                    "field": {"id": "17", "display_name": "CS"},
                }
            ],
        },
        {
            "id": "https://openalex.org/W2",
            "display_name": "Multi-hop path finding",
            "publication_year": 2022,
            "authorships": [],
            "primary_location": {
                "source": {"id": "https://openalex.org/S1", "display_name": "NeurIPS"}
            },
            "referenced_works": [],
            "topics": [],
        },
    ]
    built_kg, stats = build_openalex_kg(works)
    assert isinstance(built_kg, KnowledgeGraph)
    assert len(built_kg.nodes) >= 5
    assert isinstance(stats, dict)
