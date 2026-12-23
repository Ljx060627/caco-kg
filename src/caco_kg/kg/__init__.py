"""Knowledge graph module exports."""

from caco_kg.kg.builder import (
    build_openalex_kg,
    fetch_openalex_corpus,
    load_kg,
    save_kg,
)
from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.kg.linking import EntityLinker, LinkCandidate
from caco_kg.kg.rules import Rule, RuleEngine, default_domain_rules

__all__ = [
    "EntityLinker",
    "KnowledgeGraph",
    "LinkCandidate",
    "Rule",
    "RuleEngine",
    "build_openalex_kg",
    "default_domain_rules",
    "fetch_openalex_corpus",
    "load_kg",
    "save_kg",
]
