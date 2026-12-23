"""Contrastive semantic encoders, re-ranking, and fact-consistency checking."""

from caco_kg.contrastive.encoder import ContrastiveEncoder, TextHasher
from caco_kg.contrastive.factcheck import (
    FactCheckResult,
    check_kg_path,
    check_text_support,
)
from caco_kg.contrastive.rerank import rerank_candidates

__all__ = [
    "ContrastiveEncoder",
    "FactCheckResult",
    "TextHasher",
    "check_kg_path",
    "check_text_support",
    "rerank_candidates",
]
