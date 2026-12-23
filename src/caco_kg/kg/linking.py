"""Entity linking with deterministic lexical matching and controllable noise."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.utils import char_bigram_dice, normalize_text


def _bigrams(text: str) -> set[str]:
    s = normalize_text(text).replace(" ", "")
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


@dataclass(frozen=True)
class LinkCandidate:
    """A candidate entity produced by entity linking."""

    node_id: str
    score: float


class EntityLinker:
    """Lexical entity linker with an inverted bigram index for O(postings) lookup.

    Precomputes character bigrams per entity name so candidate lookup scales to tens
    of thousands of entities without scanning the whole graph for each query.
    """

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg
        self._by_name: dict[str, str] = {}
        self._by_type: dict[str, list[str]] = defaultdict(list)
        self._bigram_sets: dict[str, set[str]] = {}
        self._inv: dict[str, list[str]] = defaultdict(list)

        for nid, node in kg.nodes.items():
            self._by_name[normalize_text(node.name)] = nid
            self._by_type[node.ntype].append(nid)
            for alias in node.props.get("aliases", []):
                self._by_name.setdefault(normalize_text(alias), nid)
            bg = _bigrams(node.name)
            for alias in node.props.get("aliases", []):
                bg |= _bigrams(str(alias))
            self._bigram_sets[nid] = bg
            for b in bg:
                self._inv[b].append(nid)
        for t in self._by_type:
            self._by_type[t].sort()

    def candidates_for_text(
        self,
        text: str,
        expected_type: str | None = None,
        top_k: int = 5,
    ) -> list[LinkCandidate]:
        """Rank entities for a surface mention string using inverted index prefilter."""
        norm = normalize_text(text)
        if not norm:
            return []
        q_bg = _bigrams(text)
        overlap: Counter[str] = Counter()
        for b in q_bg:
            for nid in self._inv.get(b, ()):
                overlap[nid] += 1

        scored: list[LinkCandidate] = []

        exact = self._by_name.get(norm)
        if exact and (
            expected_type is None or self.kg.node_type(exact) == expected_type
        ):
            scored.append(LinkCandidate(exact, 1.0))

        # Score candidates with highest bigram overlap first (bounded candidate
        # prefilter)
        min_overlap = 1 if len(q_bg) < 4 else 2
        if overlap:
            pool_ids = [nid for nid, c in overlap.most_common(200) if c >= min_overlap]
        else:
            pool_ids = list(self.kg.nodes.keys())[:200] if len(q_bg) == 0 else []
        for nid in pool_ids:
            if exact == nid:
                continue
            if expected_type is not None and self.kg.node_type(nid) != expected_type:
                continue
            name = self.kg.name(nid)
            n_norm = normalize_text(name)
            score = char_bigram_dice(text, name)
            if norm in n_norm or n_norm in norm:
                score = max(score, 0.92)
            if score > 0.12:
                scored.append(LinkCandidate(nid, score))

        scored.sort(key=lambda c: (-c.score, c.node_id))
        # Deduplicate by node_id
        seen: set[str] = set()
        unique: list[LinkCandidate] = []
        for c in scored:
            if c.node_id not in seen:
                seen.add(c.node_id)
                unique.append(c)
            if len(unique) >= top_k:
                break
        return unique

    def link_mention(
        self,
        mention: str,
        expected_type: str | None = None,
        rng: random.Random | None = None,
        noise_rate: float = 0.0,
        drop_prob_ratio: float = 0.2,
    ) -> LinkCandidate | None:
        """Link ``mention`` to an entity, optionally injecting realistic noise.

        With probability ``noise_rate * drop_prob_ratio`` the linker drops the mention
        (anchor missing). Otherwise with probability ``noise_rate * (1 -
        drop_prob_ratio)``
        it returns a confusable entity (preferring same type / similar surface form),
        mimicking upstream NER/entity-linker confusion.
        """
        rng = rng or random.Random(0)
        top = self.candidates_for_text(mention, expected_type=expected_type, top_k=25)
        true_id = top[0].node_id if top else None

        if noise_rate > 0.0 and rng.random() < noise_rate:
            if rng.random() < drop_prob_ratio:
                return None
            confusable = [c for c in top[1:] if c.node_id != true_id and c.score < 0.98]
            if confusable:
                wrong = rng.choice(confusable[:8]).node_id
                return LinkCandidate(wrong, score=0.78)
            pool = (
                self._by_type.get(expected_type, [])
                if expected_type is not None
                else list(self.kg.nodes.keys())
            )
            pool = [n for n in pool if n != true_id]
            if not pool:
                return None
            return LinkCandidate(rng.choice(pool), score=0.6)

        if true_id is not None:
            return LinkCandidate(true_id, score=top[0].score)
        return None
