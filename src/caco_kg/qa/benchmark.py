"""Benchmark generation with exact set-composition answers and entity-disjoint sp"""

from __future__ import annotations

import logging
import random
from dataclasses import asdict, dataclass
from typing import Any

from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.qa.schema import PATTERNS, Pattern

logger = logging.getLogger(__name__)

_ZH_BRIDGE: dict[str, str] = {
    "T1": "论文《{s}》引用的论文《{b}》发表在哪个会议或期刊？",
    "T4": "论文《{s}》的作者《{b}》所在机构位于哪个国家？",
    "T5": "论文《{s}》引用的论文《{b}》的作者来自哪家机构？",
    "T6": "论文《{s}》中主题《{b}》的子领域归属于哪个学科领域？",
    "T7": "学者《{s}》撰写的论文《{b}》的主题属于哪个子领域？",
    "T8": "论文《{s}》引用的论文《{b}》的作者所在机构分布在哪些国家？",
    "T9": "学者《{s}》撰写的论文《{b}》所引用论文的作者来自哪些机构？",
    "T10": "论文《{s}》引用文献《{b}》的作者还研究哪些主题？",
}

_ZH_PLAIN: dict[str, str] = {
    "T1": "论文《{s}》引用的论文发表在哪个会议或期刊？",
    "T4": "论文《{s}》的作者所在机构位于哪个国家？",
    "T5": "论文《{s}》引用的论文作者来自哪家机构？",
    "T6": "论文《{s}》的主题子领域归属于哪个学科领域？",
    "T7": "学者《{s}》撰写的论文主题属于哪个子领域？",
    "T8": "论文《{s}》引用的论文中作者所在机构分布在哪些国家？",
    "T9": "学者《{s}》所撰论文引用的论文作者来自哪些机构？",
    "T10": "论文《{s}》引用文献的作者还研究哪些主题？",
}

_EN_PLAIN: dict[str, str] = {
    "T1": 'Which venue published papers cited by "{s}"?',
    "T4": 'In which countries are institutions of authors of "{s}" located?',
    "T5": 'At which institutions work authors of papers cited by "{s}"?',
    "T6": 'Which broad field contains the subfield of the topic of "{s}"?',
    "T7": 'Which subfield do topics of papers written by "{s}" belong to?',
    "T8": (
        'In which countries are author institutions of papers cited by "{s}" located?'
    ),
    "T9": 'Which institutions do authors of papers cited by works of "{s}" belong to?',
    "T10": 'What topics appear in other works by authors of papers cited by "{s}"?',
}


@dataclass(frozen=True)
class QueryItem:
    """A verified multi-hop question instance."""

    qid: str
    pattern_id: str
    hop: int
    q_zh: str
    q_en: str
    start_id: str
    answer_type: str
    gold_answers: tuple[str, ...]
    bridge_id: str | None
    bridge_text: str | None
    gold_path: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain JSON dictionary."""
        d = asdict(self)
        d["gold_answers"] = list(self.gold_answers)
        d["gold_path"] = list(self.gold_path)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> QueryItem:
        """Deserialize from dictionary."""
        return QueryItem(
            qid=d["qid"],
            pattern_id=d["pattern_id"],
            hop=int(d["hop"]),
            q_zh=d["q_zh"],
            q_en=d["q_en"],
            start_id=d["start_id"],
            answer_type=d["answer_type"],
            gold_answers=tuple(d["gold_answers"]),
            bridge_id=d.get("bridge_id"),
            bridge_text=d.get("bridge_text"),
            gold_path=tuple(d["gold_path"]),
        )


def compose_answer_set(
    kg: KnowledgeGraph,
    start_id: str,
    relations: tuple[str, ...],
) -> set[str]:
    """Compute exact reachable answer set via layer-wise relational composition."""
    current = {start_id}
    for rel in relations:
        nxt: set[str] = set()
        for u in current:
            for r, v in kg.adj.get(u, []):
                if r == rel:
                    nxt.add(v)
        current = nxt
        if not current:
            break
    return current


def find_witness_path(
    kg: KnowledgeGraph,
    start_id: str,
    relations: tuple[str, ...],
    must_visit: set[str] | None = None,
    answer_set: set[str] | None = None,
) -> tuple[str, ...]:
    """Find one valid path following ``relations`` visiting required nodes."""
    required = must_visit or set()
    max_depth = len(relations)
    memo: dict[tuple[str, int, frozenset[str]], tuple[str, ...] | None] = {}

    def dfs(u: str, depth: int, covered: frozenset[str]) -> tuple[str, ...] | None:
        state = (u, depth, covered)
        if state in memo:
            return memo[state]
        if depth == max_depth:
            ok = (answer_set is None or u in answer_set) and required.issubset(
                set(covered)
            )
            res: tuple[str, ...] | None = (u,) if ok else None
            memo[state] = res
            return res
        rel = relations[depth]
        neighbors = sorted({v for r, v in kg.adj.get(u, []) if r == rel})
        for v in neighbors:
            nc = covered | ({v} if v in required else set())
            tail = dfs(v, depth + 1, frozenset(nc))
            if tail is not None:
                ans = (u,) + tail
                memo[state] = ans
                return ans
        memo[state] = None
        return None

    found = dfs(start_id, 0, frozenset({start_id} & required))
    return found or ()


def render_pair(
    pattern: Pattern, s_name: str, b_name: str, rng: random.Random
) -> tuple[str, str]:
    """Render bilingual question strings with consistent entity mentions."""
    if b_name:
        zh_tpl = _ZH_BRIDGE.get(pattern.pattern_id)
        if zh_tpl:
            q_zh = zh_tpl.format(s=s_name, b=b_name)
        else:
            q_zh = f"《{s_name}》涉及《{b_name}》的相关{pattern.answer_type}是什么？"
        en_candidates = [t for t in pattern.templates_en if "{b}" in t]
        q_en = (
            rng.choice(en_candidates).format(s=s_name, b=b_name)
            if en_candidates
            else (
                f'What {pattern.answer_type.lower()} links "{b_name}" and "{s_name}"?'
            )
        )
        return q_zh, q_en

    plain_zh = _ZH_PLAIN.get(pattern.pattern_id)
    plain_en = _EN_PLAIN.get(pattern.pattern_id)
    no_b_zh = [t for t in pattern.templates_zh if "{b}" not in t]
    no_b_en = [t for t in pattern.templates_en if "{b}" not in t]
    q_zh = (
        rng.choice(no_b_zh).format(s=s_name, b="")
        if no_b_zh
        else (
            plain_zh.format(s=s_name)
            if plain_zh
            else f"《{s_name}》的{pattern.answer_type}是什么？"
        )
    )
    q_en = (
        rng.choice(no_b_en).format(s=s_name, b="")
        if no_b_en
        else (
            plain_en.format(s=s_name)
            if plain_en
            else f'What {pattern.answer_type} is related to "{s_name}"?'
        )
    )
    return q_zh, q_en


def generate_for_pattern(
    kg: KnowledgeGraph,
    pattern: Pattern,
    max_items: int = 150,
    max_gold_answers: int = 50,
    bridge_mention_prob: float = 0.65,
    rng: random.Random | None = None,
) -> list[QueryItem]:
    """Generate verified multi-hop questions for a single relation pattern."""
    rng = rng or random.Random(0)
    candidates = [nid for nid, n in kg.nodes.items() if n.ntype == pattern.start_type]
    rng.shuffle(candidates)

    items: list[QueryItem] = []
    seen_questions: set[str] = set()

    for start in candidates:
        if len(items) >= max_items:
            break
        answers = compose_answer_set(kg, start, pattern.relations)
        if not answers or len(answers) > max_gold_answers:
            continue

        use_bridge = (
            pattern.bridge_pos is not None and rng.random() < bridge_mention_prob
        )
        bridge_id: str | None = None
        bridge_text: str | None = None
        if use_bridge and pattern.bridge_pos is not None:
            pos = pattern.bridge_pos
            layer = {start}
            for rel in pattern.relations[:pos]:
                layer = {v for u in layer for r, v in kg.adj.get(u, []) if r == rel}
            bridge_options = sorted(layer)
            if bridge_options:
                bridge_id = rng.choice(bridge_options)
                bridge_text = kg.name(bridge_id)
            else:
                use_bridge = False

        required = {bridge_id} if bridge_id else set()
        path = find_witness_path(kg, start, pattern.relations, required, answers)
        if len(path) != pattern.hop + 1:
            continue

        q_zh, q_en = render_pair(pattern, kg.name(start), bridge_text or "", rng)
        if bridge_text and (bridge_text not in q_zh or bridge_text not in q_en):
            continue
        if not bridge_text and bridge_text != "" and "{b}" in q_zh + q_en:
            continue

        key = f"{q_zh}|{q_en}"
        if key in seen_questions:
            continue
        seen_questions.add(key)

        items.append(
            QueryItem(
                qid=f"{pattern.pattern_id}_{len(items):04d}",
                pattern_id=pattern.pattern_id,
                hop=pattern.hop,
                q_zh=q_zh,
                q_en=q_en,
                start_id=start,
                answer_type=pattern.answer_type,
                gold_answers=tuple(sorted(answers)),
                bridge_id=bridge_id,
                bridge_text=bridge_text,
                gold_path=tuple(path),
            )
        )
    return items


def generate_benchmark(
    kg: KnowledgeGraph,
    max_items_per_pattern: int = 140,
    max_gold_answers: int = 50,
    bridge_mention_prob: float = 0.65,
    seed: int = 2026,
) -> list[QueryItem]:
    """Generate benchmark items across all registered patterns."""
    rng = random.Random(seed)
    all_items: list[QueryItem] = []
    for pattern in PATTERNS:
        part = generate_for_pattern(
            kg,
            pattern,
            max_items=max_items_per_pattern,
            max_gold_answers=max_gold_answers,
            bridge_mention_prob=bridge_mention_prob,
            rng=rng,
        )
        logger.info(
            "Pattern %s (%s): generated %d items",
            pattern.pattern_id,
            pattern.name,
            len(part),
        )
        all_items.extend(part)
    return all_items


def split_by_start_entity(
    items: list[QueryItem],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 2026,
) -> dict[str, list[QueryItem]]:
    """Split globally by start entity (stratified by entity type) with zero leakage.

    Each unique start entity is assigned to exactly one of train/val/test across ALL
    relation patterns, so an entity appearing as a question anchor in one pattern
    never appears as a question anchor in another split.
    """
    if not 0 < train_ratio < 1 or not 0 < train_ratio + val_ratio <= 1:
        raise ValueError("Invalid split ratios")
    from caco_kg.qa.schema import pattern_by_id

    rng = random.Random(seed)
    starts_by_type: dict[str, set[str]] = {}
    for it in items:
        stype = pattern_by_id(it.pattern_id).start_type
        starts_by_type.setdefault(stype, set()).add(it.start_id)

    entity_split: dict[str, str] = {}
    for stype in sorted(starts_by_type):
        starts = sorted(starts_by_type[stype])
        rng.shuffle(starts)
        n = len(starts)
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        for idx, sid in enumerate(starts):
            if idx < n_tr:
                entity_split[sid] = "train"
            elif idx < n_tr + n_va:
                entity_split[sid] = "val"
            else:
                entity_split[sid] = "test"

    splits: dict[str, list[QueryItem]] = {"train": [], "val": [], "test": []}
    for it in items:
        splits[entity_split[it.start_id]].append(it)
    return splits


def verify_no_entity_leakage(splits: dict[str, list[QueryItem]]) -> bool:
    """Return True if train/val/test start entities are pairwise disjoint."""
    sets = {k: {it.start_id for it in v} for k, v in splits.items()}
    return not (
        (sets["train"] & sets["val"])
        or (sets["train"] & sets["test"])
        or (sets["val"] & sets["test"])
    )
