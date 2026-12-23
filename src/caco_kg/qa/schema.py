"""Relation semantics and multi-hop question pattern definitions."""

from __future__ import annotations

from dataclasses import dataclass

# Canonical traversable relations (all edges stored directly or as declared inverse).
TRAVERSABLE_RELATIONS: frozenset[str] = frozenset(
    {
        "cites",
        "cited_by",
        "published_in",
        "authored_by",
        "wrote",
        "affiliated_with",
        "located_in",
        "has_topic",
        "in_subfield",
        "in_field",
    }
)

# Bilingual descriptions for contrastive semantic encoding of relation intent.
RELATION_TEXT: dict[str, str] = {
    "cites": (
        "cites references outgoing "
        "citation papers cited by "
        "bibliography 引用 引用了 参考文献"
    ),
    "cited_by": (
        "citing papers incoming "
        "citations works that "
        "reference citing articles "
        "被引用 施引论文"
    ),
    "published_in": "published in journal venue 发表 会议 期刊 出版处",
    "authored_by": "written by author of paper creator 作者 撰写者 由谁写",
    "wrote": "papers written authored by researcher publication 作者 写过 撰写 论文",
    "affiliated_with": (
        "affiliated with institution "
        "university organization "
        "employer 机构 单位 大学 任职"
    ),
    "located_in": "located in country region 国家 位于 所在国家",
    "has_topic": "research topic subject area theme topic 主题 研究方向 话题",
    "in_subfield": "belongs to subfield subarea subdomain branch 子领域 子方向 分支",
    "in_field": "belongs to discipline field 学科 领域 大学科",
}

RELATION_START_TYPE: dict[str, str] = {
    "cites": "Paper",
    "cited_by": "Paper",
    "published_in": "Paper",
    "authored_by": "Paper",
    "wrote": "Author",
    "affiliated_with": "Author",
    "located_in": "Institution",
    "has_topic": "Paper",
    "in_subfield": "Topic",
    "in_field": "Subfield",
}

RELATION_END_TYPE: dict[str, str] = {
    "cites": "Paper",
    "cited_by": "Paper",
    "published_in": "Venue",
    "authored_by": "Author",
    "wrote": "Paper",
    "affiliated_with": "Institution",
    "located_in": "Country",
    "has_topic": "Topic",
    "in_subfield": "Subfield",
    "in_field": "Field",
}


@dataclass(frozen=True)
class Pattern:
    """A relation-composition question template with optional bridge entity mention."""

    pattern_id: str
    name: str
    start_type: str
    relations: tuple[str, ...]
    answer_type: str
    bridge_pos: int | None  # hop position (1..L-1) of bridge node mentioned in question
    templates_zh: tuple[str, ...]
    templates_en: tuple[str, ...]

    @property
    def hop(self) -> int:
        """Number of reasoning hops."""
        return len(self.relations)


PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        "T1",
        "cited_venue",
        "Paper",
        ("cites", "published_in"),
        "Venue",
        1,
        (
            "论文《{s}》引用的论文《{b}》发表在哪个会议或期刊？",
            "被论文《{s}》引用的文献《{b}》出自哪个出版处？",
        ),
        (
            'Which conference or journal published paper "{b}" cited by "{s}"?',
            'In which venue did the cited work "{b}" referenced by "{s}" appear?',
        ),
    ),
    Pattern(
        "T2",
        "author_institution",
        "Paper",
        ("authored_by", "affiliated_with"),
        "Institution",
        None,
        (
            "论文《{s}》的作者所在的任职机构是哪家？",
            "哪一家机构是论文《{s}》作者所属的单位？",
        ),
        (
            'Which institution do the authors of paper "{s}" belong to?',
            'What organization are the authors of "{s}" affiliated with?',
        ),
    ),
    Pattern(
        "T3",
        "topic_subfield",
        "Paper",
        ("has_topic", "in_subfield"),
        "Subfield",
        None,
        (
            "论文《{s}》的研究主题属于哪个子领域？",
            "《{s}》这篇论文的主题归属于什么子方向？",
        ),
        (
            'Which subfield does the research topic of paper "{s}" belong to?',
            'To which subarea does the topic of "{s}" belong?',
        ),
    ),
    Pattern(
        "T4",
        "author_country",
        "Paper",
        ("authored_by", "affiliated_with", "located_in"),
        "Country",
        1,
        (
            "论文《{s}》的作者《{b}》所在机构位于哪个国家？",
            "撰写《{s}》的学者《{b}》所在单位位于哪个国家？",
        ),
        (
            (
                "In which country is the "
                'institution of author "{b}" '
                'of paper "{s}" located?'
            ),
            'Which country hosts the institution where "{b}" (author of "{s}") works?',
        ),
    ),
    Pattern(
        "T5",
        "cited_author_institution",
        "Paper",
        ("cites", "authored_by", "affiliated_with"),
        "Institution",
        1,
        (
            "论文《{s}》引用的论文《{b}》的作者来自哪家机构？",
            "被《{s}》引用的文献《{b}》其作者任职于哪家机构？",
        ),
        (
            (
                "Which institution do authors "
                'of cited paper "{b}" (cited '
                'by "{s}") belong to?'
            ),
            'At which institution work the authors of "{b}" cited by paper "{s}"?',
        ),
    ),
    Pattern(
        "T6",
        "topic_field",
        "Paper",
        ("has_topic", "in_subfield", "in_field"),
        "Field",
        1,
        (
            "论文《{s}》中主题《{b}》所属的子领域归属于哪个学科领域？",
            "《{s}》涉及的主题《{b}》向上归属哪个大学科领域？",
        ),
        (
            'Which research field contains the subfield of topic "{b}" in paper "{s}"?',
            'In which broad field does the subfield of topic "{b}" from "{s}" fall?',
        ),
    ),
    Pattern(
        "T7",
        "researcher_subfield",
        "Author",
        ("wrote", "has_topic", "in_subfield"),
        "Subfield",
        1,
        (
            "学者《{s}》撰写的论文《{b}》的主题属于哪个子领域？",
            "《{s}》写的文章《{b}》所涉及的主题归属于哪个子方向？",
        ),
        (
            'Which subfield does the topic of paper "{b}" written by "{s}" belong to?',
            'To which subarea does the topic of "{s}"\'s paper "{b}" belong?',
        ),
    ),
    Pattern(
        "T8",
        "cited_institution_countries",
        "Paper",
        ("cites", "authored_by", "affiliated_with", "located_in"),
        "Country",
        1,
        (
            "论文《{s}》引用的论文《{b}》中，作者所在机构分布在哪些国家？",
            "《{s}》的参考文献《{b}》的作者单位位于哪些国家？",
        ),
        (
            (
                "In which countries are "
                "institutions of authors of "
                '"{b}" cited by "{s}" '
                "located?"
            ),
            'Which countries host the author institutions of "{b}" cited in "{s}"?',
        ),
    ),
    Pattern(
        "T9",
        "researcher_citation_institutions",
        "Author",
        ("wrote", "cites", "authored_by", "affiliated_with"),
        "Institution",
        1,
        (
            "学者《{s}》撰写的论文《{b}》所引用论文的作者来自哪些机构？",
            "《{s}》写的论文《{b}》引用了哪些作者所在机构的文献？",
        ),
        (
            (
                "Which institutions do "
                "authors of papers cited by "
                '"{b}" (written by "{s}") '
                "belong to?"
            ),
            'Which institutions employ the authors cited by paper "{b}"?',
        ),
    ),
    Pattern(
        "T10",
        "cited_author_other_topics",
        "Paper",
        ("cites", "authored_by", "wrote", "has_topic"),
        "Topic",
        1,
        (
            "论文《{s}》引用文献《{b}》的作者还研究哪些主题？",
            "《{s}》所引论文《{b}》的作者的其他论文涉及什么主题？",
        ),
        (
            'What other topics are studied by authors of "{b}" cited by "{s}"?',
            'Which topics appear in other works by authors of "{b}"?',
        ),
    ),
)

# Pattern definitions for bridge-free variants (when bridge_pos is None, query omits
# bridge slot)
BRIDGE_FREE_TEMPLATES_ZH: dict[str, str] = {}
BRIDGE_FREE_TEMPLATES_EN: dict[str, str] = {}


def pattern_by_id(pattern_id: str) -> Pattern:
    """Look up pattern by identifier."""
    for p in PATTERNS:
        if p.pattern_id == pattern_id:
            return p
    raise KeyError(f"Unknown pattern_id: {pattern_id}")
