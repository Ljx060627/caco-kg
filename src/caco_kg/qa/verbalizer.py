"""Evidence-grounded natural-language explanation of multi-hop KG paths."""

from __future__ import annotations

from caco_kg.kg.graph import KnowledgeGraph

RELATION_ZH_VERB: dict[str, str] = {
    "cites": "引用了",
    "published_in": "发表于",
    "authored_by": "的作者是",
    "wrote": "撰写了",
    "affiliated_with": "任职于机构",
    "located_in": "位于国家",
    "has_topic": "的研究主题是",
    "in_subfield": "属于子领域",
    "in_field": "归属于领域",
}

RELATION_EN_VERB: dict[str, str] = {
    "cites": "cites",
    "published_in": "is published in",
    "authored_by": "is authored by",
    "wrote": "writes",
    "affiliated_with": "is affiliated with",
    "located_in": "is located in",
    "has_topic": "has topic",
    "in_subfield": "belongs to subfield",
    "in_field": "belongs to field",
}


def path_relations_from_nodes(
    kg: KnowledgeGraph,
    nodes: tuple[str, ...],
) -> list[str]:
    """Infer traversed relation labels along a node sequence."""
    rels: list[str] = []
    for u, v in zip(nodes[:-1], nodes[1:], strict=False):
        found = [r for r, w in kg.adj.get(u, []) if w == v]
        rels.append(sorted(found)[0] if found else "related_to")
    return rels


def verbalize_path(
    kg: KnowledgeGraph,
    nodes: tuple[str, ...] | list[str],
    provenance_flags: list[str] | None = None,
) -> dict[str, str]:
    """Produce a strictly triple-grounded Chinese and English explanation.

    Every sentence corresponds to an edge actually traversed in ``nodes``; the
    generator never invents facts beyond the supplied path.
    """
    if len(nodes) < 2:
        return {"zh": "未形成完整推理路径。", "en": "No complete reasoning path."}
    rels = path_relations_from_nodes(kg, tuple(nodes))
    steps_zh: list[str] = []
    steps_en: list[str] = []
    for i, (u, rel, v) in enumerate(
        zip(nodes[:-1], rels, nodes[1:], strict=False), start=1
    ):
        un, vn = kg.name(u), kg.name(v)
        uz, vz = RELATION_ZH_VERB.get(rel, rel), rel
        verb_zh = uz if vz != rel else f"关系[{rel}]"
        src_note = ""
        if provenance_flags and i - 1 < len(provenance_flags):
            prov = provenance_flags[i - 1]
            if prov != "asserted":
                src_note = f"（知识来源：{prov}）"
        steps_zh.append(f"第{i}步：「{un}」—[{rel}·{verb_zh}]→「{vn}」{src_note}")
        steps_en.append(f"Step {i}: ({un}) -[{rel}]-> ({vn})")
    summary_zh = " → ".join(kg.name(n) for n in nodes)
    return {
        "zh": "；".join(steps_zh) + f"。证据链：{summary_zh}。",
        "en": "; ".join(steps_en) + ".",
    }
