"""Fetch OpenAlex corpus, build KG, and generate leakage-free QA benchmark.

Usage:
    python scripts/fetch_data.py --config configs/experiments.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from caco_kg.config import load_yaml
from caco_kg.kg.builder import build_openalex_kg, fetch_openalex_corpus, save_kg
from caco_kg.qa.benchmark import (
    generate_benchmark,
    split_by_start_entity,
    verify_no_entity_leakage,
)
from caco_kg.utils import configure_logging, write_json


def main() -> None:
    """CLI entry point for reproducible KG and benchmark preparation."""
    parser = argparse.ArgumentParser(description="Prepare OpenAlex KG and QA benchmark")
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--kg-path", default="data/processed/kg.json")
    parser.add_argument("--bench-path", default="data/processed/benchmark.json")
    parser.add_argument(
        "--force", action="store_true", help="Regenerate benchmark even if cached"
    )
    args = parser.parse_args()

    configure_logging()
    exp_cfg = load_yaml(args.config)
    fetch_cfg = exp_cfg.get("kg_fetch", {})
    qa_cfg = exp_cfg.get("qa", {})

    works = fetch_openalex_corpus(
        queries=fetch_cfg.get("queries"),
        subfield_ids=fetch_cfg.get("subfield_ids"),
        pages_per_query=int(
            fetch_cfg.get("pages_per_subfield", fetch_cfg.get("pages_per_query", 3))
        ),
        per_page=int(fetch_cfg.get("per_page", 50)),
        from_year=int(fetch_cfg.get("from_year", 2015)),
        max_papers=int(fetch_cfg.get("max_papers", 1200)),
        max_cited_targets=int(fetch_cfg.get("max_cited_targets", 300)),
        raw_dir="data/raw",
    )
    kg, kg_stats = build_openalex_kg(works)
    write_json(Path("results/kg_stats.json"), kg_stats)
    logging.getLogger(__name__).info(
        "KG stats: %s", json.dumps(kg_stats, ensure_ascii=False)
    )

    items = generate_benchmark(
        kg,
        max_items_per_pattern=int(qa_cfg.get("max_items_per_pattern", 140)),
        max_gold_answers=int(qa_cfg.get("max_gold_answers", 50)),
        bridge_mention_prob=0.65,
        seed=int(exp_cfg.get("seeds", [2026])[0]),
    )
    splits = split_by_start_entity(
        items,
        train_ratio=float(qa_cfg.get("train_ratio", 0.6)),
        val_ratio=float(qa_cfg.get("val_ratio", 0.2)),
        seed=int(exp_cfg.get("seeds", [2026])[0]),
    )
    no_leak = verify_no_entity_leakage(splits)
    if not no_leak:
        raise RuntimeError("Entity leakage detected across splits")

    payload = {
        "items": [it.to_dict() for it in items],
        "splits": {name: [it.qid for it in group] for name, group in splits.items()},
        "no_entity_leakage": no_leak,
    }
    Path(args.bench_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.bench_path).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    save_kg(
        kg, args.kg_path, extra={"kg_stats": kg_stats, "no_entity_leakage": no_leak}
    )

    summary = {
        "total_items": len(items),
        "per_pattern": dict(Counter(it.pattern_id for it in items)),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "avg_gold_set_size": round(
            sum(len(it.gold_answers) for it in items) / max(1, len(items)), 2
        ),
        "bridge_mention_ratio": round(
            sum(1 for it in items if it.bridge_text) / max(1, len(items)), 4
        ),
        "no_entity_leakage": no_leak,
    }
    write_json(Path("results/benchmark_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
