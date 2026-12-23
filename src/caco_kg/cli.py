"""Command-line interface for CaCoKG (entry point ``caco-kg``)."""

from __future__ import annotations

import argparse
import sys

from caco_kg import __version__
from caco_kg.kg.builder import load_kg
from caco_kg.pipeline import CaCoKGConfig, CaCoKGPipeline
from caco_kg.utils import configure_logging, read_json


def _cfg_from_yaml(path: str | None) -> CaCoKGConfig:
    if not path:
        return CaCoKGConfig()
    from caco_kg.config import load_yaml

    d = load_yaml(path)
    return CaCoKGConfig.from_dict(d)


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="caco-kg",
        description=(
            "CaCoKG: Calibrated and "
            "Contrastive "
            "Retrieval-Augmented KG "
            "Multi-hop Reasoning"
        ),
    )
    parser.add_argument("--version", action="version", version=f"caco-kg {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser(
        "serve", help="Start Flask web server and visualization UI"
    )
    p_serve.add_argument("--kg-path", default="data/processed/kg.json")
    p_serve.add_argument("--results-dir", default="results")
    p_serve.add_argument("--benchmark-path", default="data/processed/benchmark.json")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=5055)
    p_serve.add_argument("--enable-live-llm", action="store_true")

    # demo
    p_demo = sub.add_parser(
        "demo", help="Run an interactive CLI multi-method comparison demo"
    )
    p_demo.add_argument("--kg-path", default="data/processed/kg.json")
    p_demo.add_argument("--config", default="configs/default.yaml")
    p_demo.add_argument("--artifacts", default="results")
    p_demo.add_argument("--question", default=None)
    p_demo.add_argument("--start-entity", default=None)
    p_demo.add_argument("--answer-type", default="Country")
    p_demo.add_argument("--max-hop", type=int, default=3)
    p_demo.add_argument("--bridge-text", default=None)
    p_demo.add_argument("--link-noise", type=float, default=0.3)
    p_demo.add_argument("--hallucination", type=float, default=0.3)

    # benchmark
    p_bench = sub.add_parser(
        "benchmark", help="Run benchmark experiments (offline, reproducible)"
    )
    p_bench.add_argument("--config", default="configs/experiments.yaml")
    p_bench.add_argument("--kg-path", default="data/processed/kg.json")
    p_bench.add_argument("--benchmark-path", default="data/processed/benchmark.json")
    p_bench.add_argument("--output-dir", default="results")
    p_bench.add_argument("--seeds", default="2026,2027,2028")
    p_bench.add_argument("--quick", action="store_true")

    # fetch-data
    p_fetch = sub.add_parser(
        "fetch-data", help="Fetch OpenAlex KG and generate KGQA benchmark"
    )
    p_fetch.add_argument("--config", default="configs/experiments.yaml")
    p_fetch.add_argument("--output-dir", default="data/processed")
    p_fetch.add_argument("--cache-dir", default="data/raw")

    return parser


def cmd_serve(args: argparse.Namespace) -> int:
    from caco_kg.server.app import create_app

    app = create_app(
        kg_path=args.kg_path,
        results_dir=args.results_dir,
        benchmark_path=args.benchmark_path,
        enable_live_llm=args.enable_live_llm,
    )
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    cfg = _cfg_from_yaml(args.config)
    cfg.link_noise = args.link_noise
    cfg.sim_hallucination_rate = args.hallucination
    kg, _ = load_kg(args.kg_path)
    pipe = CaCoKGPipeline(kg, cfg)
    pipe.load_artifacts(
        f"{args.artifacts}/model_artifacts.npz",
        f"{args.artifacts}/model_artifacts_meta.json",
    )

    bench = read_json("data/processed/benchmark.json")
    sample_q = bench["items"][0]
    question = args.question or sample_q["q_zh"]
    start_entity = args.start_entity or sample_q["start_id"]
    bridge_text = (
        args.bridge_text
        if args.bridge_text is not None
        else sample_q.get("bridge_text")
    )

    m_list = ["ga_astar", "naive_fusion_astar", "caco_full"]
    out = pipe.answer_question(
        question=question,
        start_entity=start_entity,
        answer_type=args.answer_type,
        max_hop=args.max_hop,
        methods=m_list,
        link_noise_rate=args.link_noise,
        sim_hallucination_rate=args.hallucination,
        bridge_text=bridge_text,
    )
    start_info = out.get("start_entity") or {}
    start_label = start_info.get("name", start_entity)
    print(f"\nQuestion: {question}\nStart: {start_label} | Bridge hint: {bridge_text}")
    for m_name, r in zip(m_list, out.get("results", []), strict=False):
        ans = r.get("pred_answer_name") or "(ABSTAIN / 拒答)"
        print(
            f"\n[{m_name}] answer={ans}  expansions={r.get('expansions', 0)}  "
            f"verified={r.get('path_verified')}  "
            f"self_corrected={r.get('self_corrected')}"
        )
        best_names = r.get("best_path_names") or []
        print("  path:", " -> ".join(best_names) if best_names else "—")
        print("  zh:", r["verbalization"]["zh"])
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "run_experiments.py"
    if not script.exists():
        print(f"Experiment script not found at {script}", file=sys.stderr)
        return 1
    cmd = [
        sys.executable,
        str(script),
        "--config",
        args.config,
        "--kg-path",
        args.kg_path,
        "--benchmark-path",
        args.benchmark_path,
        "--output-dir",
        args.output_dir,
        "--seeds",
        args.seeds,
    ]
    if args.quick:
        cmd.append("--quick")
    return subprocess.run(cmd, check=False).returncode


def cmd_fetch_data(args: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "fetch_data.py"
    cmd = [
        sys.executable,
        str(script),
        "--config",
        args.config,
        "--kg-path",
        f"{args.output_dir}/kg.json",
        "--bench-path",
        f"{args.output_dir}/benchmark.json",
    ]
    return subprocess.run(cmd, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    """CLI main entry point."""
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "serve": cmd_serve,
        "demo": cmd_demo,
        "benchmark": cmd_benchmark,
        "fetch-data": cmd_fetch_data,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
