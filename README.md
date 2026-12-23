# CaCoKG

[![CI](https://github.com/Ljx060627/caco-kg/actions/workflows/ci.yml/badge.svg)](https://github.com/Ljx060627/caco-kg/actions/workflows/ci.yml)

Calibration-and-contrastive knowledge graph multi-hop reasoning with hallucination suppression (纯 Python 与 NumPy 实现的学术知识图谱多跳推理、小样本校准与对比事实校验核心库).

## Overview

CaCoKG investigates a unified question: **how can multi-hop question answering over knowledge graphs keep reliable evidence chains when upstream entity-linking anchors are noisy, heuristic weights overfit to anchors, and external LLM-style soft guidance is hallucinated?**

This package implements the core algorithmic stack:

- **Property graph + RDF/RDFS materialization** (`caco_kg.kg`): typed entities, traversable relations, provenance tracking, RDFS domain/range and inverse-edge materialization, and a forward-chaining production rule engine with independent derived-fact storage.
- **State-space search kernels** (`caco_kg.search`): BFS, A* with heuristic weights, MCTS, Top-K candidate-pool A*, and L2-regularized genetic algorithm (GA) heuristic tuning with tournament selection and elitism.
- **Few-shot calibration** (`caco_kg.calib`): shrinkage feature mean/covariance calibration (FMC), diagonal CORAL alignment regularization (DAR), cross-validation gated prototype adaptation (PAU), and temperature scaling to avoid few-shot overfitting.
- **Contrastive relation-intent encoding and fact-checking** (`caco_kg.contrastive`): InfoNCE-style two-tower contrastive projection for query intent vs. relation semantics, contrastive reranking and margin filtering, and multi-aspect path fact verification (edge existence, exact hop count, terminal answer type, relation-intent similarity, and bridge-name grounding).
- **Gated LLM guidance and hallucination guard** (`caco_kg.llm`): score divergence gating, budget guards, and a deterministic offline `SimulatedGuidance` generator for zero-cost reproducible experiments, plus an OpenAI-compatible API client wrapper (disabled by default).

## Installation

Requirements: Python >= 3.11 (tested on 3.11 and 3.12).

```bash
python -m pip install -e ".[dev]"
```

## Quick Example (Core Library)

```python
from caco_kg.kg.builder import load_kg
from caco_kg.pipeline import CaCoKGConfig, CaCoKGPipeline

kg, meta = load_kg("path/to/kg.json")
pipe = CaCoKGPipeline(kg, CaCoKGConfig(max_expansions=120))
```

Full benchmark scripts, REST API and web visualization are organized in the repository's feature modules. All default experiments run offline without any paid LLM API.

## REST API and Interactive Web UI

Start the local Flask server (defaults to offline simulator guidance, `enable_live_llm=False`):

```bash
# Prepare processed KG and benchmark first (see data/README.md), or pass --kg-path / --results-dir
caco-kg serve --kg-path data/processed/kg.json --benchmark-path data/processed/benchmark.json --results-dir results
# Or run as a module on 127.0.0.1:5055:
python -m caco_kg.server.app --port 5055
```

Open `http://127.0.0.1:5055/` in a browser. The vanilla HTML/CSS/JS frontend has three tabs:

1. **交互推理对抗**: presets from the held-out test split, sliders for link-noise rate and simulated hallucination rate, multi-method comparison cards, highlighted SVG subgraph evidence chains, and candidate verification / self-correction logs.
2. **实验结果看板**: loads reproducible summary JSON files from `results/` (main comparisons, ablations, noise/hallucination curves, few-shot ECE calibration, and offline XQuAD RAG tables). All results shown are produced by offline controlled simulations without external paid LLM API calls.
3. **方法与架构**: explains how the five classroom reports map onto the CaCoKG closed loop.

### Main REST Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/health` | Server status, KG entity/edge counts, artifact load state, `live_llm_available` |
| GET | `/api/presets` | Curated demonstration presets from the test split |
| GET | `/api/sample` | Random held-out test query |
| POST | `/api/query` | Run 1–6 selected methods and return answers, paths, traces, candidate checks and subgraphs |
| GET | `/api/experiments` | Aggregated offline experiment summary JSON files |
| GET | `/api/graph_stats` | KG statistics and a small sample subgraph |

## Tests and Code Quality

```bash
ruff check .
ruff format --check .
pytest -q --cov=caco_kg --cov-report=term-missing --cov-fail-under=70
```

## License

Code is released under the MIT License (see `LICENSE`). Knowledge graph source data (OpenAlex) is CC0; XQuAD text data is CC BY-SA 4.0.
