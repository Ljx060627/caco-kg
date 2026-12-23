# Contributing Guide

Thanks for your interest in improving `caco-kg`. This project is an individual course project and follows a branch-and-pull-request workflow so that tests and code style are checked before any change reaches `main`.

## Development Setup

1. Create a Python 3.11+ virtual environment and install the package in editable mode with development dependencies:

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -e ".[dev,exp]"
   ```

2. Copy `.env.example` to `.env` only if you want to run live LLM experiments. Unit and integration tests never require external network access or API keys.

## Branch and Commit Conventions

- Keep `main` stable and runnable. Open a short-lived branch from `main` (for example `feat/contrastive-rerank`, `fix/mcts-budget`, `docs/readme-metrics`).
- Use Conventional Commits with a clear scope and imperative summary, for example:
  - `feat(search): add calibrated heuristic scaling to A star`
  - `fix(factcheck): reject hop-count mismatch before reranking`
  - `test(calib): add temperature scaling monotonicity test`
  - Avoid vague messages such as `update` or `fix bug`.

## Pull Request Checklist

1. Link the related issue using `Closes #<issue-number>` in the pull request body.
2. Add or update unit/integration tests for behavior changes. Tests must be deterministic, fast, and offline.
3. Run the same gates as CI locally before requesting review/merge:

   ```bash
   ruff check .
   ruff format --check .
   pytest -q
   ```

4. Update `docs/` or `README.md` when public behavior, configuration keys, or metrics definitions change.
5. Prefer squash merge into `main` after CI passes.
