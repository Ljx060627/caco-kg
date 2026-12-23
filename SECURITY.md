# Security Policy

## Supported Versions

Security and robustness fixes are applied on the latest tagged release (`v1.0.x`) and the `main` branch.

## Handling Secrets and Personal Data

- **API keys and tokens** must only be provided through environment variables (for example `LLM_API_KEY` or `OPENALEX_API_KEY`) or an untracked local `.env` file. Never commit `.env`, keys, cookies, or authorization headers to Git.
- Logs and exception messages in the LLM client intentionally omit HTTP `Authorization` headers and request credentials.
- Datasets are fetched from public endpoints by scripts in `scripts/`; raw datasets and caches stay in gitignored directories (`data/raw/`, `data/cache/`, `runs/`).
- Experiment artifacts under `results/` store only aggregated metrics, anonymized benchmark IDs, and non-sensitive model outputs (no credentials).

## Reporting a Vulnerability

If you discover a security issue (such as accidental secret exposure in code or unsafe path handling), please open a GitHub issue **without pasting any live secret values**, or use GitHub's private vulnerability reporting if enabled on the repository.
