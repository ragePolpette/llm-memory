# Contributing

## Scope

This project is a local-first MCP memory tool. The target is a single-user or small-team codebase, not a public SaaS.

## Local Setup

```bash
pip install -e ".[dev]"
pytest -q
```

The server reads the process environment only; [.env.example](.env.example) lists the variables.

Useful entrypoints:

- `python -m src.mcp_server.server`
- `python -m src.mcp_server.http_server`

## Workflow

1. Create a branch from `main`: `feature/<short-name>` or `fix/<short-name>`.
2. Keep the change scoped to one coherent slice.
3. Add or update tests.
4. Run the quality gate below.
5. Push the branch and open a pull request using the template.
6. Merge after review.

## Quality Gate

Before opening a PR:

```bash
ruff check src tests
pytest -q
pytest --cov=src --cov-report=term-missing --cov-report=xml -q
```

Coverage is enforced at 82% through `pyproject.toml`. See [docs/QUALITY_GATE.md](docs/QUALITY_GATE.md).

The v2 tool contract (the seven tools over real HTTP) is covered by:

```bash
pytest tests/test_contract_http.py -q
```

CI runs the suite on ubuntu-latest and on Debian 12 (SQLite 3.40): the store must not need SQLite features newer than 3.37.

Also:

- update docs when behavior changes
- keep the documented MCP tool surface aligned with the runtime shipped in this repo
- avoid introducing legacy config or outdated docs

## Security Rules

- Never commit secrets, real `.env` files, encryption keys, or local databases. `.gitignore` excludes them; do not weaken it.
- Use `.env.example` for new configuration keys, with safe defaults.
- Never log content, queries or argument values; keep secret rejection ahead of any write or embedding request.
- The embedding provider is configuration: keep full-text recall working with `MEMORY_EMBEDDING=off` and with the provider down.
- New runtime dependencies go in `pyproject.toml` and `requirements.lock` (pinned, with hashes).
- Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Releases

Use [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md) when preparing a release.
