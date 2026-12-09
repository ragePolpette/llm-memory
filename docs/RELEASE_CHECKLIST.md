# Release Checklist

This checklist is for tagging a public-ready version of `llm-memory`.

## Scope

Use this before:

- publishing the repository publicly
- cutting a tagged release
- announcing a meaningful milestone version

## Pre-Release

- [ ] confirm the target version number
- [ ] review `pyproject.toml` version and any user-visible release notes
- [ ] confirm the roadmap items included in the release
- [ ] check `git status` is clean except for intended release changes

## Quality Gate

- [ ] run `ruff check src tests`
- [ ] run `pytest -q`
- [ ] run `pytest --cov=src --cov-report=term-missing --cov-report=xml -q`
- [ ] run `pytest tests/test_contract_http.py -q`
- [ ] confirm CI is green on both jobs (ubuntu-latest and Debian 12)
- [ ] regenerate `requirements.lock` if `pyproject.toml` dependencies changed
- [ ] confirm Docker configuration is valid with `docker compose config`
- [ ] verify the quickstart still matches the shipped runtime

## Product Surface

- [ ] confirm `README.md` describes the active runtime and tool surface
- [ ] confirm `QUICKSTART.md` is aligned with the shipped tools
- [ ] confirm `DOCKER_GUIDE.md` is aligned with the active container setup
- [ ] confirm `CONTRIBUTING.md` still matches the branch and PR workflow
- [ ] confirm `LICENSE` is present and correct

## Runtime Checks

- [ ] verify stdio startup: `python -m src.mcp_server.server`
- [ ] verify HTTP startup: `python -m src.mcp_server.http_server`
- [ ] verify `GET /health` responds with status `ok`
- [ ] verify a recall with the embedding provider unreachable answers from text within seconds

## Release Artifacts

- [ ] update version if required
- [ ] prepare a short release summary
- [ ] create the release commit if needed
- [ ] create and push the git tag
- [ ] create the GitHub release entry

## Post-Release

- [ ] verify the tagged commit matches `main`
- [ ] verify the public repository landing page links to the right docs
- [ ] record the released version and date in project notes if needed
