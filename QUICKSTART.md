# Quickstart

From a clone to the first recall, in five steps. Commands for Linux/macOS; on Windows PowerShell set variables with `$env:NAME = "value"`.

## 1. Install

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install --require-hashes -r requirements.lock
python -c "import sqlite3; print(sqlite3.sqlite_version)"   # 3.37 or newer
```

For development (tests, lint) use `pip install -e ".[dev]"` instead.

## 2. Configure

```bash
export LLM_MEMORY_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"   # optional: only for /admin/*
export FIREWORKS_API_KEY=...        # optional: vector recall with Fireworks qwen3-embedding-8b
```

MCP clients need no token on loopback. `LLM_MEMORY_ADMIN_TOKEN` is only for the `/admin/*` endpoints (step "Inspect"); set `LLM_MEMORY_API_TOKEN` as well only if you want `/mcp` itself to require a bearer token (mandatory for a non-loopback bind), and then every client needs it. Without `FIREWORKS_API_KEY`, recall works on full-text search and reports `degraded`; set `MEMORY_EMBEDDING=off` to never contact a provider, or point `MEMORY_EMBEDDING_*` at a local Ollama (see [.env.example](.env.example)). The server reads only the process environment; `.env` files are not loaded.

## 3. Run

```bash
python -m src.mcp_server.http_server
curl http://127.0.0.1:8767/health
curl -H "Authorization: Bearer $LLM_MEMORY_ADMIN_TOKEN" http://127.0.0.1:8767/health   # with diagnostics
```

The store is created at `./data/memory-v2.db` (`MEMORY_STORE_PATH`). `scripts/serve.py` is a cross-platform launcher (`--transport stdio`, `--port 9000`).

## 4. Connect a client

Claude Code, in the project's `.mcp.json`:

```json
{
  "mcpServers": {
    "llm-memory": { "type": "http", "url": "http://127.0.0.1:8767/mcp" }
  }
}
```

Codex, in `~/.codex/config.toml`:

```toml
[mcp_servers.llm-memory]
url = "http://127.0.0.1:8767/mcp"
```

The token header is needed only when the server runs with `LLM_MEMORY_API_TOKEN`. Then add `"headers": { "Authorization": "Bearer ${LLM_MEMORY_API_TOKEN}" }` to the Claude Code entry and `bearer_token_env_var = "LLM_MEMORY_API_TOKEN"` to the Codex one; the variable must be set in the environment that starts the client.

## 5. First calls

Create the project once:

```json
{"tool": "memory.projects", "arguments": {"action": "create", "project_id": "my-project", "display_name": "My project"}}
```

Record what happened:

```json
{"tool": "memory.note", "arguments": {"project_id": "my-project", "event_type": "error",
  "content": "Deploy to staging fails with ERR-4521 when the database migration has not run.",
  "context": "staging pipeline", "agent_id": "claude-code"}}
```

Save what should guide future work, citing the episode id returned above:

```json
{"tool": "memory.save", "arguments": {"project_id": "my-project", "type": "lesson",
  "statement": "Run the database migrations before deploying to staging.",
  "why": "Without them the deploy fails with ERR-4521.",
  "evidence": [{"kind": "episode", "ref": "<episode id>"}], "agent_id": "claude-code"}}
```

Recall it, by identifier or by meaning:

```json
{"tool": "memory.recall", "arguments": {"project_id": "my-project", "query": "what must happen before a staging deploy?"}}
```

When it stops being true, replace it:

```json
{"tool": "memory.save", "arguments": {"project_id": "my-project", "type": "fact",
  "statement": "Migrations now run automatically in the staging pipeline.", "supersedes": "<memory id>"}}
```

Then add the agent instructions from the README ("Using it as the agent's memory") to `CLAUDE.md` or `AGENTS.md`, so agents call these tools without being asked.

## Prepare to edit

Save a file-scoped rule, then look it up before touching the files:

```json
{"tool":"memory.save","arguments":{"project_id":"my-project","type":"constraint","statement":"Keep migration SQL portable.","paths":["db/**/*.sql"]}}
{"tool":"memory.for_files","arguments":{"project_id":"my-project","paths":["db/schema.sql","db/migrations/next.sql"]}}
```

With a shared worktree key and a unique session ID, check who's working there, then claim it.
Renew while working if needed, or release when done.

```json
{"tool":"memory.claims","arguments":{"project_id":"my-project"}}
{"tool":"memory.claim","arguments":{"project_id":"my-project","worktree":"machine-a/schema-fix","agent_id":"codex-session-42","ttl_minutes":60}}
{"tool":"memory.release","arguments":{"project_id":"my-project","worktree":"machine-a/schema-fix","agent_id":"codex-session-42"}}
```

## Inspect

```bash
curl -H "Authorization: Bearer $LLM_MEMORY_ADMIN_TOKEN" "http://127.0.0.1:8767/admin/projects"
curl -H "Authorization: Bearer $LLM_MEMORY_ADMIN_TOKEN" "http://127.0.0.1:8767/admin/audit?limit=20"
```

`/admin/*` also accepts `LLM_MEMORY_API_TOKEN` when no admin token is set.

## Test

```bash
pip install -e ".[dev]"
pytest -q
```
