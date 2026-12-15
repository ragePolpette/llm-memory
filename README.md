# llm-memory

Persistent memory for AI agents that works the same across clients and model providers. One MCP server, one SQLite file: Claude Code, Codex, Claude Desktop or any other MCP client read and write the same project memory.

[![CI](https://github.com/ragePolpette/llm-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/ragePolpette/llm-memory/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

## Why

Every agent harness has its own memory, and it stays inside that harness. `llm-memory` keeps what matters about a project outside any single client: a decision taken with Claude Code is recalled by Codex the next day, a preference saved once applies everywhere. Memory is per project, inspectable, audited, and never silently rewritten.

## What it stores

- **Episodes** (`memory.note`): what happened, as it happened. An error, a test run, an observation. Cheap and unfiltered. They expire after 60 days unless a memory cites them, or never with `ttl_days: 0`.
- **Memories** (`memory.save`): what should guide future work. Five types: `decision`, `lesson`, `fact`, `constraint`, `preference`. One self-contained sentence, a `why` (required for decisions and lessons), optional `how`, impact, confidence and evidence (episodes, other memories, external references such as a PR URL).
- **Projects**: every item belongs to one. `__global__` holds rules valid everywhere and is included in every recall. Writes to an unknown project are rejected, so a typo cannot create a new silo.

A memory that is no longer true is closed (`memory.supersede`, or `memory.save` with `supersedes`), not deleted: it leaves normal recall and stays available as history. An identical active memory is never stored twice.

## How recall works

`memory.recall` runs two searches and fuses them with Reciprocal Rank Fusion:

- full-text (SQLite FTS5, BM25) for exact identifiers: ticket ids, config keys, error codes;
- vectors for meaning and for the other language (Italian question, English note).

The answer is cut to `budget_chars`, so the caller bounds what lands in its context. Each item reports its cosine `similarity` to the question and the answer reports `best_similarity`: items being returned does not mean they answer the question, and the agent should say it does not know when none does (see [eval/abstention](eval/abstention/README.md)).

Recall never fails because of the embedding provider. Without a provider, with the provider down, or while new items wait for their vector, it answers from full-text search and says so in `degraded`. After a provider failure, vector search pauses for 30 seconds so the next recalls answer at once.

## Safety

- Writes containing a secret (API keys, tokens, private keys, passwords, credentials in URLs, also stated in prose) are rejected, not redacted: the error names the field and the kind, never the value.
- Every write and its audit row commit in one transaction; rejected writes are audited without their content.
- Logs record which tool ran, its outcome and timing, never content or queries.
- The HTTP transport binds to loopback by default and supports a bearer token; `/admin/*` always requires it.

See [SECURITY.md](SECURITY.md) for the threat model.

## Requirements

- Python 3.11 or newer, with the standard `sqlite3` module built on SQLite 3.37+ with FTS5 (Debian 12, Ubuntu 22.04 and newer, the python.org builds).
- For vector recall, an OpenAI-compatible embeddings endpoint. The default is Fireworks `qwen3-embedding-8b` and needs a Fireworks API key; a local Ollama works too. Without one, recall is full-text only.

## Quick start

```bash
pip install --require-hashes -r requirements.lock   # pinned runtime dependencies
export FIREWORKS_API_KEY=...                         # optional: enables vector recall
export LLM_MEMORY_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"   # optional: /admin/*
python -m src.mcp_server.http_server                 # http://127.0.0.1:8767/mcp
curl http://127.0.0.1:8767/health
```

On loopback no token is needed to use the memory; `LLM_MEMORY_ADMIN_TOKEN` only enables the `/admin/*` endpoints. See [Authentication](#authentication).

The database is created at `./data/memory-v2.db`. On Windows PowerShell use `$env:NAME = "value"` instead of `export`. For stdio clients: `python -m src.mcp_server.server`. Step by step, with the first calls: [QUICKSTART.md](QUICKSTART.md). In Docker: [DOCKER_GUIDE.md](DOCKER_GUIDE.md).

## Connect your clients

The server is one HTTP endpoint. A local single-user setup runs without `LLM_MEMORY_API_TOKEN` (the endpoint is then reachable on loopback only) and clients need no header. The `Authorization` header in the examples below is needed only when `LLM_MEMORY_API_TOKEN` is set, for instance behind a non-loopback bind: every client then uses the same token, kept in an environment variable rather than in the config file.

**Claude Code** (`.mcp.json` in a project, or the user-scoped config), without a token:

```json
{
  "mcpServers": {
    "llm-memory": { "type": "http", "url": "http://127.0.0.1:8767/mcp" }
  }
}
```

or `claude mcp add --transport http llm-memory http://127.0.0.1:8767/mcp`. With `LLM_MEMORY_API_TOKEN` set on the server, add the header:

```json
{
  "mcpServers": {
    "llm-memory": {
      "type": "http",
      "url": "http://127.0.0.1:8767/mcp",
      "headers": { "Authorization": "Bearer ${LLM_MEMORY_API_TOKEN}" }
    }
  }
}
```

or `claude mcp add --transport http llm-memory http://127.0.0.1:8767/mcp --header 'Authorization: Bearer ${LLM_MEMORY_API_TOKEN}'` (single quotes, so the shell does not expand the variable). Check with `claude mcp list` that the variable is resolved.

**Codex** (`~/.codex/config.toml`):

```toml
[mcp_servers.llm-memory]
url = "http://127.0.0.1:8767/mcp"
# only when the server has LLM_MEMORY_API_TOKEN set:
bearer_token_env_var = "LLM_MEMORY_API_TOKEN"
```

**Other clients**: any MCP client with streamable HTTP and custom headers. Clients that only speak stdio can run `python -m src.mcp_server.server` against the same database file, or use an HTTP-to-stdio bridge.

## Using it as the agent's memory

Tools alone do not make an agent remember: it needs to know when to call them. Put instructions like these in the file your harness always loads (`CLAUDE.md`, `AGENTS.md`, a system prompt), with your project id:

```markdown
## Memory (llm-memory MCP)

Project id: `my-project`. Rules valid in every project live in `__global__`.

- Before starting a task, and before a choice that may have been made already, call
  `memory.recall` with the subject in a few words (identifiers verbatim). If no item
  answers the question, say you do not know; do not treat a returned item as an answer.
- When a decision is taken, a lesson is learned the hard way, a fact about the project
  is established or the user states a preference, call `memory.save`: one self-contained
  sentence, `why` for decisions and lessons, evidence when you have it.
- When entering a worktree, check `memory.claims`, then use `memory.claim` with a
  session-specific `agent_id` and the agreed worktree key. If already claimed, coordinate
  or use a different worktree. Renew while working; release when finished.
- Before editing known files, call `memory.for_files` with their repo-relative paths.
  Save file-specific constraints with `paths` so they can be found without a search query.
- Record errors, test results and observations worth keeping for a while with
  `memory.note` (cheap; they expire unless a memory cites them).
- When a saved memory is no longer true, save the new one with `supersedes`.
- Never store secrets: say where they live (e.g. "the key is in the vault entry db.dev").
- Pass `agent_id` (e.g. `claude-code`, `codex`) so the audit log shows who wrote what.
```

Create the project once: `memory.projects` with `action: "create"`. To make `llm-memory` the only memory of Claude Code, turn off its built-in auto memory (`"autoMemoryEnabled": false` in settings, or `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`) once the instructions above are in place.

## Tools

| Tool | Purpose | Main arguments |
|---|---|---|
| `memory.note` | Record an episode | `project_id`, `content`, `event_type`, `context`, `tags`, `metadata`, `ttl_days` |
| `memory.save` | Save a structured memory | `project_id`, `type`, `statement`, `why`, `how`, `impact`, `evidence`, `confidence`, `supersedes`, `paths` |
| `memory.supersede` | Close a memory that is no longer true | `memory_id`, `reason`, `replacement_id` |
| `memory.recall` | Hybrid search in a project plus `__global__` | `project_id`, `query`, `kinds`, `include_closed`, `limit`, `budget_chars` |
| `memory.get` | One memory (with sources and validity) or episode | `id` |
| `memory.list` | Latest episodes of a kind or memories of a type, no query | `project_id`, `kind`, `event_type`, `type`, `since`, `limit` |
| `memory.projects` | List or create projects | `action`, `project_id`, `display_name`, `description` |
| `memory.for_files` | Find active memories by repo-relative file paths | `project_id`, `paths`, `include_global`, `limit` |
| `memory.claim` | Acquire or renew a temporary worktree claim | `project_id`, `worktree`, `agent_id`, `ttl_minutes` |
| `memory.claims` | List live worktree claims (optionally for one worktree) | `project_id`, `worktree`, `limit` |
| `memory.release` | Release your claim | `project_id`, `worktree`, `agent_id` |

Every tool accepts `agent_id`. Results are JSON; errors come back as `{"ok": false, "error": {"code", "message", "details"}}` with `isError` set, and the message says what to change. Codes: `invalid_argument`, `not_found`, `conflict`, `secret_rejected`, `unknown_tool`.

### File scope and worktree coordination

`memory.digest` lists what exists, one line per memory: every active constraint and every high-impact memory of
the project, then the global ones. An agent that reads it at the start of the work sees rules it would never have
thought to search for. `POST /api/tool/<name>` runs any tool with a plain JSON body (no MCP session, same bearer
token as `/mcp`), which is what `integrations/claude_code/` uses to hand the digest, the memories that match a
prompt and the rules for a file to Claude Code without the agent having to ask.

Give a memory a `title`: one line, in the words you would search with ("Restoring the office VPN"),
not a label. It is searched first, leads the text that is embedded, and shows in every listing; a
statement full of paths and addresses is a poor thing to match a question against. `memory.recall`
returns at most `budget_chars` of text and clips an item longer than `max_item_chars` (it says so with
`clipped`; `memory.get` returns the whole item). `eval/recall/` measures how well recall answers your
own questions.

`memory.recall` answers a semantic or keyword question. `memory.for_files` looks up rules
even when the caller doesn't know which words to search for. Save a memory with `paths`,
for example `["db/**/*.sql", "views/**/item?12.xsl"]`, and query with concrete paths such as
`["db/schema.sql", "views/admin/itemA12.xsl"]`. Matching is case-sensitive and normalizes
Windows separators. `*` and `?` don't cross directories; `**` as a whole segment matches
zero or more directories (or path components at the end). `[` and `]` are ordinary characters, not
character classes, so `app/[id].tsx` matches that file. Paths must be relative to the repository.
The lookup returns active matching memories, including matching global memories by default, with
`matched_paths` and `truncated` indicating whether more matches exist than the requested limit.
Unscoped and closed memories don't participate. The lookup does not read files or call an embedder.

Claims are stored separately from memories: they do not appear in recall or get embedded.
All agents must use the same project and worktree key (e.g. `machine-a/schema-fix`), and each
active session must supply its own `agent_id` (e.g. `codex-session-42`). The TTL defaults to
60 minutes; choose a longer TTL if leaving work in progress, up to 24 hours. An attempt on
someone else's live claim returns `acquired: false` and their claim, without overwriting it.
Renew by calling `memory.claim` with the same agent ID; `memory.release` only releases that
agent's claim. Expired claims are hidden and can be taken over. Claims are advisory, not
identity checks, a Git lock or a hook. The server installs no edit or commit hooks.

## Configuration

Environment variables (see [.env.example](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `MEMORY_STORE_PATH` | `./data/memory-v2.db` | The database |
| `MEMORY_SQLITE_PATH` | `./data/memory.db` | A v1 database there is migrated once into the store at first start (read only) |
| `MEMORY_EPISODE_TTL_DAYS` | `60` | Default lifetime of an episode |
| `MEMORY_SQLITE_VEC` | `auto` | Use the sqlite-vec index when installed (`on`, `off`) |
| `MEMORY_EMBEDDING` | `on` | `off` for full-text recall only: nothing is sent to a provider |
| `MEMORY_EMBEDDING_BASE_URL` | `https://api.fireworks.ai/inference/v1` | OpenAI-compatible endpoint |
| `MEMORY_EMBEDDING_MODEL` | `fireworks/qwen3-embedding-8b` | Model |
| `MEMORY_EMBEDDING_DIM` | `1024` | Vector size |
| `MEMORY_EMBEDDING_API_KEY_ENV` | `FIREWORKS_API_KEY` | Name of the variable holding the key; empty sends no key |
| `MEMORY_EMBEDDING_SEND_DIMENSIONS` | `true` | Send `dimensions` (turn off for providers that reject it) |
| `MEMORY_EMBEDDING_QUERY_TIMEOUT_S` | `5` | How long a recall waits for its query vector |
| `MEMORY_EMBEDDING_QUERY_RETRIES` | `1` | Retries of the query vector on transient errors |
| `MCP_MEMORY_HOST`, `MCP_MEMORY_PORT` | `127.0.0.1`, `8767` | HTTP bind |
| `LLM_MEMORY_API_TOKEN` | unset | Bearer token for `/mcp`, `/sse`, `/messages/`; required for a non-loopback bind. Also accepted by `/admin/*` when no admin token is set (see below) |
| `LLM_MEMORY_ADMIN_TOKEN` | unset | Bearer token for `/admin/*` only; never opens or protects `/mcp` (see below) |
| `MCP_MEMORY_ALLOWED_HOSTS`, `MCP_MEMORY_ALLOWED_ORIGINS` | loopback | Accepted `Host` and `Origin` headers |
| `MEMORY_LOG_FORMAT` | `console` | `json` for one JSON object per line on stderr |

The server reads the process environment only; it does not load `.env` files.

### Embedding providers

Changing provider, model, dimension or query instruction is configuration: a new embedding version becomes active and every item is embedded again in the background, while recall keeps answering from text. Memory text is sent to the provider, so choose it accordingly: a local Ollama (`MEMORY_EMBEDDING_BASE_URL=http://localhost:11434/v1`, `MEMORY_EMBEDDING_MODEL=nomic-embed-text`, `MEMORY_EMBEDDING_DIM=768`, `MEMORY_EMBEDDING_API_KEY_ENV=`, `MEMORY_EMBEDDING_SEND_DIMENSIONS=false`) keeps everything on the machine, and `MEMORY_EMBEDDING=off` sends nothing anywhere. Writes containing secrets are rejected before they reach the store or the provider.

## Authentication

There are two independent tokens, each optional. Use strong random values, for instance `python -c 'import secrets; print(secrets.token_urlsafe(32))'`.

| Endpoint | Token accepted | Without a configured token |
|---|---|---|
| `/mcp`, `/sse`, `/messages/` | `LLM_MEMORY_API_TOKEN` only | open (loopback only) |
| `/admin/*` | `LLM_MEMORY_ADMIN_TOKEN`; if it is unset, `LLM_MEMORY_API_TOKEN`; if both are set, either one | `403` |
| `/health` | public, with diagnostics for callers authorized with either token | everything public |

- `LLM_MEMORY_API_TOKEN` set: `/mcp` (and the legacy `/sse`, `/messages/`) require `Authorization: Bearer <token>`. A missing or wrong token answers `401`.
- `LLM_MEMORY_ADMIN_TOKEN` set: only `/admin/*` is gated by it. MCP clients keep working with no header, and presenting the admin token to `/mcp` neither helps nor is needed. This is the setup for a local installation whose supervisor (a dashboard, a script) reads the audit log and the project list but where MCP clients carry no secret.
- Neither set: `/admin/*` answers `403` and `/mcp` is open on loopback.
- The server refuses to start on a non-loopback `MCP_MEMORY_HOST` without `LLM_MEMORY_API_TOKEN`: the admin token does not protect `/mcp`, so it does not satisfy this check.
- A token that is blank counts as unset. Tokens are compared in constant time and never appear in `/health`.

## HTTP endpoints

- `GET /health`: `{"status": "ok", "server": "llm-memory", "api": "v2", ...}`
- `GET /admin/audit` (needs a token, see [Authentication](#authentication)): audit log, newest first. Filters `entry_id`, `action`, `actor`, `reason`, `since`, `limit`; `after_id=<id>` returns the rows after it oldest first, for gap-free polling.
- `GET /admin/projects`: projects with counts of active and closed memories and episodes.

Audit actions: `note`, `save` (`outcome`: `created`, `duplicate`, `rejected`), `supersede`, `create_project`, `expire_episodes`. Every write payload carries `project_id`.

## Logs

Everything goes to stderr (stdout is the JSON-RPC stream over stdio). Each tool call logs one `memory.tool` event:

```json
{"event": "memory.tool", "tool": "memory.recall", "agent": "claude-code", "ok": true, "project_id": "my-project",
 "duration_ms": 182.4, "items": 5, "mode": "hybrid", "degraded": false, "best_similarity": 0.71, "level": "info"}
```

Failed calls carry `error_code`. Provider failures and indexing problems are logged as warnings.

## Operations

- **Backup**: the store is one SQLite file in WAL mode. Copy it while the server runs with `sqlite3 data/memory-v2.db ".backup backup.db"`, or stop the server and copy `memory-v2.db` (and any `-wal` file).
- **Upgrades**: the schema is versioned (`PRAGMA user_version`) and migrated at startup. A database written by a newer version is refused rather than misread.
- **Migration from v1**: a v1 database at `MEMORY_SQLITE_PATH` is migrated once, keeping ids and audit ids; the v1 file is only read. By hand: `python -m src.store_v2.migrate_v1 --from data/memory.db --to data/memory-v2.db [--dry-run]`.

## Architecture

```text
MCP tools (src/mcp_server/tools_v2.py)       validation of arguments, one log event per call
   |
   v
MemoryServiceV2 (src/store_v2/service.py)    validation, secret rejection, audit payloads
   |
   +--> HybridRetriever (retrieval.py)       BM25 + vectors, RRF, budget, pause after failures
   +--> EmbeddingIndexer (indexer.py)        background embedding queue
   +--> OpenAICompatibleEmbeddings (embeddings.py)
   |
   v
MemoryStore (store.py, schema.py)            SQLite, FTS5, optional sqlite-vec
```

Transports: streamable HTTP (`src/mcp_server/http_server.py`) and stdio (`src/mcp_server/server.py`). The v1 runtime was removed; `src/store_v2/migrate_v1.py` still imports a v1 database once, at first start (`MEMORY_SQLITE_PATH`) or with `python -m src.store_v2.migrate_v1`.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q
pytest --cov=src --cov-report=term-missing -q   # coverage gate: 82%
```

CI also runs the suite on Debian 12 (SQLite 3.40). `requirements.lock` pins the runtime dependencies with hashes; regenerate it when `pyproject.toml` changes. See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/QUALITY_GATE.md](docs/QUALITY_GATE.md).

## Project status

Active development, used daily. The direction is reliability of the local operational model, not a hosted service. Planned: caller identity derived from per-client tokens instead of the `agent_id` argument. See [CHANGELOG.md](CHANGELOG.md).

Built with AI-assisted workflows; architecture, tradeoffs, integration, review and validation were directed by the author.

## License

MIT. See [LICENSE](LICENSE).
