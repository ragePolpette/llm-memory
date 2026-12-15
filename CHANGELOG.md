# Changelog

All meaningful user-visible changes should be summarized here when cutting a public-ready release.

## Unreleased

### Removed

- The v1 runtime, which the HTTP and stdio servers have not used since v2: `src/service/`, `src/storage/`, `src/vectordb/`, `src/embedding/`, `src/interop/`, `src/security/`, `src/bootstrap.py`, `src/models.py`, `src/mcp_server/tools.py`, the `llm-memory-fast-distill` CLI and the `legacy` and `crypto` extras, together with their tests, `scripts/legacy/`, `scripts/download_model.py`, `scripts/build_finetune_dataset.py` and the v1 interop file `memory.md`. The one-shot import of a v1 database stays (`src/store_v2/migrate_v1.py`); its test now migrates a real v1 database kept in `tests/fixtures/`.
- `src/config.py` holds only the HTTP transport settings. The v1 variables (`EMBEDDING_*`, `DEDUP_*`, `RANKING_*`, `MEMORY_ENCRYPTION_*`, `MEMORY_PRIVACY_*`, `MEMORY_STORAGE_BACKEND`, `MEMORY_VECTOR_BACKEND`, model cache directories and the others) are no longer read. The server no longer sets `HF_HOME`, `TRANSFORMERS_CACHE` or telemetry variables.

### Added

- `memory.digest`: the memories worth knowing before any question, one line each (every active constraint and every high-impact memory of the project, then the global ones), with id, type, impact and `paths`. The title is the stored one or the first clause of the statement. It is the index of what exists, so an agent sees a rule it would never have thought to search for.
- `POST /api/tool/<name>`: any tool over a plain request, without an MCP session, for callers that cannot speak MCP (hooks). It goes through the same call as `/mcp` (same validation, same log) and takes the same bearer token. Errors map to 400, 404, 409 and 500.
- `integrations/claude_code/`: Claude Code hooks that bring memories to the model: the digest at `SessionStart`, matching memories at `UserPromptSubmit`, and the rules whose `paths` match the file about to be edited at `PreToolUse`. They never block a session. Setup in that folder's README.
- `memory.save` accepts a `title`: a short headline (one line, 120 characters at most) in the words someone would search with. It is searched first by full text (weight above the statement), leads the text sent for embedding, and comes back in `recall`, `get`, `list` and `for_files`. Memories saved before keep an empty title. Schema migration 4 adds the column and rebuilds the memories full-text index; existing rows are kept.
- `python -m eval.recall.run`: recall quality (hit@1, hit@3, MRR, items and characters returned) of a running server on questions you write yourself; see `eval/recall/`.
- File-scoped memories and advisory worktree claims. `memory.save` accepts `paths` (repo-relative globs: `*` and `?` stay in one segment, `**` spans zero or more segments, `[` and `]` are literal so `app/[id].tsx` works); `memory.for_files` returns the active memories whose globs match the files you are about to edit, plus matching global rules, locally and without an embedding request. `memory.claim`, `memory.claims` and `memory.release` record which agent works in a shared worktree key (default 60 minutes, at most 24 hours); a claim never blocks editing or git. Schema migration 3 adds `memories.paths_json` and `worktree_claims`; it is additive and keeps existing memories unscoped.
- `LLM_MEMORY_ADMIN_TOKEN`: an optional bearer token only for `/admin/*`. When set it is the token `/admin/*` accepts; `LLM_MEMORY_API_TOKEN` is still accepted there as a fallback, so existing setups keep working, and when both are set either one opens `/admin/*`. It never opens or protects `/mcp`, `/sse` and `/messages/`, which still require `LLM_MEMORY_API_TOKEN` only when that is set: a setup can run with no token for MCP clients and a separate admin key. `/health` returns diagnostics to callers authorized with either token (`admin_auth_enabled` in the transport diagnostics). A non-loopback bind still requires `LLM_MEMORY_API_TOKEN`. A blank token variable now counts as unset (before, a whitespace-only `LLM_MEMORY_API_TOKEN` satisfied the bind check). The `403` message for `/admin/*` names both variables.
- `memory.recall` reports each item's `similarity` and the answer's `best_similarity`. Deciding that nothing answers the question is left to the calling agent.
- Every tool call logs one `memory.tool` event (tool, outcome, project, duration, counts; never content or queries). `MEMORY_LOG_FORMAT=json` writes all logs as one JSON object per line.
- `MEMORY_EMBEDDING_QUERY_TIMEOUT_S` (default 5) and `MEMORY_EMBEDDING_QUERY_RETRIES` (default 1) bound how long a recall waits for its query vector.
- Writes that state a secret in prose ("the db password is …", "la password del db è …") are rejected like `password = …`.

### Fixed

- The v2 store works on SQLite 3.37 and newer (Debian 12, Ubuntu 22.04): its full-text tables no longer use `contentless_delete` (SQLite 3.43+), which kept the server from starting. Schema migration 2 converts databases created with the previous tables, rebuilding the index from the stored rows.
- A recall no longer blocks the server: tool calls run off the event loop, the query embedding fails fast, and after a provider failure vector search pauses for 30 seconds while recall answers from text. Before, every recall with an unreachable provider waited for all retries (minutes with a hanging provider) and stalled every other session and `/health`.
- The background indexer no longer stops for good on a store error: an item that cannot be embedded (e.g. a zero vector) is set aside and the queue moves on; unexpected errors are logged and retried.
- Only transient HTTP errors (408, 425, 429, 500, 502, 503, 504) are retried by the embedding adapter.
- `MEMORY_EMBEDDING_API_KEY_ENV=` (set and empty) sends no key, as documented, instead of falling back to `FIREWORKS_API_KEY`.
- `memory.list` with `kind=memory` applies `since` before `limit`.
- `include_closed` and `include_global` must be booleans: the string `"false"` was read as true.
- A `TypeError` raised inside an operation is reported as an internal error instead of `invalid_argument`.
- The v2 HTTP server no longer creates the v1 directories (models, import/export) next to the code at startup.
- Warnings of the v2 store, indexer and recall reach the log in the configured format.

### Changed

- `memory.recall` no longer stops at the first item that does not fit `budget_chars`: it skips it and keeps looking for shorter ones further down. Items longer than `max_item_chars` (default 4000, 200 to 20000) are clipped, marked `clipped: true`, and `memory.get` returns them whole. Imported notes are whole files of 2 to 4 KB, which left a typical recall with one or two items. The defaults are wider, from what the stored text measures (curated memories: 99% under 1,300 characters, never over 2,000; imported notes: median 1,767, 12% over 4,000): `limit` 10 (was 8), `budget_chars` 12000 (was 6000), `max_item_chars` 4000, so a memory is never clipped and only the longest notes are.
- `sentence-transformers` (and with it PyTorch) moved to the optional `legacy` extra: only the v1 runtime uses it.
- `requirements.lock` pins the runtime dependencies with hashes; the Docker image installs from it on Debian 12, with v2 settings, JSON logs and a read-only root filesystem in Compose.

### Docs

- README, QUICKSTART, DOCKER_GUIDE, SECURITY and `.env.example` rewritten for the v2 server: client configuration for Claude Code and Codex, agent instructions for using it as the agent's memory, configuration reference, operations. Removed the unused `config.local.example.env`.

- HTTP server no longer crashes at startup: the lifespan logged startup diagnostics through the standard library logger with keyword arguments and raised `TypeError`.
- The stdio server writes logs to stderr only; stdout is reserved for JSON-RPC messages.
- `memory.export` only exports entries the caller can read. Private entries of other agents are no longer included, and `format=sqlite` now writes a standalone database with only those entries (plus their embeddings and the project record) instead of copying the whole database, audit log and fast memory included.
- SQLite connections use a 30 second busy timeout and enable foreign keys on every connection, not only at schema creation.
- An entry and its vector are written in a single transaction, so a failure while storing the vector no longer leaves an entry behind.
- The `sentence-transformers` embedding fingerprint no longer includes the vector dimension, which changed once the model was loaded and produced a different embedding version between calls.
- Writes no longer silently switch the active embedding version to the current provider.

### Changed

- Behavior change: `memory.add` (and imports) reject a write with `reason: embedding-failed` when the embedding provider fails or returns an empty vector, instead of storing an entry without a vector. `memory.promote_fast` aborts with an error in the same situation.
- Behavior change: when the active embedding version differs from the configured provider, the server logs an `embedding_version_mismatch` warning at startup and `memory.search` is refused until `memory.reembed` is run without `model_id`/`dim`. Re-embedding with an explicit model and `activate=true` switches the running process to that provider; update `EMBEDDING_MODEL`/`EMBEDDING_DIM` to keep it after a restart.
- Behavior change: existing `sentence-transformers` deployments get a new embedding version id because of the fingerprint fix and must run `memory.reembed` once before semantic search works again.
- Behavior change: `/admin/*` HTTP endpoints require `LLM_MEMORY_API_TOKEN` and return `403` when it is not configured. `/mcp`, `/sse` and `/messages/` require the bearer token when it is set. `/health` hides diagnostics from unauthenticated callers when a token is set.
- Behavior change: the HTTP server refuses to start on a non-loopback `MCP_MEMORY_HOST` without `LLM_MEMORY_API_TOKEN`.
- Docker Compose publishes the port on `127.0.0.1` only and requires `LLM_MEMORY_API_TOKEN`; the image runs as an unprivileged `app` user (uid 10001) and installs the `crypto` extra.
- Passphrase-derived encryption keys use a random per-installation salt stored next to the database (`<MEMORY_SQLITE_PATH>.salt`, mode 0600). Payloads encrypted with the previous static salt remain readable. Copy the salt file together with the database when moving encrypted data with a passphrase key.
- `cryptography` is now declared as the optional `crypto` extra (`pip install "llm-memory[crypto]"`).
- Tool `limit` arguments are capped at 100 (`search_inference_memory` at 50).
- The stderr activity log records a short SHA-256 prefix and the length of content, queries, reasons and summaries instead of a text preview.
- Tool descriptions, the `memory.about` payload, docstrings and messages are in English.
- Removed the unused `fastmcp` and `pyyaml` dependencies.
- All use of `mcp` transport internals is isolated in `src/mcp_server/mcp_transport.py`; the legacy SSE endpoint no longer relies on the private `request._send`.
- Replaced the Windows `.bat` launchers with the cross-platform `scripts/serve.py`.

### Docs

- README and quickstart synced with the active fast-memory distillation workflow
- Removed internal planning and prompt markdown files from the public docs surface
- Release checklist added in `docs/RELEASE_CHECKLIST.md`
- Coverage support and a documented local quality gate added in `docs/QUALITY_GATE.md`
