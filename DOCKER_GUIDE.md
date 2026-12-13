# Docker Guide

The image runs the v2 HTTP server on Debian 12 (Python 3.11, SQLite 3.40) with the pinned runtime dependencies of `requirements.lock`, as the unprivileged `app` user (uid 10001).

## Start with Docker Compose

The container binds to `0.0.0.0` internally, so the server requires `LLM_MEMORY_API_TOKEN` (the MCP token); Compose refuses to start without it. The admin token does not satisfy this check because it does not protect `/mcp`. Put the values in a `.env` file next to `docker-compose.yml` (Compose reads it) or export them:

```bash
export LLM_MEMORY_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export LLM_MEMORY_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"   # optional, see below
export FIREWORKS_API_KEY=...          # optional: vector recall
docker compose up -d --build
docker compose logs -f llm-memory
```

The port is published on the host loopback interface only:

- `http://127.0.0.1:8767/health` (public)
- `http://127.0.0.1:8767/mcp` (requires `Authorization: Bearer $LLM_MEMORY_API_TOKEN`)
- `http://127.0.0.1:8767/admin/*` (requires `LLM_MEMORY_ADMIN_TOKEN` if set, otherwise the same API token)

`LLM_MEMORY_ADMIN_TOKEN` is optional: the Compose file does not forward it, so to use it add `- LLM_MEMORY_ADMIN_TOKEN=${LLM_MEMORY_ADMIN_TOKEN:-}` to the service environment. With it, `/admin/*` can be used with a separate secret from the one the MCP clients carry.

The standard image does not bundle the optional Anon Core wheel, so a configured embedding provider receives unmasked input. Set `MEMORY_EMBEDDING=off` to skip embedding attempts entirely.

For masking before embedding, use a **private derived image**. Build the standard image, then install a trusted wheel matching the container's CPython 3.11, Linux and CPU architecture in a build step as root (for example, bind-mount the directory containing the wheel for that step; run `python -m pip install --no-deps /wheels/<actual-wheel-name>.whl`). Switch back to `USER app` and point Compose at the derived image with a local override. Keep the image and binary private, and supply `FIREWORKS_API_KEY` only at runtime. To use a different provider, pass the relevant `MEMORY_EMBEDDING_*` variables from [.env.example](.env.example).

## Persistence

The host `./data` directory is mounted at `/data`:

- `/data/memory-v2.db` (with `-wal` and `-shm` while running): the store
- `/data/memory.db`: an optional v1 database, migrated once into the store at first start

On Linux make `./data` writable by uid 10001: `sudo chown -R 10001:10001 ./data`.

Backup while running: `docker compose exec llm-memory python -c "import sqlite3; s=sqlite3.connect('/data/memory-v2.db'); d=sqlite3.connect('/data/backup.db'); s.backup(d)"`, then copy `./data/backup.db`.

## Container settings

The Compose service runs with a read-only root filesystem, a `/tmp` tmpfs, no capabilities and `no-new-privileges`. Logs are JSON lines on stderr (`MEMORY_LOG_FORMAT=json`), one `memory.tool` event per tool call.

## Health check

```bash
curl http://127.0.0.1:8767/health
```

```json
{"status": "ok", "server": "llm-memory", "api": "v2", "mcp_sse_enabled": false, "diagnostics": null}
```

`diagnostics` (store path, embedding provider, active embedding version) is returned only with the token.

## Troubleshooting

- The container exits at once: `docker compose logs llm-memory`. A missing token on a non-loopback bind and a database written by a newer version are refused with a clear message.
- `degraded` in recall results: the embedding provider is missing or failing; recall still answers from text. Check the warnings in the logs.
- Reset: stop the service and remove `./data`, only if you want to delete all memory.

## Note

This configuration is meant for one workstation or a small trusted team, not for a public, internet-facing deployment: the token is one shared secret and there is no TLS. See [SECURITY.md](SECURITY.md). For stdio clients, run the server outside the container against the same database file, or use an HTTP-to-stdio bridge.
