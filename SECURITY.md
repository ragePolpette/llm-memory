# Security Policy

## Scope

`llm-memory` is a local-first MCP memory service for a single workstation or a small trusted team. This policy covers the code in this repository: the v2 MCP server (stdio and HTTP transports), the v2 store and its embedding adapter, and the v1 runtime kept for migration.

## Threat Model

The design assumes:

- the host running the service is trusted;
- clients that can reach the service are trusted;
- the service is not exposed to the public internet;
- what agents write may be wrong or contain injected instructions: memory is data for the agent, not instructions.

What the code does to reduce risk:

- **Secrets never enter memory.** Writes containing what looks like a secret (API keys and tokens of common providers, private keys, JWTs, bearer tokens, credentials in URLs, `password = ...` assignments and the same stated in prose) are rejected before they reach the store or the embedding provider. The error names the field and the kind of secret, never the value. Detection favours precision: a missed secret is possible, so agents are told to describe where a secret lives instead of its value.
- **Audit.** Every write and its audit row commit in one transaction. Rejected writes are audited with the field names and kinds, without content.
- **Logs without content.** Each tool call logs the tool, outcome, project, duration and counts; never content, queries or argument values. The embedding key is read from the environment at request time and never logged.
- **Transport.** The HTTP transport binds to `127.0.0.1` by default and restricts accepted `Host` and `Origin` headers (`MCP_MEMORY_ALLOWED_HOSTS`, `MCP_MEMORY_ALLOWED_ORIGINS`). Two optional bearer tokens: with `LLM_MEMORY_API_TOKEN` set, `/mcp`, `/sse` and `/messages/` require it. `/admin/*` always requires a token: `LLM_MEMORY_ADMIN_TOKEN` when set, otherwise `LLM_MEMORY_API_TOKEN`; when both are set either one is accepted. With neither, `/admin/*` answers `403`. The admin token never opens or protects the MCP endpoints, so a non-loopback bind still requires `LLM_MEMORY_API_TOKEN`; the server refuses to start without it. Tokens are compared in constant time. `/health` returns diagnostics only to callers presenting either token when a token is configured.
- **Nothing is deleted silently.** Memories are closed, not deleted; episodes expire only when no memory cites them, and each expiry is audited.

## Data sent to third parties

Before calling the configured v2 embedding provider (Fireworks by default), the service masks detected sensitive text in memory documents and queries using a locally installed Anon Core wheel. It withholds inputs containing detected credentials or unresolved findings. No original-to-placeholder mapping is stored. If the optional wheel is absent, the server sends unmasked inputs as in previous versions; if the wheel is installed but broken, the request stops without sending them. The original memory remains in local SQLite; data already sent by an older version cannot be recalled.

Rule-based detection is not a guarantee of anonymity: unrecognised data and identifying context may still leave the machine. Use `MEMORY_EMBEDDING=off` for full-text recall with no embedding network traffic. The v1-only `MEMORY_ALLOW_OUTBOUND_NETWORK` setting does not control the v2 server.

## Not Covered

- Fine-grained authorization: the MCP bearer token is one shared secret (and the admin token another, for `/admin/*` only), and agent identity (`agent_id`) is self-declared in tool arguments, so a client holding the token can write as any agent and in any project. Per-client tokens are planned.
- TLS: put a TLS-terminating reverse proxy in front of the server if traffic leaves the host. The Docker Compose file publishes port 8767 on `127.0.0.1` only and requires a token.
- Encryption at rest of the v2 store: the SQLite file is plain; protect it with file permissions or disk encryption. v1 encrypted payloads are migrated as ciphertext and never sent for embedding.
- A compromised host, malicious local users, or a malicious MCP client.
- Accuracy of stored memories and prompt injection carried by them.
- Third-party dependencies (pinned with hashes in `requirements.lock`) and the embedding provider you configure.
- Legacy scripts under `scripts/legacy/`.

## Reporting a Vulnerability

Please do not open a public issue for security problems.

Report privately through GitHub Security Advisories: use the "Report a vulnerability" button on the Security tab of https://github.com/ragePolpette/llm-memory. If that is unavailable, open a minimal issue that asks for a private contact channel and does not include details.

Include the affected version or commit, a description of the issue, and steps to reproduce. Do not include real secrets or private memory content.

This is a small project maintained on a best-effort basis; no response time is guaranteed.

## Supported Versions

Only the latest commit on `main` is supported.
