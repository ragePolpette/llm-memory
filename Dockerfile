# Docker image for the llm-memory v2 HTTP server.
# Debian 12 base: the store needs SQLite 3.37+ with FTS5, which bookworm provides (3.40).
FROM python:3.11-slim-bookworm

LABEL org.opencontainers.image.title="llm-memory" \
      org.opencontainers.image.description="Cross-provider persistent memory for AI agents, served over MCP"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Pinned, hash-checked runtime dependencies only (no PyTorch, no dev tools).
COPY requirements.lock ./
RUN pip install --require-hashes --only-binary :all: -r requirements.lock

COPY src/ ./src/

RUN groupadd --system --gid 10001 app && \
    useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app && \
    mkdir -p /data && chown app:app /data

# The token (LLM_MEMORY_API_TOKEN) and the embedding key (FIREWORKS_API_KEY) come from the
# runtime environment, never from the image.
ENV MEMORY_STORE_PATH=/data/memory-v2.db \
    MEMORY_SQLITE_PATH=/data/memory.db \
    MEMORY_LOG_FORMAT=json \
    MCP_MEMORY_HOST=0.0.0.0 \
    MCP_MEMORY_PORT=8767 \
    MCP_MEMORY_SSE_ENABLED=false

USER app

VOLUME ["/data"]

EXPOSE 8767

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD python -c "import json, urllib.request; data = json.load(urllib.request.urlopen('http://127.0.0.1:8767/health', timeout=5)); raise SystemExit(0 if data.get('status') == 'ok' else 1)"

CMD ["python", "-m", "src.mcp_server.http_server"]
