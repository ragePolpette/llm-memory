"""Embedding providers for the v2 store.

One adapter speaks the OpenAI-compatible ``POST {base_url}/embeddings`` API, which
Fireworks, OpenAI, Together, Mistral, vLLM, Ollama, LM Studio and llama.cpp all serve.
Changing provider is configuration, not code: base URL, model, dimension and the name
of the environment variable that holds the key.

The key is read from the environment at request time and never logged; when it is
absent no Authorization header is sent, so a proxy that injects credentials (or a
local server without auth) works as is. Texts are never logged either.

Anon Core redacts the input locally when installed. Without it, inputs use the legacy path.
The transport uses the standard library.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, Sequence

from .embedding_privacy import (
    POLICY_VERSION,
    EmbeddingPrivacyError,
    engine_version,
    load_redactor,
)

DEFAULT_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_MODEL = "fireworks/qwen3-embedding-8b"
DEFAULT_DIM = 1024
DEFAULT_KEY_ENV = "FIREWORKS_API_KEY"
# Qwen3-Embedding is instruction-aware on the query side only; documents go in as they are.
DEFAULT_QUERY_PREFIX = "Instruct: Given a question, retrieve the project notes that answer it\nQuery: "


# Worth retrying: the same request may succeed in a moment. 501 and other 4xx will not.
_TRANSIENT_HTTP = frozenset({408, 425, 429, 500, 502, 503, 504})


class EmbeddingError(RuntimeError):
    """The provider could not return vectors. Items stay queued; search falls back to text."""


class EmbeddingClient(Protocol):
    provider: str
    model: str
    dim: int

    def version_config(self) -> dict:
        """Settings that change the vectors: a change means a new embedding version."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@dataclass
class EmbeddingSettings:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    dim: int = DEFAULT_DIM
    api_key_env: str = DEFAULT_KEY_ENV
    query_prefix: str = DEFAULT_QUERY_PREFIX
    send_dimensions: bool = True  # Matryoshka models accept "dimensions"; turn off for providers that reject it
    batch_size: int = 64
    timeout_s: float = 30.0
    max_retries: int = 4
    # The query of a recall is on the agent's critical path: fail fast and let recall
    # answer from text. Background indexing keeps the patient policy above.
    query_timeout_s: float = 5.0
    query_max_retries: int = 1
    max_chars: int = 8000  # per text; longer texts are cut, the full text stays in the store
    provider: str = ""

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if not self.provider:
            host = self.base_url.split("://", 1)[-1].split("/", 1)[0]
            self.provider = host or "openai-compatible"
        if self.dim <= 0 or self.batch_size <= 0:
            raise ValueError("embedding dim and batch_size must be positive")

    @classmethod
    def from_env(cls, env: Optional[dict] = None) -> "EmbeddingSettings":
        env = os.environ if env is None else env
        defaults = cls()

        def get(name: str, default):
            value = env.get(f"MEMORY_EMBEDDING_{name}")
            return default if value in (None, "") else value

        # Set but empty means "send no key" (a local server); unset means the default.
        key_env = env.get("MEMORY_EMBEDDING_API_KEY_ENV")

        return cls(
            base_url=get("BASE_URL", defaults.base_url),
            model=get("MODEL", defaults.model),
            dim=int(get("DIM", defaults.dim)),
            api_key_env=defaults.api_key_env if key_env is None else key_env.strip(),
            query_prefix=get("QUERY_PREFIX", defaults.query_prefix),
            send_dimensions=str(get("SEND_DIMENSIONS", "true")).lower() in ("1", "true", "yes"),
            batch_size=int(get("BATCH_SIZE", defaults.batch_size)),
            timeout_s=float(get("TIMEOUT_S", defaults.timeout_s)),
            query_timeout_s=float(get("QUERY_TIMEOUT_S", defaults.query_timeout_s)),
            query_max_retries=int(get("QUERY_RETRIES", defaults.query_max_retries)),
            provider=get("PROVIDER", ""),
        )


@dataclass
class OpenAICompatibleEmbeddings:
    settings: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    _sleep: Callable[[float], None] = field(default=time.sleep, repr=False)
    _redact: Callable[[str], str] | None = field(init=False, repr=False)
    _redaction_version: str | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Keep the outbound policy fixed for the lifetime of a vector index.
        self._redact = load_redactor()
        self._redaction_version = engine_version() if self._redact is not None else None

    @property
    def provider(self) -> str:
        return self.settings.provider

    @property
    def model(self) -> str:
        return self.settings.model

    @property
    def dim(self) -> int:
        return self.settings.dim

    def version_config(self) -> dict:
        config = {"query_prefix": self.settings.query_prefix, "max_chars": self.settings.max_chars}
        if self._redaction_version is not None:
            config.update(redaction_policy=POLICY_VERSION, redaction_engine=self._redaction_version)
        return config

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.settings.batch_size):
            out.extend(self._request(list(texts[start:start + self.settings.batch_size]),
                                     timeout_s=self.settings.timeout_s, max_retries=self.settings.max_retries,
                                     max_delay_s=60.0))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._request([self.settings.query_prefix + text], timeout_s=self.settings.query_timeout_s,
                             max_retries=self.settings.query_max_retries, max_delay_s=1.0)[0]

    # -- transport --------------------------------------------------------------

    def _request(self, texts: list[str], *, timeout_s: float, max_retries: int,
                 max_delay_s: float) -> list[list[float]]:
        if not texts:
            return []
        # Run detection before truncation, so a secret crossing the outbound size
        # limit cannot be cut into a fragment that the detectors no longer recognise.
        if self._redact is not None:
            try:
                texts = [self._redact(t or " ") for t in texts]
            except EmbeddingPrivacyError as exc:
                raise EmbeddingError(str(exc)) from None
        texts = [(t or " ")[: self.settings.max_chars] for t in texts]
        body = {"model": self.settings.model, "input": texts, "encoding_format": "float"}
        if self.settings.send_dimensions:
            body["dimensions"] = self.settings.dim
        headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "llm-memory"}
        key = os.environ.get(self.settings.api_key_env, "") if self.settings.api_key_env else ""
        if key:
            headers["Authorization"] = f"Bearer {key}"
        data = json.dumps(body).encode()
        url = f"{self.settings.base_url}/embeddings"

        attempt = 0
        while True:
            try:
                request = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=timeout_s) as response:
                    payload = json.loads(response.read().decode())
                return self._parse(payload, len(texts))
            except urllib.error.HTTPError as exc:
                retryable = exc.code in _TRANSIENT_HTTP
                detail = f"HTTP {exc.code}"
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                retryable, retry_after = True, None
                detail = type(exc).__name__
            except (ValueError, KeyError, TypeError):
                raise EmbeddingError(f"invalid embedding response from {self.provider}") from None
            attempt += 1
            if not retryable or attempt > max_retries:
                raise EmbeddingError(f"{self.provider} embeddings failed: {detail}")
            delay = min(30.0, 0.5 * 2 ** (attempt - 1)) + random.uniform(0, 0.25)
            if retry_after and retry_after.isdigit():
                delay = max(delay, min(60.0, float(retry_after)))
            if delay > max_delay_s:  # e.g. Retry-After longer than a query can wait
                raise EmbeddingError(f"{self.provider} embeddings failed: {detail}")
            self._sleep(delay)

    def _parse(self, payload: dict, expected: int) -> list[list[float]]:
        rows = sorted(payload["data"], key=lambda row: row.get("index", 0))
        if len(rows) != expected:
            raise ValueError(f"expected {expected} vectors, got {len(rows)}")
        vectors = []
        for row in rows:
            vector = [float(v) for v in row["embedding"]]
            if len(vector) != self.settings.dim:
                raise EmbeddingError(f"expected dimension {self.settings.dim}, got {len(vector)}")
            if not all(math.isfinite(v) for v in vector):
                raise ValueError("vector contains non-finite values")
            vectors.append(vector)
        return vectors
