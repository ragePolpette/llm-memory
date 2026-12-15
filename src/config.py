"""Configuration of the HTTP transport, read from the environment.

The store and the embedding adapter read their own settings in `store_v2/runtime.py` and
`store_v2/embeddings.py`; this module holds only what the transport needs.
"""

from __future__ import annotations

import os
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_token(key: str) -> Optional[str]:
    """Secret read from the environment; a blank value counts as unset."""
    value = os.getenv(key)
    if value is None:
        return None
    return value.strip() or None


def _env_csv(key: str, default: list[str]) -> list[str]:
    raw = os.getenv(key)
    if raw is None:
        return default
    values = [v.strip() for v in raw.split(",")]
    return [v for v in values if v]


class Config(BaseModel):
    """MCP transport (HTTP) settings."""

    mcp_host: str = Field(default_factory=lambda: os.getenv("MCP_MEMORY_HOST", "127.0.0.1"))
    mcp_port: int = Field(default_factory=lambda: int(os.getenv("MCP_MEMORY_PORT", "8767")))
    mcp_sse_enabled: bool = Field(default_factory=lambda: _env_bool("MCP_MEMORY_SSE_ENABLED", False))
    api_token: Optional[str] = Field(default_factory=lambda: _env_token("LLM_MEMORY_API_TOKEN"), repr=False)
    admin_token: Optional[str] = Field(default_factory=lambda: _env_token("LLM_MEMORY_ADMIN_TOKEN"), repr=False)
    mcp_allowed_hosts: list[str] = Field(
        default_factory=lambda: _env_csv("MCP_MEMORY_ALLOWED_HOSTS", ["localhost:*", "127.0.0.1:*", "[::1]:*"])
    )
    mcp_allowed_origins: list[str] = Field(
        default_factory=lambda: _env_csv(
            "MCP_MEMORY_ALLOWED_ORIGINS",
            ["http://localhost:*", "http://127.0.0.1:*", "https://localhost:*", "https://127.0.0.1:*"],
        )
    )

    model_config = ConfigDict(use_enum_values=True)

    @field_validator("api_token", "admin_token")
    @classmethod
    def _optional_token(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None

    @field_validator("mcp_port")
    @classmethod
    def _valid_port(cls, value: int) -> int:
        port = int(value)
        if port < 1 or port > 65535:
            raise ValueError("must be between 1 and 65535")
        return port

    @field_validator("mcp_allowed_hosts", "mcp_allowed_origins")
    @classmethod
    def _non_empty_list(cls, value: list[str]) -> list[str]:
        items = [str(item).strip() for item in value if str(item).strip()]
        if not items:
            raise ValueError("must contain at least one item")
        return items

    def startup_diagnostics(self) -> dict[str, object]:
        return {
            "transport": {
                "host": self.mcp_host,
                "port": self.mcp_port,
                "sse_enabled": self.mcp_sse_enabled,
                "auth_enabled": self.api_token is not None,
                "admin_auth_enabled": self.admin_token is not None,
            },
        }


def get_config() -> Config:
    """Build and return the transport configuration from the environment."""

    return Config()
