"""Centralized configuration for LLM Memory."""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MemoryScope(str, Enum):
    """Memory visibility in the v2 runtime."""

    PRIVATE = "private"
    SHARED = "shared"
    GLOBAL = "global"


class ScopeLevel(str, Enum):
    """Logical scope level in the memory hierarchy."""

    PROJECT = "project"
    WORKSPACE = "workspace"
    GLOBAL = "global"


class Tier(str, Enum):
    """Memory tier."""

    TIER_1 = "tier-1"
    TIER_2 = "tier-2"
    TIER_3 = "tier-3"


class StorageBackend(str, Enum):
    """Backend metadata store."""

    SQLITE = "sqlite"


class VectorBackend(str, Enum):
    """Backend vector store."""

    SQLITE = "sqlite"


class EmbeddingProviderKind(str, Enum):
    """Supported embedding providers."""

    HASH_LOCAL = "hash-local"
    SENTENCE_TRANSFORMERS = "sentence-transformers"


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _project_path_from_env(env_key: str, default_relative: str) -> Path:
    raw_value = os.getenv(env_key, default_relative)
    path = Path(raw_value).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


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
    """Main system configuration."""

    # Runtime storage (v2)
    storage_backend: StorageBackend = Field(
        default_factory=lambda: StorageBackend(os.getenv("MEMORY_STORAGE_BACKEND", "sqlite"))
    )
    vector_backend: VectorBackend = Field(
        default_factory=lambda: VectorBackend(os.getenv("MEMORY_VECTOR_BACKEND", "sqlite"))
    )
    sqlite_db_path: Path = Field(
        default_factory=lambda: _project_path_from_env("MEMORY_SQLITE_PATH", "./data/memory.db")
    )
    import_export_base_dir: Path = Field(
        default_factory=lambda: _project_path_from_env(
            "MEMORY_IMPORT_EXPORT_BASE_DIR",
            "./data/exchange",
        )
    )

    # Local model directories
    mcp_models_dir: Path = Field(
        default_factory=lambda: _project_path_from_env("MCP_MODELS_DIR", "./.local/models")
    )
    hf_home: Path = Field(
        default_factory=lambda: _project_path_from_env("HF_HOME", "./.local/models/huggingface")
    )
    transformers_cache: Path = Field(
        default_factory=lambda: _project_path_from_env(
            "TRANSFORMERS_CACHE",
            "./.local/models/huggingface/transformers",
        )
    )
    sentence_transformers_home: Path = Field(
        default_factory=lambda: _project_path_from_env(
            "SENTENCE_TRANSFORMERS_HOME",
            "./.local/models/huggingface/sentence_transformers",
        )
    )

    # Embedding
    embedding_provider: EmbeddingProviderKind = Field(
        default_factory=lambda: EmbeddingProviderKind(
            os.getenv("EMBEDDING_PROVIDER", "hash-local")
        )
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "local-hash-v1")
    )
    embedding_dim: int = Field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "384")))
    embedding_device: Optional[str] = Field(default_factory=lambda: os.getenv("EMBEDDING_DEVICE"))
    embedding_batch_size: int = Field(
        default_factory=lambda: int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    )

    # Governance
    dedup_hash_enabled: bool = Field(default_factory=lambda: _env_bool("DEDUP_HASH_ENABLED", True))
    dedup_semantic_enabled: bool = Field(
        default_factory=lambda: _env_bool("DEDUP_SEMANTIC_ENABLED", True)
    )
    dedup_semantic_threshold: float = Field(
        default_factory=lambda: float(os.getenv("DEDUP_SEMANTIC_THRESHOLD", "0.97"))
    )
    promotion_default_target_tier: Tier = Field(
        default_factory=lambda: Tier(os.getenv("PROMOTION_TARGET_TIER", "tier-3"))
    )
    self_eval_enforced: bool = Field(
        default_factory=lambda: _env_bool("MEMORY_SELF_EVAL_ENFORCED", False)
    )
    fast_memory_agent_distillation_enabled: bool = Field(
        default_factory=lambda: _env_bool("FAST_MEMORY_AGENT_DISTILLATION_ENABLED", False)
    )
    fast_memory_agent_distillation_apply_enabled: bool = Field(
        default_factory=lambda: _env_bool("FAST_MEMORY_AGENT_DISTILLATION_APPLY_ENABLED", False)
    )

    # Ranking
    ranking_similarity_weight: float = Field(
        default_factory=lambda: float(os.getenv("RANKING_SIMILARITY_WEIGHT", "0.55"))
    )
    ranking_recency_weight: float = Field(
        default_factory=lambda: float(os.getenv("RANKING_RECENCY_WEIGHT", "0.2"))
    )
    ranking_tier_weight: float = Field(
        default_factory=lambda: float(os.getenv("RANKING_TIER_WEIGHT", "0.2"))
    )
    ranking_status_weight: float = Field(
        default_factory=lambda: float(os.getenv("RANKING_STATUS_WEIGHT", "0.05"))
    )

    # Default scopes/context
    multi_project_enabled: bool = Field(
        default_factory=lambda: _env_bool("MEMORY_MULTI_PROJECT_ENABLED", False)
    )
    default_workspace_id: str = Field(default_factory=lambda: os.getenv("MEMORY_WORKSPACE_ID", "default"))
    default_project_id: str = Field(default_factory=lambda: os.getenv("MEMORY_PROJECT_ID", "default"))

    # Privacy policy
    privacy_sensitive_tags: list[str] = Field(
        default_factory=lambda: _env_csv(
            "MEMORY_PRIVACY_SENSITIVE_TAGS",
            ["pii", "secret", "credential"],
        )
    )
    privacy_drop_metadata_keys: list[str] = Field(
        default_factory=lambda: _env_csv(
            "MEMORY_PRIVACY_DROP_METADATA_KEYS",
            ["password", "token", "secret", "api_key"],
        )
    )
    privacy_encrypt_sensitive: bool = Field(
        default_factory=lambda: _env_bool("MEMORY_PRIVACY_ENCRYPT_SENSITIVE", False)
    )

    # Encryption
    encryption_enabled: bool = Field(default_factory=lambda: _env_bool("MEMORY_ENCRYPTION_ENABLED", False))
    encryption_key_env: str = Field(default_factory=lambda: os.getenv("MEMORY_ENCRYPTION_KEY_ENV", "MEMORY_ENCRYPTION_KEY"))

    # Security
    allow_outbound_network: bool = Field(
        default_factory=lambda: _env_bool("MEMORY_ALLOW_OUTBOUND_NETWORK", False)
    )

    # MCP transport (HTTP)
    mcp_host: str = Field(default_factory=lambda: os.getenv("MCP_MEMORY_HOST", "127.0.0.1"))
    mcp_port: int = Field(default_factory=lambda: int(os.getenv("MCP_MEMORY_PORT", "8767")))
    mcp_sse_enabled: bool = Field(
        default_factory=lambda: _env_bool("MCP_MEMORY_SSE_ENABLED", False)
    )
    api_token: Optional[str] = Field(
        default_factory=lambda: _env_token("LLM_MEMORY_API_TOKEN"),
        repr=False,
    )
    admin_token: Optional[str] = Field(
        default_factory=lambda: _env_token("LLM_MEMORY_ADMIN_TOKEN"),
        repr=False,
    )
    mcp_allowed_hosts: list[str] = Field(
        default_factory=lambda: _env_csv(
            "MCP_MEMORY_ALLOWED_HOSTS",
            ["localhost:*", "127.0.0.1:*", "[::1]:*"],
        )
    )
    mcp_allowed_origins: list[str] = Field(
        default_factory=lambda: _env_csv(
            "MCP_MEMORY_ALLOWED_ORIGINS",
            [
                "http://localhost:*",
                "http://127.0.0.1:*",
                "https://localhost:*",
                "https://127.0.0.1:*",
            ],
        )
    )

    model_config = ConfigDict(use_enum_values=True)

    @field_validator("embedding_model", "encryption_key_env", "default_workspace_id", "default_project_id")
    @classmethod
    def _non_empty_string(cls, value: str) -> str:
        normalized = str(value).strip()
        if not normalized:
            raise ValueError("must be a non-empty string")
        return normalized

    @field_validator("api_token", "admin_token")
    @classmethod
    def _optional_token(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None

    @field_validator("embedding_dim", "embedding_batch_size")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("must be greater than 0")
        return int(value)

    @field_validator("mcp_port")
    @classmethod
    def _valid_port(cls, value: int) -> int:
        port = int(value)
        if port < 1 or port > 65535:
            raise ValueError("must be between 1 and 65535")
        return port

    @field_validator(
        "dedup_semantic_threshold",
        "ranking_similarity_weight",
        "ranking_recency_weight",
        "ranking_tier_weight",
        "ranking_status_weight",
    )
    @classmethod
    def _bounded_probability_like_value(cls, value: float) -> float:
        number = float(value)
        if number < 0.0 or number > 1.0:
            raise ValueError("must be between 0.0 and 1.0")
        return number

    @field_validator("mcp_allowed_hosts", "mcp_allowed_origins")
    @classmethod
    def _non_empty_list(cls, value: list[str]) -> list[str]:
        items = [str(item).strip() for item in value if str(item).strip()]
        if not items:
            raise ValueError("must contain at least one item")
        return items

    @model_validator(mode="after")
    def _validate_ranking_weights(self) -> "Config":
        total_weight = (
            self.ranking_similarity_weight
            + self.ranking_recency_weight
            + self.ranking_tier_weight
            + self.ranking_status_weight
        )
        if total_weight <= 0.0:
            raise ValueError("ranking weights must have a total greater than 0")
        return self

    def ensure_runtime_dirs(self) -> None:
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.import_export_base_dir.mkdir(parents=True, exist_ok=True)
        self.mcp_models_dir.mkdir(parents=True, exist_ok=True)
        self.hf_home.mkdir(parents=True, exist_ok=True)
        self.transformers_cache.mkdir(parents=True, exist_ok=True)
        self.sentence_transformers_home.mkdir(parents=True, exist_ok=True)

    def startup_diagnostics(self) -> dict[str, object]:
        return {
            "sqlite_db": str(self.sqlite_db_path),
            "import_export_base_dir": str(self.import_export_base_dir),
            "embedding_provider": str(self.embedding_provider),
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "transport": {
                "host": self.mcp_host,
                "port": self.mcp_port,
                "sse_enabled": self.mcp_sse_enabled,
                "auth_enabled": self.api_token is not None,
                "admin_auth_enabled": self.admin_token is not None,
            },
            "multi_project_enabled": self.multi_project_enabled,
            "self_eval_enforced": self.self_eval_enforced,
            "fast_memory_agent_distillation_enabled": self.fast_memory_agent_distillation_enabled,
            "fast_memory_agent_distillation_apply_enabled": self.fast_memory_agent_distillation_apply_enabled,
            "allow_outbound_network": self.allow_outbound_network,
        }


def get_config(*, create_dirs: bool = True) -> Config:
    """Build and return the configuration from the environment.

    The v2 servers read only the transport settings from it and pass create_dirs=False:
    the directories below belong to the v1 runtime (models, import/export) and must not
    be created next to read-only code.
    """

    config = Config()
    if create_dirs:
        config.ensure_runtime_dirs()
    os.environ.setdefault("MCP_MODELS_DIR", str(config.mcp_models_dir))
    os.environ.setdefault("HF_HOME", str(config.hf_home))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(config.transformers_cache))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(config.sentence_transformers_home))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    return config
