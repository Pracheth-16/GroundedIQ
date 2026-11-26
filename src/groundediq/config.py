"""Typed application configuration loaded from environment variables (and an optional .env).

All relative filesystem paths are resolved against the current working directory, so the
CLI, API and MCP server are expected to be started from the repository root (the Docker
image uses ``/app`` as its working directory).
"""

from __future__ import annotations

import ipaddress
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_EXCLUDED_DIRS = (
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "build",
    "dist",
    "target",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
)


def _split_csv(value: object) -> object:
    """Accept comma-separated strings for list settings (``a,b,c``)."""
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


CsvList = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- application -------------------------------------------------------------
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    debug_log_content: bool = Field(
        default=False,
        description="If true, queries may appear in logs. Never enable with sensitive corpora.",
    )

    # --- database ----------------------------------------------------------------
    database_url: str = "postgresql+psycopg://gkb:gkb_dev_password@localhost:5432/gkb"
    db_statement_timeout_ms: int = Field(default=15_000, ge=100, le=600_000)
    db_pool_size: int = Field(default=5, ge=1, le=50)

    # --- LLM providers -------------------------------------------------------------
    # DEFAULT_LLM_PROVIDER is the preferred setting. LLM_PROVIDER is the legacy name and is
    # still honoured; if both are set they must agree (see _resolve_default_provider).
    default_llm_provider: Literal["ollama", "grok", "mock"] | None = None
    llm_provider: Literal["ollama", "grok", "mock"] = "ollama"
    llm_timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=800, ge=64, le=8192)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    xai_api_key: SecretStr | None = None
    xai_base_url: str = "https://api.x.ai/v1"
    xai_model: str = "grok-4.7"

    # --- embeddings ----------------------------------------------------------------
    embedding_provider: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = Field(default=384, ge=8, le=4096)
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    embedding_cache_dir: str = "./.cache/fastembed"
    embedding_threads: int | None = Field(default=None, ge=1, le=64)

    # --- retrieval -----------------------------------------------------------------
    retrieval_mode: Literal["semantic", "hybrid"] = "semantic"
    hybrid_enabled: bool = Field(
        default=False,
        description="Allow clients to request hybrid retrieval. Experimental.",
    )
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_max_top_k: int = Field(default=20, ge=1, le=50)
    retrieval_min_score: float = Field(
        default=0.55,
        ge=-1.0,
        le=1.0,
        description="Cosine-similarity abstention threshold. Must be calibrated per model.",
    )
    hybrid_candidates: int = Field(default=40, ge=5, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    max_query_chars: int = Field(default=1000, ge=10, le=10_000)

    # --- chunking ------------------------------------------------------------------
    chunk_size: int = Field(default=800, ge=100, le=8000, description="Max characters per chunk.")
    chunk_overlap: int = Field(default=120, ge=0, le=2000)

    # --- sources / ingestion -----------------------------------------------------------
    sources_file: str = "./sources.toml"
    allowed_source_roots: CsvList = Field(default_factory=lambda: ["./seed_docs", "./data/sources"])
    allowed_git_repositories: CsvList = Field(default_factory=list)
    git_allow_file_urls: bool = Field(
        default=False,
        description="Permit file:// repositories (tests / controlled local mirrors only).",
    )
    git_timeout_seconds: int = Field(default=120, ge=5, le=1800)
    excluded_dirs: CsvList = Field(default_factory=lambda: list(DEFAULT_EXCLUDED_DIRS))
    markdown_extensions: CsvList = Field(default_factory=lambda: [".md", ".markdown"])
    max_file_bytes: int = Field(default=1_000_000, ge=1_000)
    max_files_per_source: int = Field(default=2_000, ge=1)
    max_source_bytes: int = Field(default=50_000_000, ge=1_000)
    max_repo_bytes: int = Field(default=200_000_000, ge=1_000)

    # --- GitHub sources registered through the API -----------------------------------------
    # Disabled unless an explicit allowlist or ALLOW_PUBLIC_GITHUB_SOURCES=true enables it.
    allowed_github_repositories: CsvList = Field(default_factory=list)
    allow_public_github_sources: bool = False
    github_fetch_allow_proxy: bool = Field(
        default=False,
        description=(
            "Permit fetching through HTTPS_PROXY/ALL_PROXY. IP pinning and destination-IP "
            "checks cannot be enforced through a proxy, so this is off by default."
        ),
    )
    github_validation_timeout_seconds: int = Field(default=20, ge=2, le=300)
    github_fetch_timeout_seconds: int = Field(default=300, ge=5, le=3600)

    # --- local storage -------------------------------------------------------------------
    gkb_data_dir: str = "./data/gkb"
    gkb_git_mirrors_dir: str | None = None  # default: <GKB_DATA_DIR>/git-mirrors
    gkb_objects_dir: str | None = None  # default: <GKB_DATA_DIR>/objects (reserved, unused)
    gkb_tmp_dir: str | None = None  # default: <GKB_DATA_DIR>/tmp
    gkb_logs_dir: str | None = None  # default: <GKB_DATA_DIR>/logs (reserved, unused)
    gkb_min_free_bytes: int = Field(default=1_000_000_000, ge=0)
    git_cache_max_bytes: int = Field(default=2_000_000_000, ge=1_000_000)
    git_cache_ttl_days: int = Field(default=30, ge=1, le=3650)
    index_retain_previous_revisions: int = Field(default=0, ge=0, le=10)

    # --- background indexing jobs ------------------------------------------------------------
    index_worker_mode: Literal["inprocess", "external", "off"] = "inprocess"
    index_job_max_attempts: int = Field(default=3, ge=1, le=10)
    index_job_lease_seconds: int = Field(default=60, ge=10, le=3600)
    index_worker_poll_seconds: float = Field(default=2.0, gt=0, le=60)
    storage_sweep_interval_seconds: int = Field(default=600, ge=10, le=86_400)

    # --- vector search ------------------------------------------------------------------------
    hnsw_iterative_scan: Literal["relaxed_order", "strict_order"] = "relaxed_order"

    # --- MCP -----------------------------------------------------------------------
    mcp_transport: Literal["stdio"] = "stdio"
    mcp_max_source_chars: int = Field(default=20_000, ge=500, le=500_000)

    # --- HTTP API ------------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    # Host-header allowlist (defends the local API against DNS rebinding). Not authentication.
    allowed_hosts: CsvList = Field(default_factory=lambda: ["localhost", "127.0.0.1", "[::1]"])
    cors_origins: CsvList = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )
    max_request_bytes: int = Field(default=65_536, ge=1_024, le=10_000_000)
    request_timeout_seconds: float = Field(default=150.0, gt=0, le=900)
    enable_admin_api: bool = False
    admin_api_token: SecretStr | None = None

    _split = field_validator(
        "allowed_source_roots",
        "allowed_git_repositories",
        "excluded_dirs",
        "markdown_extensions",
        "cors_origins",
        "allowed_github_repositories",
        "allowed_hosts",
        mode="before",
    )(_split_csv)

    @field_validator("xai_api_key", "admin_api_token", mode="before")
    @classmethod
    def _empty_secret_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "embedding_threads",
        "default_llm_provider",
        "gkb_git_mirrors_dir",
        "gkb_objects_dir",
        "gkb_tmp_dir",
        "gkb_logs_dir",
        mode="before",
    )
    @classmethod
    def _empty_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("ollama_base_url", "xai_base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("must be an http(s) URL")
        return value

    @field_validator("xai_base_url")
    @classmethod
    def _xai_requires_https(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("XAI_BASE_URL must use https")
        return value

    @model_validator(mode="after")
    def _cross_field_checks(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.retrieval_top_k > self.retrieval_max_top_k:
            raise ValueError("RETRIEVAL_TOP_K must not exceed RETRIEVAL_MAX_TOP_K")
        if self.retrieval_mode == "hybrid" and not self.hybrid_enabled:
            raise ValueError("RETRIEVAL_MODE=hybrid requires HYBRID_ENABLED=true")
        legacy_set = "llm_provider" in self.model_fields_set
        legacy, preferred = self.llm_provider, self.default_llm_provider
        if legacy_set and preferred is not None and legacy != preferred:
            raise ValueError(
                "LLM_PROVIDER (legacy) and DEFAULT_LLM_PROVIDER are both set and disagree; "
                "remove LLM_PROVIDER or make them equal"
            )
        if preferred is not None and not legacy_set:
            # Keep the legacy attribute meaningful for code that still reads it.
            object.__setattr__(self, "llm_provider", preferred)
        if self.effective_default_llm_provider == "mock" and self.app_env == "production":
            raise ValueError("the mock LLM provider cannot be the default when APP_ENV=production")
        if self.enable_admin_api:
            token = self.admin_api_token.get_secret_value() if self.admin_api_token else ""
            if len(token) < 16:
                raise ValueError("ENABLE_ADMIN_API=true requires ADMIN_API_TOKEN (>= 16 chars)")
        if not _is_loopback(self.api_host):
            warnings.warn(
                f"API_HOST={self.api_host} is not a loopback address; the API has no "
                "authentication and will be reachable from the network.",
                stacklevel=2,
            )
        return self

    # --- derived helpers -----------------------------------------------------------------
    @property
    def allowed_root_paths(self) -> list[Path]:
        return [Path(root).expanduser().resolve() for root in self.allowed_source_roots]

    @property
    def embedding_model_id(self) -> str:
        """Identifier stored with every chunk; changing it forces re-embedding."""
        if self.embedding_provider == "hash":
            return f"hash-v1:{self.embedding_dimensions}"
        return f"fastembed:{self.embedding_model}:{self.embedding_dimensions}"

    @property
    def effective_default_llm_provider(self) -> Literal["ollama", "grok", "mock"]:
        """DEFAULT_LLM_PROVIDER, else legacy LLM_PROVIDER, else "ollama"."""
        return self.default_llm_provider or self.llm_provider

    @property
    def uses_legacy_llm_provider(self) -> bool:
        return "llm_provider" in self.model_fields_set and self.default_llm_provider is None

    @property
    def grok_configured(self) -> bool:
        return bool(self.xai_api_key and self.xai_api_key.get_secret_value().strip())

    @property
    def github_ingestion_enabled(self) -> bool:
        """An empty allowlist with the public flag off means the feature is OFF."""
        return bool(self.allowed_github_repositories) or self.allow_public_github_sources

    def llm_model_for(self, provider: str) -> str:
        if provider == "ollama":
            return self.ollama_model
        if provider == "grok":
            return self.xai_model
        return "mock-deterministic-v1"

    @property
    def llm_model_name(self) -> str:
        return self.llm_model_for(self.effective_default_llm_provider)

    # --- storage layout -------------------------------------------------------------------
    def _storage_dir(self, override: str | None, name: str) -> Path:
        base = Path(override) if override else Path(self.gkb_data_dir) / name
        return base.expanduser().resolve()

    @property
    def git_mirrors_path(self) -> Path:
        return self._storage_dir(self.gkb_git_mirrors_dir, "git-mirrors")

    @property
    def objects_path(self) -> Path:
        return self._storage_dir(self.gkb_objects_dir, "objects")

    @property
    def tmp_path(self) -> Path:
        return self._storage_dir(self.gkb_tmp_dir, "tmp")

    @property
    def logs_path(self) -> Path:
        return self._storage_dir(self.gkb_logs_dir, "logs")


def _is_loopback(host: str) -> bool:
    if host in {"localhost"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
