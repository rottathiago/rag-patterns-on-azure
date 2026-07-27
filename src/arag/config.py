"""
Configuration for the whole repository.

Why a config module at all?
    Toy RAG samples read `os.getenv(...)` in the middle of business logic. That
    works right up until someone forgets a variable, and then you get a
    `NoneType has no attribute` traceback 200 lines away from the real problem.

    We instead load and *validate* everything once, at startup, and fail with a
    message that tells you exactly which variable is missing and how to set it.
    This is the single most valuable half-hour of engineering in any AI project.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"

load_dotenv(REPO_ROOT / ".env")


class ConfigError(RuntimeError):
    """Raised when the environment is not set up. Always actionable."""


class Settings(BaseSettings):
    """Every knob in the repo, in one place."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # ── Azure OpenAI ───────────────────────────────────────────────────────
    azure_openai_endpoint: str = Field(default="", alias="AZURE_OPENAI_ENDPOINT")
    azure_openai_chat_deployment: str = Field(
        default="gpt-5.4-mini", alias="AZURE_OPENAI_CHAT_DEPLOYMENT"
    )
    azure_openai_embedding_deployment: str = Field(
        default="text-embedding-3-small", alias="AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    )
    embedding_dimensions: int = Field(default=1536, alias="EMBEDDING_DIMENSIONS")

    # Optional escape hatch. Entra ID is the default and the recommendation.
    azure_openai_api_key: str = Field(default="", alias="AZURE_OPENAI_API_KEY")

    # ── PostgreSQL ─────────────────────────────────────────────────────────
    pg_target: Literal["local", "azure"] = Field(default="local", alias="PG_TARGET")
    pg_host: str = Field(default="localhost", alias="PG_HOST")
    pg_port: int = Field(default=5432, alias="PG_PORT")
    pg_database: str = Field(default="northwind", alias="PG_DATABASE")
    pg_user: str = Field(default="arag", alias="PG_USER")
    pg_password: str = Field(default="", alias="PG_PASSWORD")
    pg_sslmode: str = Field(default="prefer", alias="PG_SSLMODE")

    # ── Observability ──────────────────────────────────────────────────────
    applicationinsights_connection_string: str = Field(
        default="", alias="APPLICATIONINSIGHTS_CONNECTION_STRING"
    )

    # ── Azure AI Search (optional) ─────────────────────────────────────────
    azure_search_endpoint: str = Field(default="", alias="AZURE_SEARCH_ENDPOINT")
    azure_search_knowledge_base: str = Field(
        default="northwind-kb", alias="AZURE_SEARCH_KNOWLEDGE_BASE"
    )
    azure_search_index: str = Field(default="northwind-chunks", alias="AZURE_SEARCH_INDEX")

    # ── Behaviour / guardrails ─────────────────────────────────────────────
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")
    agent_max_iterations: int = Field(default=6, alias="AGENT_MAX_ITERATIONS")
    agent_tool_timeout_seconds: float = Field(default=20.0, alias="AGENT_TOOL_TIMEOUT_SECONDS")
    enable_embedding_cache: bool = Field(default=True, alias="ENABLE_EMBEDDING_CACHE")

    # Chunking. See ingest.py for why these numbers.
    chunk_size_tokens: int = Field(default=350, alias="CHUNK_SIZE_TOKENS")
    chunk_overlap_tokens: int = Field(default=60, alias="CHUNK_OVERLAP_TOKENS")

    # ── Cost accounting ────────────────────────────────────────────────────
    # USD per 1M tokens. These are illustrative defaults so the CLI can show a
    # concrete number — always confirm against current Azure pricing.
    cost_per_1m_input_tokens: float = Field(default=0.40, alias="COST_PER_1M_INPUT_TOKENS")
    cost_per_1m_output_tokens: float = Field(default=1.60, alias="COST_PER_1M_OUTPUT_TOKENS")
    cost_per_1m_embedding_tokens: float = Field(default=0.02, alias="COST_PER_1M_EMBEDDING_TOKENS")

    @field_validator("azure_openai_endpoint")
    @classmethod
    def _strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")

    # ── Derived values ─────────────────────────────────────────────────────

    @property
    def openai_base_url(self) -> str:
        """
        Microsoft Foundry's **v1 Responses API** surface.

        Azure OpenAI historically required a dated `api-version` query string on
        every call ("2024-10-21", "2025-01-01-preview", ...), which meant your
        code broke or drifted whenever a new one shipped. The v1 surface removes
        that: point the stock `OpenAI` client at the Foundry resource's
        `/openai/v1/` path and call `client.responses.create(...)`.

        The older `AzureOpenAI` client still works and still needs
        `api_version=`; see docs/05-azure-setup.md for that compatibility path.
        """
        return f"{self.azure_openai_endpoint}/openai/v1/"

    @property
    def use_entra_for_openai(self) -> bool:
        return not self.azure_openai_api_key

    @property
    def use_entra_for_postgres(self) -> bool:
        """Azure + no password => fetch an Entra access token and use it as the password."""
        return self.pg_target == "azure" and not self.pg_password

    @property
    def tracing_to_azure_monitor(self) -> bool:
        return bool(self.applicationinsights_connection_string)

    @property
    def ai_search_configured(self) -> bool:
        return bool(self.azure_search_endpoint)

    def pg_conninfo(self, password: str | None = None) -> str:
        """libpq connection string. `password` overrides the configured one (Entra token)."""
        pw = password if password is not None else self.pg_password
        parts = [
            f"host={self.pg_host}",
            f"port={self.pg_port}",
            f"dbname={self.pg_database}",
            f"user={self.pg_user}",
            f"sslmode={self.pg_sslmode}",
        ]
        if pw:
            parts.append(f"password={pw}")
        return " ".join(parts)

    # ── Guard rails on startup ─────────────────────────────────────────────

    def require_openai(self) -> None:
        """Call before any Azure OpenAI usage. Explains precisely what to fix."""
        if not self.azure_openai_endpoint:
            raise ConfigError(
                "AZURE_OPENAI_ENDPOINT is not set.\n"
                "  1. cp .env.example .env\n"
                "  2. Set AZURE_OPENAI_ENDPOINT to your resource endpoint, e.g.\n"
                "     https://my-resource.services.ai.azure.com\n"
                "  3. Run `az login` (this repo authenticates with Entra ID, not API keys).\n"
                "See docs/05-azure-setup.md."
            )
        if self.azure_openai_endpoint.startswith("https://YOUR-RESOURCE"):
            raise ConfigError(
                "AZURE_OPENAI_ENDPOINT is still the placeholder from .env.example. "
                "Replace it with your real Azure OpenAI endpoint."
            )

    def require_postgres(self) -> None:
        if self.pg_target == "local" and not self.pg_password:
            raise ConfigError(
                "PG_PASSWORD is empty but PG_TARGET=local.\n"
                "Start the bundled database with `docker compose up -d` and keep the\n"
                "default credentials from .env.example."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton. Import this, never instantiate Settings directly."""
    return Settings()  # type: ignore[call-arg]


def reset_settings_cache() -> None:
    """Test helper: force a reload after mutating os.environ."""
    get_settings.cache_clear()


def describe_environment() -> dict[str, str]:
    """A redacted summary for `arag doctor` and for the top of notebook runs."""
    s = get_settings()
    return {
        "azure_openai_endpoint": s.azure_openai_endpoint or "(not set)",
        "chat_deployment": s.azure_openai_chat_deployment,
        "embedding_deployment": f"{s.azure_openai_embedding_deployment} ({s.embedding_dimensions}d)",
        "openai_auth": "Entra ID (DefaultAzureCredential)" if s.use_entra_for_openai else "API key",
        "postgres": f"{s.pg_target}: {s.pg_user}@{s.pg_host}:{s.pg_port}/{s.pg_database}",
        "postgres_auth": "Entra ID (passwordless)" if s.use_entra_for_postgres else "password",
        "tracing": "Application Insights" if s.tracing_to_azure_monitor else "console",
        "ai_search": s.azure_search_endpoint or "(not configured — pattern 05 will skip)",
        "az_cli_logged_in": "unknown (run `arag doctor`)"
        if "AZURE_CONFIG_DIR" not in os.environ
        else "?",
    }
