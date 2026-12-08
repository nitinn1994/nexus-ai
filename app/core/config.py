"""Environment-based, validated configuration (see docs/decisions/0007-configuration-model.md).

Each provider has its own settings class reading its own environment variables. Only the
providers that are actually enabled are checked for required values, so a developer using
OpenAI never needs AWS, Google or Azure variables.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.core.exceptions import ConfigurationError


class ProviderName(StrEnum):
    OPENAI = "openai"
    BEDROCK = "bedrock"
    VERTEX = "vertex"
    AZURE = "azure"


class _EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)


class OpenAISettings(_EnvSettings):
    model_config = SettingsConfigDict(env_prefix="OPENAI_")

    api_key: SecretStr | None = None
    model: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = Field(default=None, gt=0)
    base_url: str | None = None  # only for OpenAI-compatible gateways/proxies
    organization: str | None = None

    def missing(self, *, embeddings: bool) -> list[str]:
        out = [] if self.api_key else ["OPENAI_API_KEY"]
        if embeddings and not self.embedding_model:
            out.append("OPENAI_EMBEDDING_MODEL")
        return out


class BedrockSettings(_EnvSettings):
    """AWS credentials are NOT configured here: boto3's default credential chain is used
    (env vars, shared profile, SSO, instance/task role)."""

    model_config = SettingsConfigDict(env_prefix="AWS_")

    region: str | None = None
    bedrock_model_id: str | None = None
    bedrock_embedding_model_id: str | None = None
    bedrock_guardrail_id: str | None = None
    bedrock_guardrail_version: str | None = None

    def missing(self, *, embeddings: bool) -> list[str]:
        out = [] if self.region else ["AWS_REGION"]
        if embeddings and not self.bedrock_embedding_model_id:
            out.append("AWS_BEDROCK_EMBEDDING_MODEL_ID")
        if bool(self.bedrock_guardrail_id) != bool(self.bedrock_guardrail_version):
            out.append(
                "AWS_BEDROCK_GUARDRAIL_ID and AWS_BEDROCK_GUARDRAIL_VERSION (set both or neither)"
            )
        return out


class VertexSettings(_EnvSettings):
    """Authentication uses Application Default Credentials (ADC); no key is configured here."""

    model_config = SettingsConfigDict(env_prefix="")

    project: str | None = Field(default=None, validation_alias="GOOGLE_CLOUD_PROJECT")
    location: str | None = Field(default=None, validation_alias="GOOGLE_CLOUD_LOCATION")
    model: str | None = Field(default=None, validation_alias="VERTEX_MODEL")
    embedding_model: str | None = Field(default=None, validation_alias="VERTEX_EMBEDDING_MODEL")

    def missing(self, *, embeddings: bool) -> list[str]:
        out = []
        if not self.project:
            out.append("GOOGLE_CLOUD_PROJECT")
        if not self.location:
            out.append("GOOGLE_CLOUD_LOCATION")
        if embeddings and not self.embedding_model:
            out.append("VERTEX_EMBEDDING_MODEL")
        return out


class AzureSettings(_EnvSettings):
    """Azure OpenAI inference + optional Foundry project (ADR-0005).

    If AZURE_OPENAI_API_KEY is unset, Microsoft Entra ID (DefaultAzureCredential) is used.
    """

    model_config = SettingsConfigDict(env_prefix="AZURE_")

    openai_endpoint: str | None = None
    openai_api_key: SecretStr | None = None
    openai_deployment: str | None = None
    openai_embedding_deployment: str | None = None
    ai_project_endpoint: str | None = None  # Foundry project operations only
    # Entra ID scope for inference tokens (Microsoft's documented scope for the v1 API).
    # Override only for sovereign clouds.
    openai_token_scope: str = "https://ai.azure.com/.default"  # noqa: S105 - OAuth scope, not a secret

    def missing(self, *, embeddings: bool) -> list[str]:
        out = [] if self.openai_endpoint else ["AZURE_OPENAI_ENDPOINT"]
        if embeddings and not self.openai_embedding_deployment:
            out.append("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        return out


ProviderSettings = OpenAISettings | BedrockSettings | VertexSettings | AzureSettings

MODEL_ENV_VAR: dict[ProviderName, str] = {
    ProviderName.OPENAI: "OPENAI_MODEL",
    ProviderName.BEDROCK: "AWS_BEDROCK_MODEL_ID",
    ProviderName.VERTEX: "VERTEX_MODEL",
    ProviderName.AZURE: "AZURE_OPENAI_DEPLOYMENT",
}


class Settings(_EnvSettings):
    model_config = SettingsConfigDict(env_prefix="")

    app_name: str = "NexusAI"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool | None = None  # default: JSON everywhere except development

    ai_provider: ProviderName = ProviderName.OPENAI
    ai_model: str | None = None  # overrides the default provider's model setting
    enabled_providers: Annotated[list[ProviderName], NoDecode] = Field(default_factory=list)
    embedding_provider: ProviderName | None = None

    request_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    provider_max_attempts: int = Field(default=3, ge=1, le=10)
    # JSON: {"<provider>": {"<model glob>": {"add": [...], "remove": [...]}}}, applied in order.
    model_capability_overrides: dict[ProviderName, dict[str, dict[str, list[str]]]] = Field(
        default_factory=dict
    )

    # Models a client may request per call, besides each provider's default model.
    # JSON: {"<provider>": ["<model glob>", ...]}. Empty (default): only default models.
    allowed_models: dict[ProviderName, list[str]] = Field(default_factory=dict)

    database_url: SecretStr | None = None  # postgresql+psycopg://... (enables conversations)
    database_pool_size: int = Field(default=5, ge=1, le=100)

    # Conversation history sent to the model each turn (oldest whole turns are dropped first).
    # The character budget is an approximation of tokens that works across all providers.
    chat_history_max_messages: int = Field(default=50, ge=1, le=1000)
    chat_history_max_chars: int = Field(default=100_000, ge=1_000, le=5_000_000)

    # Tool calling: model calls per turn, time per tool call, and result size sent to the model.
    tool_max_iterations: int = Field(default=5, ge=1, le=20)
    tool_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    tool_max_result_chars: int = Field(default=20_000, ge=500, le=500_000)

    # RAG (needs QDRANT_URL, EMBEDDING_PROVIDER and DATABASE_URL).
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout_seconds: int = Field(default=10, ge=1, le=300)
    # Collections are named <prefix>_<provider>_<model>_<dimension> (one per embedding model).
    rag_collection_prefix: str = Field(default="nexus_chunks", pattern=r"^[a-z0-9_-]{1,40}$")
    rag_chunk_size: int = Field(default=1200, ge=200, le=8000)  # characters
    rag_chunk_overlap: int = Field(default=200, ge=0, le=2000)
    rag_top_k: int = Field(default=5, ge=1, le=50)
    rag_min_score: float | None = Field(default=None, ge=-1, le=1)  # cosine similarity
    rag_max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=200 * 1024 * 1024)
    rag_max_pdf_pages: int = Field(default=500, ge=1, le=10_000)
    rag_max_chunks_per_document: int = Field(default=2000, ge=1, le=100_000)

    redis_url: SecretStr | None = None

    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    bedrock: BedrockSettings = Field(default_factory=BedrockSettings)
    vertex: VertexSettings = Field(default_factory=VertexSettings)
    azure: AzureSettings = Field(default_factory=AzureSettings)

    @field_validator("enabled_providers", mode="before")
    @classmethod
    def _split_csv(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @property
    def chat_providers(self) -> list[ProviderName]:
        """Enabled chat providers; the default provider is always included and listed first."""
        ordered = [self.ai_provider, *self.enabled_providers]
        return list(dict.fromkeys(ordered))

    @property
    def use_json_logs(self) -> bool:
        return self.log_json if self.log_json is not None else self.app_env != "development"

    def provider_settings(self, provider: ProviderName) -> ProviderSettings:
        match provider:
            case ProviderName.OPENAI:
                return self.openai
            case ProviderName.BEDROCK:
                return self.bedrock
            case ProviderName.VERTEX:
                return self.vertex
            case ProviderName.AZURE:
                return self.azure

    def chat_model_for(self, provider: ProviderName) -> str | None:
        """Model/deployment id for a provider. AI_MODEL applies only to the default provider."""
        if provider == self.ai_provider and self.ai_model:
            return self.ai_model
        s = self.provider_settings(provider)
        if isinstance(s, OpenAISettings):
            return s.model
        if isinstance(s, BedrockSettings):
            return s.bedrock_model_id
        if isinstance(s, VertexSettings):
            return s.model
        return s.openai_deployment

    @property
    def rag_missing(self) -> list[str]:
        """Settings RAG needs that are not set (empty when RAG is available)."""
        required = {
            "QDRANT_URL": self.qdrant_url,
            "EMBEDDING_PROVIDER": self.embedding_provider,
            "DATABASE_URL": self.database_url,
        }
        return [name for name, value in required.items() if value is None]

    @model_validator(mode="after")
    def _validate_rag(self) -> Settings:
        if self.rag_chunk_overlap >= self.rag_chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        return self

    @model_validator(mode="after")
    def _validate_active_providers(self) -> Settings:
        problems: list[str] = []
        needed = set(self.chat_providers)
        if self.embedding_provider:
            needed.add(self.embedding_provider)
        for provider in sorted(needed):
            missing = self.provider_settings(provider).missing(
                embeddings=provider == self.embedding_provider
            )
            if provider in self.chat_providers and not self.chat_model_for(provider):
                hint = " (or AI_MODEL)" if provider == self.ai_provider else ""
                missing.append(MODEL_ENV_VAR[provider] + hint)
            if missing:
                problems.append(f"{provider.value}: missing {', '.join(missing)}")
        if problems:
            raise ValueError("Invalid AI provider configuration -> " + "; ".join(problems))
        return self

    def redacted(self) -> dict[str, Any]:
        """Safe summary for logs/diagnostics. Never includes secrets."""
        return {
            "app_env": self.app_env,
            "ai_provider": self.ai_provider.value,
            "chat_providers": [p.value for p in self.chat_providers],
            "embedding_provider": getattr(self.embedding_provider, "value", None),
            "database": self.database_url is not None,
            "rag": not self.rag_missing,
        }


def load_settings(env_file: str | None = ".env") -> Settings:
    """Build settings from the environment (and optionally a .env file).

    Raises ConfigurationError with a readable, secret-free message when invalid.

    Nested provider settings are constructed explicitly so they honour the same env_file;
    pass ``env_file=None`` in tests to read only the process environment.
    """
    kw: dict[str, Any] = {"_env_file": env_file}
    try:
        return Settings(
            **kw,
            openai=OpenAISettings(**kw),
            bedrock=BedrockSettings(**kw),
            vertex=VertexSettings(**kw),
            azure=AzureSettings(**kw),
        )
    except ValidationError as exc:
        # Report only messages and field locations, never input values.
        problems = [
            (".".join(str(p) for p in e["loc"]) + ": " if e["loc"] else "")
            + e["msg"].removeprefix("Value error, ")
            for e in exc.errors()
        ]
        raise ConfigurationError("; ".join(problems)) from None
