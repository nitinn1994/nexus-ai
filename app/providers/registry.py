"""Provider registry: builds the enabled providers from settings and hands them to services.

Adapter modules are imported lazily, so the SDKs of disabled providers are never imported.
Each adapter module exposes ``BASELINE_CAPABILITIES``, ``create_chat_provider`` and
``create_embedding_provider``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import cast

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    CapabilityNotSupportedError,
    ConfigurationError,
    InvalidRequestError,
)
from app.providers.base import ChatProvider, EmbeddingProvider
from app.providers.capabilities import CapabilityPatch, CapabilityResolver, CapabilitySet
from app.providers.resilience import RetryPolicy

ADAPTER_MODULES: dict[ProviderName, str] = {
    ProviderName.OPENAI: "app.providers.openai.provider",
    ProviderName.BEDROCK: "app.providers.bedrock.provider",
    ProviderName.VERTEX: "app.providers.vertex.provider",
    ProviderName.AZURE: "app.providers.azure.provider",
}


@dataclass(frozen=True)
class ProviderInfo:
    name: ProviderName
    default_model: str
    is_default: bool
    capabilities: CapabilitySet


class ProviderRegistry:
    def __init__(
        self,
        chat: dict[ProviderName, ChatProvider],
        *,
        default: ProviderName,
        embedding: EmbeddingProvider | None = None,
    ) -> None:
        if default not in chat:
            raise ConfigurationError(f"Default provider '{default}' is not registered")
        self._chat = chat
        self._default = default
        self._embedding = embedding

    @classmethod
    def from_settings(cls, settings: Settings) -> ProviderRegistry:
        retry = RetryPolicy(
            max_attempts=settings.provider_max_attempts,
            timeout_seconds=settings.request_timeout_seconds,
        )
        chat: dict[ProviderName, ChatProvider] = {}
        for name in settings.chat_providers:
            module = _adapter_module(name)
            resolver = build_resolver(name, module, settings)
            chat[name] = cast(ChatProvider, module.create_chat_provider(settings, resolver, retry))

        embedding: EmbeddingProvider | None = None
        if settings.embedding_provider is not None:
            module = _adapter_module(settings.embedding_provider)
            embedding = cast(EmbeddingProvider, module.create_embedding_provider(settings, retry))
        return cls(chat, default=settings.ai_provider, embedding=embedding)

    @property
    def default_provider(self) -> ProviderName:
        return self._default

    def chat(self, name: ProviderName | str | None = None) -> ChatProvider:
        if name is None:
            return self._chat[self._default]
        try:
            key = ProviderName(name)
        except ValueError:
            raise InvalidRequestError(f"Unknown provider '{name}'") from None
        if key not in self._chat:
            raise InvalidRequestError(
                f"Provider '{key}' is not enabled",
                details={"enabled": [p.value for p in self._chat]},
            )
        return self._chat[key]

    def embedding(self) -> EmbeddingProvider:
        if self._embedding is None:
            raise CapabilityNotSupportedError(
                "No embedding provider is configured (set EMBEDDING_PROVIDER)"
            )
        return self._embedding

    def describe(self) -> list[ProviderInfo]:
        return [
            ProviderInfo(
                name=name,
                default_model=p.default_model,
                is_default=name == self._default,
                capabilities=p.capabilities(),
            )
            for name, p in self._chat.items()
        ]

    async def aclose(self) -> None:
        closers: list[ChatProvider | EmbeddingProvider] = list(self._chat.values())
        if self._embedding is not None:
            closers.append(self._embedding)
        for provider in closers:
            await provider.aclose()


def _adapter_module(name: ProviderName) -> ModuleType:
    path = ADAPTER_MODULES.get(name)
    if path is None:
        raise ConfigurationError(f"Provider '{name}' is not implemented yet")
    return importlib.import_module(path)


def build_resolver(
    name: ProviderName, module: ModuleType, settings: Settings
) -> CapabilityResolver:
    raw = settings.model_capability_overrides.get(name, {})
    try:
        overrides = {pattern: CapabilityPatch.model_validate(p) for pattern, p in raw.items()}
    except ValueError as exc:
        raise ConfigurationError(f"Invalid MODEL_CAPABILITY_OVERRIDES for '{name}': {exc}") from exc
    return CapabilityResolver(name, module.BASELINE_CAPABILITIES, overrides)
