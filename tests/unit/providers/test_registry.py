from __future__ import annotations

from collections.abc import Callable

import pytest

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    CapabilityNotSupportedError,
    ConfigurationError,
    InvalidRequestError,
)
from app.providers import registry as registry_module
from app.providers.openai.provider import OpenAIChatProvider, OpenAIEmbeddingProvider
from app.providers.registry import ProviderRegistry

OPENAI = {"OPENAI_API_KEY": "sk-x", "OPENAI_MODEL": "gpt-a"}


async def test_builds_enabled_providers(make_settings: Callable[..., Settings]) -> None:
    registry = ProviderRegistry.from_settings(
        make_settings(**OPENAI, EMBEDDING_PROVIDER="openai", OPENAI_EMBEDDING_MODEL="emb")
    )
    assert isinstance(registry.chat(), OpenAIChatProvider)
    assert registry.chat("openai") is registry.chat()
    assert isinstance(registry.embedding(), OpenAIEmbeddingProvider)
    [info] = registry.describe()
    assert (info.name, info.default_model, info.is_default) == (ProviderName.OPENAI, "gpt-a", True)
    await registry.aclose()


def test_unknown_and_disabled_providers(make_settings: Callable[..., Settings]) -> None:
    registry = ProviderRegistry.from_settings(make_settings(**OPENAI))
    with pytest.raises(InvalidRequestError, match="Unknown provider"):
        registry.chat("nope")
    with pytest.raises(InvalidRequestError, match="not enabled"):
        registry.chat("vertex")
    with pytest.raises(CapabilityNotSupportedError, match="EMBEDDING_PROVIDER"):
        registry.embedding()


def test_unimplemented_provider_fails_at_startup(
    make_settings: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every provider is implemented today; simulate a missing adapter to keep the path covered.
    monkeypatch.delitem(registry_module.ADAPTER_MODULES, ProviderName.AZURE)
    settings = make_settings(
        **OPENAI,
        ENABLED_PROVIDERS="openai,azure",
        AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com",
        AZURE_OPENAI_DEPLOYMENT="d",
    )
    with pytest.raises(ConfigurationError, match="'azure' is not implemented"):
        ProviderRegistry.from_settings(settings)


def test_capability_overrides_from_settings(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings(
        **OPENAI,
        MODEL_CAPABILITY_OVERRIDES='{"openai": {"gpt-a*": {"remove": ["image_input"]}}}',
    )
    caps = ProviderRegistry.from_settings(settings).chat().capabilities()
    assert caps.as_dict()["image_input"] is False
    assert caps.as_dict()["tool_calling"] is True


def test_invalid_capability_override_rejected(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings(
        **OPENAI, MODEL_CAPABILITY_OVERRIDES='{"openai": {"*": {"remove": ["telepathy"]}}}'
    )
    with pytest.raises(ConfigurationError, match="MODEL_CAPABILITY_OVERRIDES"):
        ProviderRegistry.from_settings(settings)
