from __future__ import annotations

from collections.abc import Callable

import pytest

from app.core.config import ProviderName, Settings
from app.core.exceptions import ConfigurationError


def test_openai_minimal_config_is_valid(make_settings: Callable[..., Settings]) -> None:
    s = make_settings(OPENAI_API_KEY="sk-x", OPENAI_MODEL="m1")
    assert s.ai_provider is ProviderName.OPENAI
    assert s.chat_providers == [ProviderName.OPENAI]
    assert s.chat_model_for(ProviderName.OPENAI) == "m1"


def test_unused_providers_need_no_credentials(make_settings: Callable[..., Settings]) -> None:
    # No AWS / Google / Azure variables at all: still valid.
    s = make_settings(AI_PROVIDER="bedrock", AWS_REGION="eu-west-1", AI_MODEL="some-model")
    assert s.chat_providers == [ProviderName.BEDROCK]


def test_ai_model_overrides_default_provider_model_only(
    make_settings: Callable[..., Settings],
) -> None:
    s = make_settings(
        AI_PROVIDER="openai",
        AI_MODEL="override",
        OPENAI_API_KEY="k",
        OPENAI_MODEL="ignored",
        ENABLED_PROVIDERS="openai, vertex",
        GOOGLE_CLOUD_PROJECT="p",
        GOOGLE_CLOUD_LOCATION="global",
        VERTEX_MODEL="vm",
    )
    assert s.chat_model_for(ProviderName.OPENAI) == "override"
    assert s.chat_model_for(ProviderName.VERTEX) == "vm"
    assert s.chat_providers == [ProviderName.OPENAI, ProviderName.VERTEX]


def test_missing_values_for_enabled_provider_are_reported(
    make_settings: Callable[..., Settings],
) -> None:
    with pytest.raises(ConfigurationError) as exc:
        make_settings(AI_PROVIDER="vertex")
    msg = str(exc.value)
    assert "GOOGLE_CLOUD_PROJECT" in msg
    assert "GOOGLE_CLOUD_LOCATION" in msg
    assert "VERTEX_MODEL (or AI_MODEL)" in msg


def test_every_enabled_provider_is_validated(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ConfigurationError) as exc:
        make_settings(OPENAI_API_KEY="k", OPENAI_MODEL="m", ENABLED_PROVIDERS="openai,azure")
    msg = str(exc.value)
    assert "azure: missing AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT" in msg
    assert "openai:" not in msg


def test_embedding_provider_requires_embedding_model(
    make_settings: Callable[..., Settings],
) -> None:
    with pytest.raises(ConfigurationError, match="OPENAI_EMBEDDING_MODEL"):
        make_settings(OPENAI_API_KEY="k", OPENAI_MODEL="m", EMBEDDING_PROVIDER="openai")


def test_embedding_only_provider_does_not_require_chat_model(
    make_settings: Callable[..., Settings],
) -> None:
    s = make_settings(
        OPENAI_API_KEY="k",
        OPENAI_MODEL="m",
        EMBEDDING_PROVIDER="bedrock",
        AWS_REGION="us-east-1",
        AWS_BEDROCK_EMBEDDING_MODEL_ID="embed-model",
    )
    assert ProviderName.BEDROCK not in s.chat_providers


def test_guardrail_id_and_version_must_be_paired(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ConfigurationError, match="GUARDRAIL"):
        make_settings(
            AI_PROVIDER="bedrock", AWS_REGION="r", AI_MODEL="m", AWS_BEDROCK_GUARDRAIL_ID="g"
        )


def test_unknown_provider_rejected(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ConfigurationError):
        make_settings(AI_PROVIDER="not-a-provider")


def test_secrets_are_not_exposed(make_settings: Callable[..., Settings]) -> None:
    s = make_settings(OPENAI_API_KEY="sk-very-secret", OPENAI_MODEL="m")
    assert "sk-very-secret" not in repr(s)
    assert "sk-very-secret" not in str(s.redacted())


def test_json_logs_default_by_environment(make_settings: Callable[..., Settings]) -> None:
    base = {"OPENAI_API_KEY": "k", "OPENAI_MODEL": "m"}
    assert make_settings(APP_ENV="development", **base).use_json_logs is False
    assert make_settings(APP_ENV="production", **base).use_json_logs is True


def test_configuration_error_never_echoes_input_values(
    make_settings: Callable[..., Settings],
) -> None:
    with pytest.raises(ConfigurationError) as exc:
        make_settings(AI_PROVIDER="azure", OPENAI_API_KEY="sk-leak-check")
    assert "sk-leak-check" not in str(exc.value)
    assert "input_value" not in str(exc.value)
