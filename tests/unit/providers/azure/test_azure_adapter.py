"""Azure-specific behaviour: v1 endpoint, key vs Entra ID auth, content filter, embeddings,
registry wiring and Foundry project operations.

Inference goes through the real openai SDK against the in-process fake HTTP server; Entra ID
uses the real ``get_bearer_token_provider`` with a fake credential; Foundry operations are
mocked at the client-operation level but return the SDK's real model classes.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2
import pytest
from azure.ai.projects import models as foundry_models
from azure.core.credentials import AccessToken
from azure.core.exceptions import ClientAuthenticationError, HttpResponseError, ServiceRequestError

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    ContentRefusedError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderUnavailableError,
)
from app.providers.azure import foundry
from app.providers.azure import provider as azure
from app.providers.capabilities import CapabilityResolver
from app.providers.registry import ProviderRegistry
from app.providers.types import FinishReason, GenerationRequest, Message
from tests.contract.harness import fast_retry
from tests.fakes import openai_server as oa

ENDPOINT = "https://res.openai.azure.com"


class FakeCredential:
    """Minimal azure.core AsyncTokenCredential."""

    def __init__(self) -> None:
        self.scopes: list[tuple[str, ...]] = []
        self.closed = False
        self.issued = 0

    async def get_token(self, *scopes: str, **_: Any) -> AccessToken:
        self.scopes.append(scopes)
        self.issued += 1
        return AccessToken(f"entra-token-{self.issued}", int(time.time()) + 3600)

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def server() -> oa.FakeOpenAI:
    return oa.FakeOpenAI()


@pytest.fixture
def credential(monkeypatch: pytest.MonkeyPatch) -> FakeCredential:
    cred = FakeCredential()
    monkeypatch.setattr(azure, "DefaultAzureCredential", lambda: cred)
    monkeypatch.setattr(foundry, "DefaultAzureCredential", lambda: cred)
    return cred


AZURE_ENV = {
    "AI_PROVIDER": "azure",
    "AZURE_OPENAI_ENDPOINT": ENDPOINT,
    "AZURE_OPENAI_DEPLOYMENT": "my-gpt",
}


def ask(text: str = "Hi") -> GenerationRequest:
    return GenerationRequest(messages=[Message.user(text)])


# --- endpoint and auth ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "endpoint",
    [ENDPOINT, ENDPOINT + "/", ENDPOINT + "/openai/v1", ENDPOINT + "/openai/v1/"],
)
def test_v1_base_url_is_idempotent(endpoint: str) -> None:
    assert azure.v1_base_url(endpoint) == f"{ENDPOINT}/openai/v1/"


async def test_api_key_auth_and_v1_endpoint(
    server: oa.FakeOpenAI, make_settings: Callable[..., Settings]
) -> None:
    settings = make_settings(**AZURE_ENV, AZURE_OPENAI_API_KEY="azure-key")
    provider = azure.create_chat_provider(
        settings,
        CapabilityResolver(ProviderName.AZURE, azure.BASELINE_CAPABILITIES, {}),
        fast_retry(1),
        http_client=server.http_client(),
    )
    assert provider._credential is None  # no Entra credential when a key is configured
    server.add(oa.response_body([oa.text_item("hello")], model="gpt-4.1-2025"))
    result = await provider.generate(ask())

    request = server.requests[-1]
    assert str(request.url) == f"{ENDPOINT}/openai/v1/responses"  # no api-version
    assert request.headers["authorization"] == "Bearer azure-key"
    assert server.bodies[-1]["model"] == "my-gpt"  # the deployment name
    assert server.bodies[-1]["store"] is False
    assert result.provider is ProviderName.AZURE
    assert result.model == "gpt-4.1-2025"
    await provider.aclose()


async def test_entra_id_auth_uses_documented_scope_and_closes_credential(
    server: oa.FakeOpenAI, credential: FakeCredential, make_settings: Callable[..., Settings]
) -> None:
    settings = make_settings(**AZURE_ENV)
    provider = azure.create_chat_provider(
        settings,
        CapabilityResolver(ProviderName.AZURE, azure.BASELINE_CAPABILITIES, {}),
        fast_retry(1),
        http_client=server.http_client(),
    )
    assert credential.scopes == []  # constructing the provider fetches no token
    for _ in range(2):
        server.add(oa.response_body([oa.text_item("ok")]))
        await provider.generate(ask())

    assert credential.scopes[0] == ("https://ai.azure.com/.default",)
    assert all(r.headers["authorization"] == "Bearer entra-token-1" for r in server.requests)
    assert credential.issued == 1  # cached by the azure-core policy until near expiry
    await provider.aclose()
    assert credential.closed


async def test_token_scope_can_be_overridden(
    server: oa.FakeOpenAI, credential: FakeCredential, make_settings: Callable[..., Settings]
) -> None:
    settings = make_settings(
        **AZURE_ENV, AZURE_OPENAI_TOKEN_SCOPE="https://cognitiveservices.azure.us/.default"
    )
    provider = azure.create_chat_provider(
        settings,
        CapabilityResolver(ProviderName.AZURE, azure.BASELINE_CAPABILITIES, {}),
        fast_retry(1),
        http_client=server.http_client(),
    )
    server.add(oa.response_body([oa.text_item("ok")]))
    await provider.generate(ask())
    assert credential.scopes == [("https://cognitiveservices.azure.us/.default",)]


# --- errors and content filter --------------------------------------------------------------


def make_provider(server: oa.FakeOpenAI, *, max_attempts: int = 1) -> Any:
    client, _ = azure.build_client(_settings_with_key(), http_client=server.http_client())
    return azure.AzureOpenAIChatProvider(
        client,
        default_model="my-gpt",
        capabilities=CapabilityResolver(ProviderName.AZURE, azure.BASELINE_CAPABILITIES, {}),
        retry=fast_retry(max_attempts),
    )


def _settings_with_key() -> Settings:
    from app.core.config import AzureSettings, Settings

    return Settings(
        ai_provider=ProviderName.AZURE,
        azure=AzureSettings(
            openai_endpoint=ENDPOINT,
            openai_deployment="my-gpt",
            openai_api_key="azure-key",
        ),
    )


async def test_content_filter_is_a_refusal_and_not_retried(server: oa.FakeOpenAI) -> None:
    server.add(
        oa.error(
            400,
            "content_filter",
            "The response was filtered due to the prompt triggering content management policy.",
        )
    )
    with pytest.raises(ContentRefusedError) as exc:
        await make_provider(server, max_attempts=3).generate(ask())
    assert exc.value.provider == "azure"
    assert exc.value.status_code == 422
    assert len(server.requests) == 1


async def test_other_bad_requests_stay_bad_requests(server: oa.FakeOpenAI) -> None:
    server.add(oa.error(400, "invalid_value", "Unsupported parameter"))
    with pytest.raises(ProviderBadRequestError):
        await make_provider(server).generate(ask())


async def test_output_content_filter_finish_reason(server: oa.FakeOpenAI) -> None:
    server.add(
        oa.response_body(
            [oa.text_item("partial")], status="incomplete", incomplete_reason="content_filter"
        )
    )
    result = await make_provider(server).generate(ask())
    assert result.finish_reason is FinishReason.CONTENT_FILTER


async def test_auth_error_names_azure(server: oa.FakeOpenAI) -> None:
    server.add(oa.error(401, "invalid_api_key", "Access denied due to invalid subscription key"))
    with pytest.raises(ProviderAuthError) as exc:
        await make_provider(server).generate(ask())
    assert exc.value.provider == "azure"
    assert "subscription key" not in exc.value.message


# --- embeddings and registry ----------------------------------------------------------------


async def test_embeddings_use_embedding_deployment(
    server: oa.FakeOpenAI, make_settings: Callable[..., Settings]
) -> None:
    settings = make_settings(
        **AZURE_ENV,
        AZURE_OPENAI_API_KEY="azure-key",
        EMBEDDING_PROVIDER="azure",
        AZURE_OPENAI_EMBEDDING_DEPLOYMENT="my-embed",
    )
    provider = azure.create_embedding_provider(
        settings, fast_retry(1), http_client=server.http_client()
    )
    server.add(
        httpx2.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.2]},
                    {"object": "embedding", "index": 0, "embedding": [0.1]},
                ],
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            },
        )
    )
    result = await provider.embed(["a", "b"])
    assert str(server.requests[-1].url) == f"{ENDPOINT}/openai/v1/embeddings"
    assert server.bodies[-1]["model"] == "my-embed"
    assert result.provider is ProviderName.AZURE
    assert result.vectors == [[0.1], [0.2]]


async def test_registry_builds_azure_with_entra_without_network(
    credential: FakeCredential, make_settings: Callable[..., Settings]
) -> None:
    settings = make_settings(
        **AZURE_ENV,
        EMBEDDING_PROVIDER="azure",
        AZURE_OPENAI_EMBEDDING_DEPLOYMENT="my-embed",
    )
    registry = ProviderRegistry.from_settings(settings)
    [info] = registry.describe()
    assert (info.name, info.default_model) == (ProviderName.AZURE, "my-gpt")
    assert credential.scopes == []
    await registry.aclose()
    assert credential.closed


# --- Foundry project operations -------------------------------------------------------------


class _Pager:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __aiter__(self) -> AsyncIterator[Any]:
        async def gen() -> AsyncIterator[Any]:
            for item in self._items:
                yield item

        return gen()


class FakeOperations:
    def __init__(self, items: list[Any] | Exception) -> None:
        self.items = items
        self.calls: list[dict[str, Any]] = []

    def list(self, **kwargs: Any) -> _Pager:
        self.calls.append(kwargs)
        if isinstance(self.items, Exception):
            raise self.items
        return _Pager(self.items)


class FakeProjectClient:
    def __init__(self, deployments: Any = (), connections: Any = ()) -> None:
        self.deployments = FakeOperations(list(deployments))
        self.connections = FakeOperations(list(connections))
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def service(client: FakeProjectClient, attempts: int = 1) -> foundry.FoundryProjectService:
    return foundry.FoundryProjectService(client, retry=fast_retry(attempts))  # type: ignore[arg-type]


async def test_foundry_lists_deployments_from_sdk_models() -> None:
    deployment = foundry_models.ModelDeployment(
        {
            "name": "my-gpt",
            "type": "ModelDeployment",
            "modelName": "gpt-4.1",
            "modelVersion": "2025-04-14",
            "modelPublisher": "OpenAI",
            "capabilities": {"chat_completion": "true"},
            "sku": {"name": "GlobalStandard", "capacity": 10},
            "connectionName": "aoai-conn",
        }
    )
    [d] = await service(FakeProjectClient(deployments=[deployment])).list_deployments()
    assert d == foundry.FoundryDeployment(
        name="my-gpt",
        model_name="gpt-4.1",
        model_version="2025-04-14",
        model_publisher="OpenAI",
        capabilities={"chat_completion": "true"},
        sku="GlobalStandard",
        connection_name="aoai-conn",
    )


async def test_foundry_lists_connections_without_credentials() -> None:
    connection = foundry_models.Connection(
        {
            "name": "search",
            "id": "/subscriptions/x/connections/search",
            "type": "CognitiveSearch",
            "target": "https://search.example.net",
            "isDefault": True,
            "credentials": {"type": "AAD"},
            "metadata": {},
        }
    )
    client = FakeProjectClient(connections=[connection])
    [c] = await service(client).list_connections("CognitiveSearch")
    assert c == foundry.FoundryConnection(
        name="search", type="CognitiveSearch", target="https://search.example.net", is_default=True
    )
    assert client.connections.calls == [{"connection_type": "CognitiveSearch"}]


@pytest.mark.parametrize(
    ("error", "expected", "attempts"),
    [
        (ClientAuthenticationError("bad token"), ProviderAuthError, 1),
        (ServiceRequestError("dns"), ProviderUnavailableError, 2),
    ],
)
async def test_foundry_errors_are_translated(
    error: Exception, expected: type[Exception], attempts: int
) -> None:
    client = FakeProjectClient()
    client.deployments = FakeOperations(error)
    with pytest.raises(expected) as exc:
        await service(client, attempts=2).list_deployments()
    assert getattr(exc.value, "provider", None) == "azure"
    assert len(client.deployments.calls) == attempts


def test_foundry_http_status_mapping() -> None:
    error = HttpResponseError("forbidden")
    error.status_code = 403
    assert isinstance(foundry.translate_foundry_error(error), ProviderAuthError)


async def test_foundry_service_is_optional(
    credential: FakeCredential, make_settings: Callable[..., Settings]
) -> None:
    assert foundry.create_foundry_service(make_settings(**AZURE_ENV)) is None

    built = foundry.create_foundry_service(
        make_settings(
            **AZURE_ENV,
            AZURE_AI_PROJECT_ENDPOINT="https://res.services.ai.azure.com/api/projects/proj",
        )
    )
    assert built is not None
    await built.aclose()
    assert credential.closed
