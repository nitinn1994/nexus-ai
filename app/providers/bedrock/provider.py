"""Amazon Bedrock adapter: Converse API for chat, InvokeModel for embeddings.

SDK calls used (boto3 / botocore 1.44, ``bedrock-runtime`` client):
- ``converse(**params)``: generation and structured output (``outputConfig.textFormat``)
- ``converse_stream(**params)``: streaming; ``response["stream"]`` is a blocking EventStream
- ``invoke_model(modelId, body, contentType, accept)``: embeddings (model-specific JSON body)

boto3 is synchronous, so every call runs in a worker thread via ``asyncio.to_thread``
(ADR-0006). Credentials come from the AWS default chain; nothing is read here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any, Protocol, cast

import boto3
from botocore.config import Config
from pydantic import BaseModel

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    ConfigurationError,
    ContentRefusedError,
    ModelOutputError,
    ProviderError,
)
from app.providers.base import (
    BaseChatProvider,
    BaseEmbeddingProvider,
    EmbeddingInputType,
    parse_structured,
)
from app.providers.bedrock.errors import translate_bedrock_error
from app.providers.bedrock.mapping import build_params, map_stream, result_from_response
from app.providers.capabilities import Capability, CapabilityResolver, caps
from app.providers.resilience import RetryPolicy
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    GenerationResult,
    StreamEvent,
    StructuredResult,
)

# Converse support for tools, images and structured output depends on the model. The baseline
# is the common case; narrow it per model with MODEL_CAPABILITY_OVERRIDES (see .env.example).
BASELINE_CAPABILITIES = caps(
    Capability.STREAMING,
    Capability.TOOL_CALLING,
    Capability.STRUCTURED_OUTPUT,
    Capability.IMAGE_INPUT,
    Capability.EMBEDDINGS,
)

_END = object()


async def iterate_in_thread[T](iterator: Iterator[T]) -> AsyncIterator[T]:
    """Consume a blocking iterator without blocking the event loop (one thread hop per item)."""
    while True:
        item: object = await asyncio.to_thread(next, iterator, _END)
        if item is _END:
            return
        yield cast(T, item)


class BedrockChatProvider(BaseChatProvider):
    name = ProviderName.BEDROCK

    def __init__(
        self,
        client: Any,
        *,
        default_model: str,
        capabilities: CapabilityResolver,
        retry: RetryPolicy,
        guardrail: tuple[str, str] | None = None,
    ) -> None:
        super().__init__(default_model=default_model, capabilities=capabilities, retry=retry)
        self._client = client
        self._guardrail = guardrail

    async def _generate(self, request: GenerationRequest, model: str) -> GenerationResult:
        params = build_params(request, model, guardrail=self._guardrail)
        response = await asyncio.to_thread(self._client.converse, **params)
        return result_from_response(response, model)

    async def _generate_structured[T: BaseModel](
        self, request: GenerationRequest, model: str, schema: type[T]
    ) -> StructuredResult[T]:
        params = build_params(
            request,
            model,
            guardrail=self._guardrail,
            output_schema=(schema.__name__, schema.model_json_schema()),
        )
        response = await asyncio.to_thread(self._client.converse, **params)
        result = result_from_response(response, model)
        if result.finish_reason is FinishReason.CONTENT_FILTER:
            raise ContentRefusedError(
                "The response was blocked by a content filter or guardrail",
                provider=self.name.value,
            )
        if not result.text:
            raise ModelOutputError(
                "Model returned no structured output",
                provider=self.name.value,
                details={"finish_reason": result.finish_reason.value},
            )
        output = parse_structured(result.text, schema, provider=self.name.value)
        return StructuredResult[T](output=output, result=result)

    async def _open_stream(
        self, request: GenerationRequest, model: str
    ) -> AsyncIterator[StreamEvent]:
        params = build_params(request, model, guardrail=self._guardrail)
        response = await asyncio.to_thread(self._client.converse_stream, **params)
        stream = response["stream"]
        request_id = response.get("ResponseMetadata", {}).get("RequestId")

        async def events() -> AsyncIterator[StreamEvent]:
            try:
                async for event in map_stream(iterate_in_thread(iter(stream)), model, request_id):
                    yield event
            finally:
                stream.close()

        return events()

    def _translate_error(self, exc: Exception) -> ProviderError | None:
        return translate_bedrock_error(exc)

    async def aclose(self) -> None:
        self._client.close()


# --- embeddings -----------------------------------------------------------------------------


class EmbeddingCodec(Protocol):
    """Request/response format of one embedding model family on InvokeModel."""

    batch_size: int

    def bodies(self, texts: list[str], input_type: EmbeddingInputType) -> list[dict[str, Any]]: ...
    def parse(self, payloads: list[dict[str, Any]]) -> tuple[list[list[float]], int]: ...


class TitanTextEmbeddingCodec:
    """Amazon Titan Text Embeddings: one text per request, reports ``inputTextTokenCount``."""

    batch_size = 16  # texts embedded concurrently per batch (one request each)

    def bodies(self, texts: list[str], input_type: EmbeddingInputType) -> list[dict[str, Any]]:
        return [{"inputText": t} for t in texts]  # Titan embeddings are symmetric

    def parse(self, payloads: list[dict[str, Any]]) -> tuple[list[list[float]], int]:
        vectors = [p["embedding"] for p in payloads]
        return vectors, sum(int(p.get("inputTextTokenCount", 0)) for p in payloads)


class CohereEmbeddingCodec:
    """Cohere Embed: up to 96 texts per request; asymmetric document/query input types.

    The response carries no token count, so usage is reported as 0 tokens.
    """

    batch_size = 96

    def bodies(self, texts: list[str], input_type: EmbeddingInputType) -> list[dict[str, Any]]:
        kind = "search_query" if input_type == "query" else "search_document"
        return [{"texts": texts, "input_type": kind, "embedding_types": ["float"]}]

    def parse(self, payloads: list[dict[str, Any]]) -> tuple[list[list[float]], int]:
        embeddings = payloads[0]["embeddings"]
        # With embedding_types the vectors are keyed by type; without, they are a plain list.
        vectors = embeddings["float"] if isinstance(embeddings, dict) else embeddings
        return vectors, 0


def codec_for(model_id: str) -> EmbeddingCodec:
    # Substring match so cross-region inference profile ids (e.g. "us.<model>") also resolve.
    if "amazon.titan-embed-text" in model_id:
        return TitanTextEmbeddingCodec()
    if "cohere.embed" in model_id:
        return CohereEmbeddingCodec()
    raise ConfigurationError(
        f"Unsupported Bedrock embedding model '{model_id}': supported families are "
        "Amazon Titan Text Embeddings (amazon.titan-embed-text-*) and Cohere Embed (cohere.embed-*)"
    )


class BedrockEmbeddingProvider(BaseEmbeddingProvider):
    name = ProviderName.BEDROCK

    def __init__(self, client: Any, *, model: str, retry: RetryPolicy) -> None:
        super().__init__(model=model, retry=retry)
        self._client = client
        self._codec = codec_for(model)
        self.max_batch_size = self._codec.batch_size

    async def _embed(
        self, texts: list[str], input_type: EmbeddingInputType
    ) -> tuple[list[list[float]], int]:
        bodies = self._codec.bodies(texts, input_type)
        payloads = await asyncio.gather(*(asyncio.to_thread(self._invoke, b) for b in bodies))
        return self._codec.parse(list(payloads))

    def _invoke(self, body: dict[str, Any]) -> dict[str, Any]:
        response = self._client.invoke_model(
            modelId=self.model,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        payload: dict[str, Any] = json.loads(response["body"].read())
        return payload

    def _translate_error(self, exc: Exception) -> ProviderError | None:
        return translate_bedrock_error(exc)

    async def aclose(self) -> None:
        self._client.close()


# --- factories (used by the registry) -------------------------------------------------------


def build_client(settings: Settings, **overrides: Any) -> Any:
    """Create a ``bedrock-runtime`` client. Credentials are resolved lazily by botocore."""
    config = Config(
        connect_timeout=min(10.0, settings.request_timeout_seconds),
        read_timeout=settings.request_timeout_seconds,
        retries={"total_max_attempts": 1},  # retries are owned by app.providers.resilience
        max_pool_connections=32,  # matches the concurrency of the default thread pool
    )
    session = boto3.session.Session(region_name=settings.bedrock.region)
    return session.client("bedrock-runtime", config=config, **overrides)


def _guardrail(settings: Settings) -> tuple[str, str] | None:
    s = settings.bedrock
    if s.bedrock_guardrail_id and s.bedrock_guardrail_version:
        return s.bedrock_guardrail_id, s.bedrock_guardrail_version
    return None


def create_chat_provider(
    settings: Settings, capabilities: CapabilityResolver, retry: RetryPolicy, **client_kw: Any
) -> BedrockChatProvider:
    model = settings.chat_model_for(ProviderName.BEDROCK)
    assert model is not None
    return BedrockChatProvider(
        build_client(settings, **client_kw),
        default_model=model,
        capabilities=capabilities,
        retry=retry,
        guardrail=_guardrail(settings),
    )


def create_embedding_provider(
    settings: Settings, retry: RetryPolicy, **client_kw: Any
) -> BedrockEmbeddingProvider:
    model = settings.bedrock.bedrock_embedding_model_id
    assert model is not None
    return BedrockEmbeddingProvider(build_client(settings, **client_kw), model=model, retry=retry)
