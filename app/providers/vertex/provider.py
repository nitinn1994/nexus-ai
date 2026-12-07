"""Google Vertex AI adapter (google-genai SDK with ``vertexai=True``).

SDK calls used (google-genai 3.7.0, async surface ``client.aio.models``):
- ``generate_content(model, contents, config)``: generation and structured output
  (``response_mime_type="application/json"`` + ``response_json_schema``)
- ``generate_content_stream(...)``: streaming (async iterator of response chunks)
- ``embed_content(model, contents, config=EmbedContentConfig(task_type=...))``: embeddings

Authentication is Application Default Credentials, loaded by the SDK on the first request
(not at construction when the project is set), so the app starts without credentials.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx2
from google import genai
from google.genai import types as gt
from pydantic import BaseModel

from app.core.config import ProviderName, Settings
from app.core.exceptions import ContentRefusedError, ModelOutputError, ProviderError
from app.providers.base import (
    BaseChatProvider,
    BaseEmbeddingProvider,
    EmbeddingInputType,
    parse_structured,
)
from app.providers.capabilities import Capability, CapabilityResolver, caps
from app.providers.resilience import RetryPolicy
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    GenerationResult,
    StreamEvent,
    StructuredResult,
)
from app.providers.vertex.errors import translate_vertex_error
from app.providers.vertex.mapping import (
    build_config,
    map_stream,
    result_from_response,
    to_contents,
)

BASELINE_CAPABILITIES = caps(
    Capability.STREAMING,
    Capability.TOOL_CALLING,
    Capability.STRUCTURED_OUTPUT,
    Capability.IMAGE_INPUT,
    Capability.EMBEDDINGS,
)


class VertexChatProvider(BaseChatProvider):
    name = ProviderName.VERTEX

    def __init__(
        self,
        client: genai.Client,
        *,
        default_model: str,
        capabilities: CapabilityResolver,
        retry: RetryPolicy,
    ) -> None:
        super().__init__(default_model=default_model, capabilities=capabilities, retry=retry)
        self._client = client

    async def _generate(self, request: GenerationRequest, model: str) -> GenerationResult:
        response = await self._client.aio.models.generate_content(
            model=model, contents=to_contents(request.messages), config=build_config(request)
        )
        return result_from_response(response, model)

    async def _generate_structured[T: BaseModel](
        self, request: GenerationRequest, model: str, schema: type[T]
    ) -> StructuredResult[T]:
        response = await self._client.aio.models.generate_content(
            model=model,
            contents=to_contents(request.messages),
            config=build_config(request, json_schema=schema.model_json_schema()),
        )
        result = result_from_response(response, model)
        if result.finish_reason is FinishReason.CONTENT_FILTER:
            raise ContentRefusedError(
                "The response was blocked by a safety filter", provider=self.name.value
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
        chunks = await self._client.aio.models.generate_content_stream(
            model=model, contents=to_contents(request.messages), config=build_config(request)
        )
        # The SDK sends the HTTP request lazily, on the first iteration. Read the first chunk
        # here so connection, auth and rate-limit errors happen while opening (and are retried)
        # rather than mid-stream.
        iterator = chunks.__aiter__()
        try:
            first: gt.GenerateContentResponse | None = await iterator.__anext__()
        except StopAsyncIteration:
            first = None

        async def replay() -> AsyncIterator[gt.GenerateContentResponse]:
            if first is not None:
                yield first
                async for chunk in iterator:
                    yield chunk

        async def events() -> AsyncIterator[StreamEvent]:
            try:
                async for event in map_stream(replay(), model):
                    yield event
            finally:
                aclose = getattr(iterator, "aclose", None)
                if aclose is not None:
                    await aclose()

        return events()

    def _translate_error(self, exc: Exception) -> ProviderError | None:
        return translate_vertex_error(exc)

    async def aclose(self) -> None:
        await self._client.aio.aclose()


class VertexEmbeddingProvider(BaseEmbeddingProvider):
    name = ProviderName.VERTEX
    # Text embedding models accept up to 250 inputs but also cap total tokens per request;
    # 32 chunks stays well inside both limits for typical RAG chunk sizes.
    max_batch_size = 32

    def __init__(self, client: genai.Client, *, model: str, retry: RetryPolicy) -> None:
        super().__init__(model=model, retry=retry)
        self._client = client
        if "maas" in model.rsplit("/", 1)[-1]:
            # google-genai refuses multi-input requests for MaaS embedding models.
            self.max_batch_size = 1

    async def _embed(
        self, texts: list[str], input_type: EmbeddingInputType
    ) -> tuple[list[list[float]], int]:
        task = "RETRIEVAL_QUERY" if input_type == "query" else "RETRIEVAL_DOCUMENT"
        response = await self._client.aio.models.embed_content(
            model=self.model,
            contents=list(texts),
            config=gt.EmbedContentConfig(task_type=task),
        )
        embeddings = response.embeddings or []
        vectors = [list(e.values or []) for e in embeddings]
        tokens = sum(
            int(e.statistics.token_count or 0) for e in embeddings if e.statistics is not None
        )
        if not tokens and response.usage_metadata is not None:
            tokens = response.usage_metadata.prompt_token_count or 0
        return vectors, tokens

    def _translate_error(self, exc: Exception) -> ProviderError | None:
        return translate_vertex_error(exc)

    async def aclose(self) -> None:
        await self._client.aio.aclose()


# --- factories (used by the registry) -------------------------------------------------------


def build_client(settings: Settings, **overrides: Any) -> genai.Client:
    s = settings.vertex
    http_options = gt.HttpOptions(
        timeout=int(settings.request_timeout_seconds * 1000),  # milliseconds
        # retry_options is left unset: the SDK then never retries (retries are owned by
        # app.providers.resilience).
        # google-genai switches async calls to aiohttp whenever aiohttp is importable (it is,
        # via azure-core[aio]). Passing an httpx2 transport keeps the SDK on httpx2, the stack
        # the error mapping and the tests are written for.
        async_client_args={"transport": httpx2.AsyncHTTPTransport()},
        **overrides.pop("http_options", {}),
    )
    return genai.Client(
        vertexai=True,
        project=s.project,
        location=s.location,
        http_options=http_options,
        **overrides,
    )


def create_chat_provider(
    settings: Settings, capabilities: CapabilityResolver, retry: RetryPolicy, **client_kw: Any
) -> VertexChatProvider:
    model = settings.chat_model_for(ProviderName.VERTEX)
    assert model is not None
    return VertexChatProvider(
        build_client(settings, **client_kw),
        default_model=model,
        capabilities=capabilities,
        retry=retry,
    )


def create_embedding_provider(
    settings: Settings, retry: RetryPolicy, **client_kw: Any
) -> VertexEmbeddingProvider:
    model = settings.vertex.embedding_model
    assert model is not None
    return VertexEmbeddingProvider(build_client(settings, **client_kw), model=model, retry=retry)
