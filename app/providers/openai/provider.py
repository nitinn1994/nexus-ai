"""OpenAI adapter: Responses API for chat, Embeddings API for vectors.

SDK calls used (openai 3.65):
- ``client.responses.create(..., stream=False|True)``: generation and streaming
- ``client.responses.parse(text_format=Model, ...)``: structured output (strict JSON schema)
- ``client.embeddings.create(model, input, dimensions?)``: embeddings
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel

from app.core.config import ProviderName, Settings
from app.core.exceptions import ContentRefusedError, ModelOutputError, ProviderError
from app.providers.base import BaseChatProvider, BaseEmbeddingProvider, EmbeddingInputType
from app.providers.capabilities import Capability, CapabilityResolver, caps
from app.providers.openai.errors import translate_openai_error
from app.providers.openai.mapping import (
    build_params,
    map_stream,
    message_from_response,
    result_from_response,
)
from app.providers.resilience import RetryPolicy
from app.providers.types import (
    GenerationRequest,
    GenerationResult,
    StreamEvent,
    StructuredResult,
)

BASELINE_CAPABILITIES = caps(
    Capability.STREAMING,
    Capability.TOOL_CALLING,
    Capability.STRUCTURED_OUTPUT,
    Capability.IMAGE_INPUT,
    Capability.EMBEDDINGS,
)


class OpenAIChatProvider(BaseChatProvider):
    name = ProviderName.OPENAI

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        default_model: str,
        capabilities: CapabilityResolver,
        retry: RetryPolicy,
    ) -> None:
        super().__init__(default_model=default_model, capabilities=capabilities, retry=retry)
        self._client = client

    async def _generate(self, request: GenerationRequest, model: str) -> GenerationResult:
        response = await self._client.responses.create(**build_params(request, model))
        return result_from_response(response, self.name)

    async def _generate_structured[T: BaseModel](
        self, request: GenerationRequest, model: str, schema: type[T]
    ) -> StructuredResult[T]:
        response = await self._client.responses.parse(
            text_format=schema, **build_params(request, model)
        )
        _, refused = message_from_response(response)
        if refused:
            raise ContentRefusedError("The model refused to answer", provider=self.name.value)
        result = result_from_response(response, self.name)
        parsed = response.output_parsed
        if parsed is None:
            raise ModelOutputError(
                "Model returned no structured output",
                provider=self.name.value,
                details={"finish_reason": result.finish_reason.value},
            )
        return StructuredResult[T](output=parsed, result=result)

    async def _open_stream(
        self, request: GenerationRequest, model: str
    ) -> AsyncIterator[StreamEvent]:
        stream = await self._client.responses.create(**build_params(request, model), stream=True)

        async def events() -> AsyncIterator[StreamEvent]:
            try:
                async for event in map_stream(stream, self.name):
                    yield event
            finally:
                await stream.close()

        return events()

    def _translate_error(self, exc: Exception) -> ProviderError | None:
        return translate_openai_error(exc)

    async def aclose(self) -> None:
        await self._client.close()


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    name = ProviderName.OPENAI
    max_batch_size = 256  # API allows 2048 inputs; smaller batches keep requests modest

    def __init__(
        self, client: AsyncOpenAI, *, model: str, retry: RetryPolicy, dimensions: int | None
    ) -> None:
        super().__init__(model=model, retry=retry)
        self._client = client
        self._dimensions = dimensions

    async def _embed(
        self, texts: list[str], input_type: EmbeddingInputType
    ) -> tuple[list[list[float]], int]:
        # OpenAI embeddings are symmetric: input_type does not change the request.
        kwargs: dict[str, Any] = {"model": self.model, "input": texts}
        if self._dimensions is not None:
            kwargs["dimensions"] = self._dimensions
        response = await self._client.embeddings.create(**kwargs)
        ordered = sorted(response.data, key=lambda d: d.index)
        return [d.embedding for d in ordered], response.usage.prompt_tokens

    def _translate_error(self, exc: Exception) -> ProviderError | None:
        return translate_openai_error(exc)

    async def aclose(self) -> None:
        await self._client.close()


# --- factories (used by the registry) -------------------------------------------------------


def build_client(settings: Settings, **overrides: Any) -> AsyncOpenAI:
    s = settings.openai
    assert s.api_key is not None  # guaranteed by settings validation for enabled providers
    return AsyncOpenAI(
        api_key=s.api_key.get_secret_value(),
        organization=s.organization,
        base_url=s.base_url,
        timeout=settings.request_timeout_seconds,
        max_retries=0,  # retries are owned by app.providers.resilience
        **overrides,
    )


def create_chat_provider(
    settings: Settings, capabilities: CapabilityResolver, retry: RetryPolicy, **client_kw: Any
) -> OpenAIChatProvider:
    model = settings.chat_model_for(ProviderName.OPENAI)
    assert model is not None
    return OpenAIChatProvider(
        build_client(settings, **client_kw),
        default_model=model,
        capabilities=capabilities,
        retry=retry,
    )


def create_embedding_provider(
    settings: Settings, retry: RetryPolicy, **client_kw: Any
) -> OpenAIEmbeddingProvider:
    assert settings.openai.embedding_model is not None
    return OpenAIEmbeddingProvider(
        build_client(settings, **client_kw),
        model=settings.openai.embedding_model,
        retry=retry,
        dimensions=settings.openai.embedding_dimensions,
    )
