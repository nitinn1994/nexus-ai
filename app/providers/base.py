"""Provider ports and the shared adapter base class (ADR-0001).

``ChatProvider`` / ``EmbeddingProvider`` are what services depend on. ``BaseChatProvider`` and
``BaseEmbeddingProvider`` implement the policy every adapter must follow (model resolution,
capability checks, timeouts, retries, error translation), so an adapter only implements the
``_``-prefixed SDK-specific methods.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

from app.core.config import ProviderName
from app.core.exceptions import AppError, InvalidRequestError, ModelOutputError, ProviderError
from app.providers.capabilities import CapabilityResolver, CapabilitySet, required_for
from app.providers.resilience import RetryPolicy, call_provider
from app.providers.types import (
    EmbeddingResult,
    GenerationRequest,
    GenerationResult,
    StreamEvent,
    StructuredResult,
    Usage,
)

EmbeddingInputType = Literal["document", "query"]


@runtime_checkable
class ChatProvider(Protocol):
    name: ProviderName
    default_model: str

    def capabilities(self, model: str | None = None) -> CapabilitySet: ...
    async def generate(self, request: GenerationRequest) -> GenerationResult: ...
    def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]: ...
    async def generate_structured[T: BaseModel](
        self, request: GenerationRequest, schema: type[T]
    ) -> StructuredResult[T]: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    name: ProviderName
    model: str

    async def embed(
        self, texts: list[str], *, input_type: EmbeddingInputType = "document"
    ) -> EmbeddingResult: ...
    async def aclose(self) -> None: ...


class BaseChatProvider(ABC):
    name: ProviderName

    def __init__(
        self, *, default_model: str, capabilities: CapabilityResolver, retry: RetryPolicy
    ) -> None:
        self.default_model = default_model
        self._capabilities = capabilities
        self._retry = retry

    # --- public API (ChatProvider) ----------------------------------------------------------

    def capabilities(self, model: str | None = None) -> CapabilitySet:
        return self._capabilities.resolve(model or self.default_model)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        model = self._prepare(request)
        return await self._call("generate", lambda: self._generate(request, model))

    async def generate_structured[T: BaseModel](
        self, request: GenerationRequest, schema: type[T]
    ) -> StructuredResult[T]:
        if request.tools:
            raise InvalidRequestError(
                "Structured generation does not accept tools; run the tool loop first."
            )
        model = self._prepare(request, structured=True)
        return await self._call(
            "generate_structured", lambda: self._generate_structured(request, model, schema)
        )

    async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
        model = self._prepare(request, streaming=True)
        # Only opening the stream is retried; once events flow, a failure is final.
        events = await self._call("stream", lambda: self._open_stream(request, model))
        iterator = events.__aiter__()
        try:
            while True:
                try:
                    event = await iterator.__anext__()
                except StopAsyncIteration:
                    break
                except ProviderError as exc:
                    exc.provider = exc.provider or self.name.value
                    raise
                except AppError:
                    raise
                except Exception as exc:
                    raise self._translated(exc) from exc
                yield event
        finally:
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                await aclose()

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release SDK clients. Override when the adapter owns resources."""

    # --- adapter hooks ----------------------------------------------------------------------

    @abstractmethod
    async def _generate(self, request: GenerationRequest, model: str) -> GenerationResult: ...

    @abstractmethod
    async def _generate_structured[T: BaseModel](
        self, request: GenerationRequest, model: str, schema: type[T]
    ) -> StructuredResult[T]: ...

    @abstractmethod
    async def _open_stream(
        self, request: GenerationRequest, model: str
    ) -> AsyncIterator[StreamEvent]:
        """Start the request (awaited, retried) and return the event iterator."""

    @abstractmethod
    def _translate_error(self, exc: Exception) -> ProviderError | None:
        """Map an SDK exception to a ProviderError, or None to let it propagate."""

    # --- helpers ----------------------------------------------------------------------------

    def _prepare(
        self, request: GenerationRequest, *, streaming: bool = False, structured: bool = False
    ) -> str:
        model = request.model or self.default_model
        self.capabilities(model).require(
            *required_for(
                has_tools=bool(request.tools),
                has_images=request.has_images,
                streaming=streaming,
                structured=structured,
            )
        )
        return model

    async def _call[R](self, operation: str, fn: Callable[[], Awaitable[R]]) -> R:
        return await call_provider(
            fn,
            policy=self._retry,
            translate=self._translate_error,
            provider=self.name.value,
            operation=operation,
        )

    def _translated(self, exc: Exception) -> Exception:
        translated = self._translate_error(exc)
        if translated is None:
            return exc
        translated.provider = translated.provider or self.name.value
        return translated


class BaseEmbeddingProvider(ABC):
    name: ProviderName
    max_batch_size: int = 96

    def __init__(self, *, model: str, retry: RetryPolicy) -> None:
        self.model = model
        self._retry = retry

    async def embed(
        self, texts: list[str], *, input_type: EmbeddingInputType = "document"
    ) -> EmbeddingResult:
        if not texts:
            raise InvalidRequestError("No texts to embed")
        if any(not t.strip() for t in texts):
            raise InvalidRequestError("Cannot embed empty text")
        vectors: list[list[float]] = []
        input_tokens = 0
        for start in range(0, len(texts), self.max_batch_size):
            batch = texts[start : start + self.max_batch_size]

            def call(batch: list[str] = batch) -> Awaitable[tuple[list[list[float]], int]]:
                return self._embed(batch, input_type)

            batch_vectors, tokens = await call_provider(
                call,
                policy=self._retry,
                translate=self._translate_error,
                provider=self.name.value,
                operation="embed",
            )
            if len(batch_vectors) != len(batch):
                raise ModelOutputError(
                    f"Expected {len(batch)} embeddings, got {len(batch_vectors)}",
                    provider=self.name.value,
                )
            vectors.extend(batch_vectors)
            input_tokens += tokens
        usage = Usage(input_tokens=input_tokens, total_tokens=input_tokens)
        return EmbeddingResult(provider=self.name, model=self.model, vectors=vectors, usage=usage)

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release SDK clients. Override when the adapter owns resources."""

    @abstractmethod
    async def _embed(
        self, texts: list[str], input_type: EmbeddingInputType
    ) -> tuple[list[list[float]], int]:
        """Return (vectors in input order, input tokens used)."""

    @abstractmethod
    def _translate_error(self, exc: Exception) -> ProviderError | None: ...


def parse_structured[T: BaseModel](text: str, schema: type[T], *, provider: str) -> T:
    """Validate model text against ``schema``; invalid output is a ModelOutputError (502)."""
    try:
        return schema.model_validate_json(text)
    except ValidationError as exc:
        raise ModelOutputError(
            "Model output did not match the requested schema",
            provider=provider,
            details={"errors": json.loads(exc.json(include_url=False, include_input=False))},
        ) from exc
