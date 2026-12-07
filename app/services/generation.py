"""Generation use cases: one-shot generate, stream and structured output.

Resolves which provider and model serve a request, enforces the model allowlist, and logs
usage (provider, model, tokens, latency; never prompts or outputs).
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from fnmatch import fnmatchcase

from pydantic import BaseModel

from app.core.config import ProviderName, Settings
from app.core.exceptions import InvalidRequestError
from app.core.logging import get_logger
from app.providers.base import ChatProvider
from app.providers.registry import ProviderRegistry
from app.providers.types import (
    GenerationRequest,
    GenerationResult,
    StreamEnd,
    StreamEvent,
    StructuredResult,
    Usage,
)

log = get_logger(__name__)


@dataclass(frozen=True)
class Target:
    provider: ChatProvider
    model: str


class GenerationService:
    def __init__(self, registry: ProviderRegistry, settings: Settings) -> None:
        self._registry = registry
        self._settings = settings

    def resolve(self, provider: ProviderName | None, model: str | None) -> Target:
        """Pick the provider (must be enabled) and model (default or allowlisted)."""
        chat = self._registry.chat(provider)
        if model is None or model == chat.default_model:
            return Target(chat, chat.default_model)
        patterns = self._settings.allowed_models.get(chat.name, [])
        if not any(fnmatchcase(model, p) for p in patterns):
            raise InvalidRequestError(
                f"Model '{model}' is not allowed for provider '{chat.name.value}'",
                details={"default_model": chat.default_model, "allowed": patterns},
            )
        return Target(chat, model)

    async def generate(self, target: Target, request: GenerationRequest) -> GenerationResult:
        started = time.perf_counter()
        result = await target.provider.generate(_with_model(request, target.model))
        _log_usage("generate", result.provider, result.model, result.usage, started)
        return result

    async def generate_structured[T: BaseModel](
        self, target: Target, request: GenerationRequest, schema: type[T]
    ) -> StructuredResult[T]:
        started = time.perf_counter()
        out = await target.provider.generate_structured(_with_model(request, target.model), schema)
        _log_usage("structured", out.result.provider, out.result.model, out.result.usage, started)
        return out

    async def stream(
        self, target: Target, request: GenerationRequest
    ) -> AsyncIterator[StreamEvent]:
        started = time.perf_counter()
        async for event in target.provider.stream(_with_model(request, target.model)):
            if isinstance(event, StreamEnd):
                _log_usage("stream", event.provider, event.model, event.usage, started)
            yield event


def _with_model(request: GenerationRequest, model: str) -> GenerationRequest:
    return request.model_copy(update={"model": model})


def _log_usage(
    operation: str, provider: ProviderName, model: str, usage: Usage | None, started: float
) -> None:
    log.info(
        "generation",
        operation=operation,
        provider=provider.value,
        model=model,
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        latency_ms=round((time.perf_counter() - started) * 1000),
    )
