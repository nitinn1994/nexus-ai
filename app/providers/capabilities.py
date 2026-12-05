"""Capability declarations (ADR-0001).

A capability describes what *our adapter* can do for a given provider + model. It is resolved
as the provider's baseline, then per-model overrides from configuration
(``MODEL_CAPABILITY_OVERRIDES``), applied in order, with glob patterns on the model id.
Requests needing a missing capability fail with ``CapabilityNotSupportedError``. Nothing falls
back silently.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from fnmatch import fnmatchcase

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import ProviderName
from app.core.exceptions import CapabilityNotSupportedError


class Capability(StrEnum):
    STREAMING = "streaming"
    TOOL_CALLING = "tool_calling"
    STRUCTURED_OUTPUT = "structured_output"
    IMAGE_INPUT = "image_input"
    AUDIO_INPUT = "audio_input"
    EMBEDDINGS = "embeddings"
    NATIVE_RAG = "native_rag"
    BUILTIN_TOOLS = "builtin_tools"


class CapabilityPatch(BaseModel):
    """Per-model adjustment, e.g. ``{"remove": ["tool_calling"]}``."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    add: frozenset[Capability] = Field(default_factory=frozenset)
    remove: frozenset[Capability] = Field(default_factory=frozenset)


@dataclass(frozen=True)
class CapabilitySet:
    provider: ProviderName
    model: str
    enabled: frozenset[Capability]

    def supports(self, capability: Capability) -> bool:
        return capability in self.enabled

    def require(self, *capabilities: Capability) -> None:
        missing = [c for c in capabilities if c not in self.enabled]
        if missing:
            names = ", ".join(c.value for c in missing)
            raise CapabilityNotSupportedError(
                f"Provider '{self.provider}' with model '{self.model}' does not support: {names}",
                provider=self.provider.value,
                details={"model": self.model, "missing": [c.value for c in missing]},
            )

    def as_dict(self) -> dict[str, bool]:
        return {c.value: c in self.enabled for c in Capability}


@dataclass(frozen=True)
class CapabilityResolver:
    provider: ProviderName
    baseline: frozenset[Capability]
    overrides: Mapping[str, CapabilityPatch]  # glob pattern -> patch, applied in order

    def resolve(self, model: str) -> CapabilitySet:
        enabled = set(self.baseline)
        for pattern, patch in self.overrides.items():
            if fnmatchcase(model, pattern):
                enabled |= patch.add
                enabled -= patch.remove
        return CapabilitySet(self.provider, model, frozenset(enabled))


def caps(*items: Capability) -> frozenset[Capability]:
    return frozenset(items)


def required_for(
    *, has_tools: bool, has_images: bool, streaming: bool = False, structured: bool = False
) -> Iterable[Capability]:
    if streaming:
        yield Capability.STREAMING
    if structured:
        yield Capability.STRUCTURED_OUTPUT
    if has_tools:
        yield Capability.TOOL_CALLING
    if has_images:
        yield Capability.IMAGE_INPUT
