from __future__ import annotations

import pytest

from app.core.config import ProviderName
from app.core.exceptions import CapabilityNotSupportedError
from app.providers.capabilities import (
    Capability,
    CapabilityPatch,
    CapabilityResolver,
    caps,
    required_for,
)

BASE = caps(Capability.STREAMING, Capability.TOOL_CALLING, Capability.STRUCTURED_OUTPUT)


def test_overrides_apply_in_order_with_globs() -> None:
    resolver = CapabilityResolver(
        ProviderName.BEDROCK,
        BASE,
        {
            "amazon.titan-*": CapabilityPatch(remove=frozenset({Capability.TOOL_CALLING})),
            "*-vision-*": CapabilityPatch(add=frozenset({Capability.IMAGE_INPUT})),
        },
    )
    titan = resolver.resolve("amazon.titan-text-express")
    assert not titan.supports(Capability.TOOL_CALLING)
    assert titan.supports(Capability.STREAMING)
    assert resolver.resolve("x-vision-1").supports(Capability.IMAGE_INPUT)
    assert resolver.resolve("other").enabled == BASE


def test_require_reports_all_missing() -> None:
    cs = CapabilityResolver(ProviderName.VERTEX, caps(Capability.STREAMING), {}).resolve("m")
    with pytest.raises(CapabilityNotSupportedError) as exc:
        cs.require(Capability.STREAMING, Capability.TOOL_CALLING, Capability.IMAGE_INPUT)
    assert exc.value.details == {"model": "m", "missing": ["tool_calling", "image_input"]}
    assert exc.value.provider == "vertex"


def test_as_dict_lists_every_capability() -> None:
    cs = CapabilityResolver(ProviderName.OPENAI, BASE, {}).resolve("m")
    d = cs.as_dict()
    assert set(d) == {c.value for c in Capability}
    assert d["tool_calling"] is True
    assert d["audio_input"] is False


def test_required_for() -> None:
    assert list(required_for(has_tools=False, has_images=False)) == []
    assert set(required_for(has_tools=True, has_images=True, streaming=True, structured=True)) == {
        Capability.TOOL_CALLING,
        Capability.IMAGE_INPUT,
        Capability.STREAMING,
        Capability.STRUCTURED_OUTPUT,
    }
