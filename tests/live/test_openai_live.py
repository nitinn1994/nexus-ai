"""Real OpenAI calls. Opt-in only (costs money):

    NEXUS_LIVE_TESTS=1 OPENAI_API_KEY=... OPENAI_MODEL=... uv run pytest -m live tests/live
Set OPENAI_EMBEDDING_MODEL to include the embeddings test. Outputs are kept tiny.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import pytest
from pydantic import BaseModel

from app.core.config import load_settings
from app.providers.base import ChatProvider
from app.providers.registry import ProviderRegistry
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    Message,
    StreamEnd,
    TextDelta,
    ToolSpec,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set"),
]


@pytest.fixture
async def registry() -> AsyncIterator[ProviderRegistry]:
    os.environ.setdefault("AI_PROVIDER", "openai")
    settings = load_settings()
    reg = ProviderRegistry.from_settings(settings)
    yield reg
    await reg.aclose()


@pytest.fixture
def chat(registry: ProviderRegistry) -> ChatProvider:
    return registry.chat("openai")


def ask(text: str, **kw: object) -> GenerationRequest:
    return GenerationRequest(messages=[Message.user(text)], max_output_tokens=200, **kw)


async def test_generate(chat: ChatProvider) -> None:
    result = await chat.generate(ask("Reply with the single word: pong"))
    assert "pong" in result.text.lower()
    assert result.usage is not None
    assert result.usage.input_tokens > 0


async def test_stream(chat: ChatProvider) -> None:
    events = [e async for e in chat.stream(ask("Count from 1 to 5, digits only."))]
    assert any(isinstance(e, TextDelta) for e in events)
    assert isinstance(events[-1], StreamEnd)


class Capital(BaseModel):
    country: str
    capital: str


async def test_structured(chat: ChatProvider) -> None:
    out = await chat.generate_structured(ask("What is the capital of France?"), Capital)
    assert out.output.capital.lower() == "paris"


async def test_tool_call(chat: ChatProvider) -> None:
    tool = ToolSpec(
        name="get_order_status",
        description="Get the status of an order by id",
        parameters={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    )
    result = await chat.generate(ask("What's the status of order A-42?", tools=[tool]))
    assert result.finish_reason is FinishReason.TOOL_CALLS
    assert result.tool_calls[0].arguments == {"order_id": "A-42"}


@pytest.mark.skipif(not os.environ.get("OPENAI_EMBEDDING_MODEL"), reason="no embedding model")
async def test_embeddings() -> None:
    os.environ.setdefault("EMBEDDING_PROVIDER", "openai")
    reg = ProviderRegistry.from_settings(load_settings())
    try:
        result = await reg.embedding().embed(["hello", "world"])
        assert len(result.vectors) == 2
        assert len(result.vectors[0]) > 0
    finally:
        await reg.aclose()


async def test_tool_loop_then_follow_up_without_tools(chat: ChatProvider) -> None:
    from tests.live.tool_loop_check import check_tool_loop_and_follow_up

    await check_tool_loop_and_follow_up(chat)
