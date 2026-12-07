"""Real Amazon Bedrock calls. Opt-in only (costs money):

    NEXUS_LIVE_TESTS=1 AWS_REGION=... AWS_BEDROCK_MODEL_ID=... uv run pytest -m live tests/live
Credentials come from the AWS default chain (AWS_PROFILE, SSO, env vars or a role). The model
must be enabled for the account in that region. Set AWS_BEDROCK_EMBEDDING_MODEL_ID to include
the embeddings test. Structured output and tool use depend on the model; a model without them
fails those tests with a Bedrock ValidationException.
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
    pytest.mark.skipif(
        not (os.environ.get("AWS_REGION") and os.environ.get("AWS_BEDROCK_MODEL_ID")),
        reason="AWS_REGION / AWS_BEDROCK_MODEL_ID not set",
    ),
]


@pytest.fixture
async def chat(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ChatProvider]:
    monkeypatch.setenv("AI_PROVIDER", "bedrock")
    monkeypatch.delenv("AI_MODEL", raising=False)
    monkeypatch.delenv("ENABLED_PROVIDERS", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    registry = ProviderRegistry.from_settings(load_settings())
    yield registry.chat()
    await registry.aclose()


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
    end = events[-1]
    assert isinstance(end, StreamEnd)
    assert end.usage is not None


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


@pytest.mark.skipif(
    not os.environ.get("AWS_BEDROCK_EMBEDDING_MODEL_ID"), reason="no embedding model"
)
async def test_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_PROVIDER", "bedrock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bedrock")
    registry = ProviderRegistry.from_settings(load_settings())
    try:
        result = await registry.embedding().embed(["hello", "world"], input_type="query")
        assert len(result.vectors) == 2
        assert len(result.vectors[0]) > 0
    finally:
        await registry.aclose()


async def test_tool_loop_then_follow_up_without_tools(chat: ChatProvider) -> None:
    from tests.live.tool_loop_check import check_tool_loop_and_follow_up

    await check_tool_loop_and_follow_up(chat)
