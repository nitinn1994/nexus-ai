"""Real Google Vertex AI calls. Opt-in only (costs money):

    NEXUS_LIVE_TESTS=1 GOOGLE_CLOUD_PROJECT=... GOOGLE_CLOUD_LOCATION=... VERTEX_MODEL=... \
        uv run pytest -m live tests/live/test_vertex_live.py
Credentials come from Application Default Credentials (`gcloud auth application-default login`,
GOOGLE_APPLICATION_CREDENTIALS or an attached service account); the Vertex AI API must be enabled.
Set VERTEX_EMBEDDING_MODEL to include the embeddings test.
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
    Role,
    StreamEnd,
    TextDelta,
    ToolResultPart,
    ToolSpec,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (os.environ.get("GOOGLE_CLOUD_PROJECT") and os.environ.get("VERTEX_MODEL")),
        reason="GOOGLE_CLOUD_PROJECT / VERTEX_MODEL not set",
    ),
]


@pytest.fixture
async def chat(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ChatProvider]:
    monkeypatch.setenv("AI_PROVIDER", "vertex")
    monkeypatch.delenv("AI_MODEL", raising=False)
    monkeypatch.delenv("ENABLED_PROVIDERS", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    registry = ProviderRegistry.from_settings(load_settings())
    yield registry.chat()
    await registry.aclose()


def ask(text: str, **kw: object) -> GenerationRequest:
    # Thinking tokens count against max_output_tokens on Gemini, so leave room for an answer.
    return GenerationRequest(messages=[Message.user(text)], max_output_tokens=1024, **kw)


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
    first = await chat.generate(ask("What's the status of order A-42?", tools=[tool]))
    assert first.finish_reason is FinishReason.TOOL_CALLS
    [call] = first.tool_calls
    assert call.arguments == {"order_id": "A-42"}

    # Full round trip: thinking models reject history that lacks the call's thought signature.
    history = [
        Message.user("What's the status of order A-42?"),
        first.message,
        Message(
            role=Role.TOOL,
            parts=[
                ToolResultPart(tool_call_id=call.id, name=call.name, content='{"status":"shipped"}')
            ],
        ),
    ]
    second = await chat.generate(GenerationRequest(messages=history, tools=[tool]))
    assert "shipped" in second.text.lower()


@pytest.mark.skipif(not os.environ.get("VERTEX_EMBEDDING_MODEL"), reason="no embedding model")
async def test_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_PROVIDER", "vertex")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "vertex")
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
