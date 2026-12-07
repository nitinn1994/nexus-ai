"""Shared live check: a full tool loop, then a follow-up turn WITHOUT tools whose history holds
the tool exchange (what a later chat turn sends). Mocks cannot prove a provider accepts that
history shape; this does, against the real API."""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.providers.base import ChatProvider
from app.providers.registry import ProviderRegistry
from app.providers.types import GenerationRequest, Message, Role
from app.services.generation import GenerationService, Target
from app.tools.loop import LoopSettings, ToolLoop
from app.tools.registry import Tool, ToolArgs


class StockArgs(ToolArgs):
    sku: str


async def stock(args: StockArgs) -> dict[str, Any]:
    return {"sku": args.sku, "quantity": 42}


STOCK_TOOL = Tool(
    name="check_stock",
    description="Units in stock for a product SKU.",
    args_model=StockArgs,
    handler=stock,
)


async def check_tool_loop_and_follow_up(chat: ChatProvider) -> None:
    registry = ProviderRegistry({chat.name: chat}, default=chat.name)
    generation = GenerationService(registry, Settings.model_construct())
    loop = ToolLoop(generation, LoopSettings(max_iterations=4))
    target = Target(chat, chat.default_model)
    request = GenerationRequest(
        messages=[Message.user("How many units of SKU AB-1 are in stock? Use the tool.")],
        max_output_tokens=1024,
    )
    out = await loop.run(target, request, [STOCK_TOOL], "required")
    assert out.executions and out.executions[0].result.is_error is False
    assert "42" in out.final.text

    history = [*request.messages, *(m.message for m in out.messages)]
    assert [m.role for m in history][:3] == [Role.USER, Role.ASSISTANT, Role.TOOL]
    follow_up = await chat.generate(
        GenerationRequest(
            messages=[*history, Message.user("Repeat the number only.")], max_output_tokens=1024
        )
    )
    assert "42" in follow_up.text
