"""Conversation history trimming.

Providers count tokens differently and not every SDK offers a local tokenizer, so the budget is
measured in characters, which is a provider-independent approximation (roughly 3-4 characters
per token for English text). Trimming drops whole turns from the start: the kept history always
begins with a user message, so a tool result is never separated from the call that produced it
and no provider sees a conversation that starts with an assistant turn.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from app.providers.types import ImagePart, Message, Role, TextPart, ToolCallPart, ToolResultPart

# Character cost charged for an image (its pixels are billed by the provider, not its URL).
IMAGE_COST_CHARS = 4_000


def message_cost(message: Message) -> int:
    cost = 0
    for part in message.parts:
        if isinstance(part, TextPart):
            cost += len(part.text)
        elif isinstance(part, ImagePart):
            cost += IMAGE_COST_CHARS
        elif isinstance(part, ToolCallPart):
            cost += len(part.name) + len(part.raw_arguments or json.dumps(part.arguments))
        elif isinstance(part, ToolResultPart):
            cost += len(part.content)
    return cost


def trim_history(history: Sequence[Message], *, max_messages: int, max_chars: int) -> list[Message]:
    """The longest suffix of ``history`` that starts at a user message and fits both budgets.

    ``history`` holds the earlier turns only (oldest first, no system prompt). The new user
    message is not part of it: it is always sent, whatever its size.
    """
    start = len(history)
    total = 0
    for i in range(len(history) - 1, -1, -1):
        total += message_cost(history[i])
        if total > max_chars or len(history) - i > max_messages:
            break
        if history[i].role == Role.USER:
            start = i
    return list(history[start:])
