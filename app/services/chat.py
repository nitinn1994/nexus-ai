"""Multi-turn conversations stored in PostgreSQL (ADR-0002).

Each turn loads the stored history, trims it, sends it with the new user message to the
selected provider, and stores the user message and the reply together, in one transaction,
only after the model answered. A failed turn therefore leaves nothing behind and can simply be
retried. A new conversation is created the same way, with its first turn.

With tools, a turn can take several model calls (ADR-0003, ``app/tools/loop.py``); every
assistant and tool message of the turn is stored with it.

Concurrent turns on the same conversation are both stored, in completion order; neither sees
the other's messages in its prompt.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from app.core.config import ProviderName, Settings
from app.core.exceptions import NotFoundError
from app.providers.types import (
    GenerationRequest,
    Message,
    TextDelta,
    ToolCallEvent,
    ToolChoice,
    Usage,
)
from app.repositories.conversations import (
    Conversation,
    ConversationRepository,
    NewConversation,
    NewMessage,
    StoredMessage,
)
from app.services.generation import GenerationService, Target
from app.services.history import trim_history
from app.tools.loop import LoopResult, LoopSettings, ToolExecution, ToolLoop
from app.tools.registry import Tool


@dataclass(frozen=True)
class TurnInput:
    message: Message  # the new user message
    provider: ProviderName | None = None
    model: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    tools: tuple[Tool[Any], ...] = ()
    tool_choice: ToolChoice | None = None


@dataclass(frozen=True)
class NewConversationInput:
    title: str | None = None
    system_prompt: str | None = None


@dataclass(frozen=True)
class PreparedTurn:
    """Everything resolved and validated before the provider is called."""

    conversation_id: uuid.UUID
    new_conversation: NewConversation | None  # set when this turn creates the conversation
    target: Target
    request: GenerationRequest
    turn: TurnInput


@dataclass(frozen=True)
class TurnResult:
    conversation: Conversation | None  # set for a new conversation
    conversation_id: uuid.UUID
    message: StoredMessage  # the stored final assistant reply
    response_id: str | None
    executions: list[ToolExecution]
    model_calls: int
    usage: Usage | None  # summed over all model calls of the turn


class ChatService:
    def __init__(
        self, generation: GenerationService, repo: ConversationRepository, settings: Settings
    ) -> None:
        self._generation = generation
        self._repo = repo
        self._settings = settings
        self._loop = ToolLoop(
            generation,
            LoopSettings(
                max_iterations=settings.tool_max_iterations,
                timeout_seconds=settings.tool_timeout_seconds,
                max_result_chars=settings.tool_max_result_chars,
            ),
        )

    # --- preparation (raises before any provider call) ----------------------------------

    def prepare_new(self, conversation: NewConversationInput, turn: TurnInput) -> PreparedTurn:
        target = self._generation.resolve(turn.provider, turn.model)
        new = NewConversation(
            id=uuid.uuid4(),
            title=conversation.title,
            system_prompt=conversation.system_prompt,
            provider=target.provider.name,
            model=None if target.model == target.provider.default_model else target.model,
        )
        return PreparedTurn(
            conversation_id=new.id,
            new_conversation=new,
            target=target,
            request=self._request(new.system_prompt, [], turn),
            turn=turn,
        )

    async def prepare_reply(self, conversation_id: uuid.UUID, turn: TurnInput) -> PreparedTurn:
        conversation = await self._repo.get(conversation_id)
        if conversation is None:
            raise NotFoundError("Conversation not found")
        if turn.provider is None or turn.provider == conversation.provider:
            # Same provider: keep the conversation's model unless this turn names one.
            target = self._generation.resolve(
                conversation.provider, turn.model or conversation.model
            )
        else:
            target = self._generation.resolve(turn.provider, turn.model)
        stored = await self._repo.list_messages(
            conversation_id, limit=self._settings.chat_history_max_messages
        )
        history = trim_history(
            [m.message for m in stored],
            max_messages=self._settings.chat_history_max_messages,
            max_chars=self._settings.chat_history_max_chars,
        )
        return PreparedTurn(
            conversation_id=conversation_id,
            new_conversation=None,
            target=target,
            request=self._request(conversation.system_prompt, history, turn),
            turn=turn,
        )

    @staticmethod
    def _request(system: str | None, history: list[Message], turn: TurnInput) -> GenerationRequest:
        messages = [Message.system(system)] if system else []
        messages += [*history, turn.message]
        return GenerationRequest(
            messages=messages,
            temperature=turn.temperature,
            max_output_tokens=turn.max_output_tokens,
        )

    # --- execution ----------------------------------------------------------------------

    async def run(self, prepared: PreparedTurn) -> TurnResult:
        result = await self._loop.run(
            prepared.target, prepared.request, prepared.turn.tools, prepared.turn.tool_choice
        )
        return await self._save(prepared, result)

    async def stream(
        self, prepared: PreparedTurn
    ) -> AsyncIterator[TextDelta | ToolCallEvent | ToolExecution | TurnResult]:
        """Text deltas and tool events while the turn runs, then the stored ``TurnResult``.

        The turn is stored only once it completed. If the client disconnects or the provider
        fails mid-way, nothing is stored (tool calls already run are not undone; the sample
        tools are read-only, and sensitive tools are not available in chat).
        """
        async for item in self._loop.stream(
            prepared.target, prepared.request, prepared.turn.tools, prepared.turn.tool_choice
        ):
            if isinstance(item, LoopResult):
                yield await self._save(prepared, item)
            else:
                yield item

    async def _save(self, prepared: PreparedTurn, result: LoopResult) -> TurnResult:
        messages = [NewMessage(message=prepared.turn.message), *result.messages]
        conversation: Conversation | None = None
        if prepared.new_conversation is not None:
            conversation, stored = await self._repo.create(prepared.new_conversation, messages)
        else:
            stored = await self._repo.append(prepared.conversation_id, messages)
        return TurnResult(
            conversation=conversation,
            conversation_id=prepared.conversation_id,
            message=stored[-1],
            response_id=result.final.response_id,
            executions=result.executions,
            model_calls=result.model_calls,
            usage=result.usage,
        )

    # --- reads --------------------------------------------------------------------------

    async def get(self, conversation_id: uuid.UUID) -> Conversation:
        conversation = await self._repo.get(conversation_id)
        if conversation is None:
            raise NotFoundError("Conversation not found")
        return conversation

    async def messages(
        self, conversation_id: uuid.UUID, *, limit: int, before_seq: int | None = None
    ) -> tuple[list[StoredMessage], bool]:
        """A page of messages (oldest first) and whether earlier ones exist."""
        page = await self._repo.list_messages(
            conversation_id, limit=limit + 1, before_seq=before_seq
        )
        return page[-limit:], len(page) > limit

    async def delete(self, conversation_id: uuid.UUID) -> None:
        if not await self._repo.delete(conversation_id):
            raise NotFoundError("Conversation not found")
