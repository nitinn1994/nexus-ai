"""Multi-turn conversations stored in PostgreSQL (ADR-0002).

Each turn loads the stored history, trims it, sends it with the new user message to the
selected provider, and stores the user message and the reply together, in one transaction,
only after the model answered. A failed turn therefore leaves nothing behind and can simply be
retried. A new conversation is created the same way, with its first turn.

Concurrent turns on the same conversation are both stored, in completion order; neither sees
the other's messages in its prompt.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.core.config import ProviderName, Settings
from app.core.exceptions import NotFoundError
from app.providers.types import (
    GenerationRequest,
    GenerationResult,
    Message,
    Part,
    Role,
    StreamEnd,
    TextDelta,
    TextPart,
    ToolCallEvent,
    ToolCallPart,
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


@dataclass(frozen=True)
class TurnInput:
    message: Message  # the new user message
    provider: ProviderName | None = None
    model: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None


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
    user_message: Message


@dataclass(frozen=True)
class TurnResult:
    conversation: Conversation | None  # set for a new conversation
    conversation_id: uuid.UUID
    message: StoredMessage  # the stored assistant reply
    response_id: str | None


class ChatService:
    def __init__(
        self, generation: GenerationService, repo: ConversationRepository, settings: Settings
    ) -> None:
        self._generation = generation
        self._repo = repo
        self._settings = settings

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
            user_message=turn.message,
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
            user_message=turn.message,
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
        result = await self._generation.generate(prepared.target, prepared.request)
        return await self._save(prepared, result)

    async def stream(self, prepared: PreparedTurn) -> AsyncIterator[TextDelta | TurnResult]:
        """Text deltas while the model answers, then the stored ``TurnResult`` (last item).

        The reply is stored only once the stream completed. If the client disconnects or the
        provider fails mid-stream, nothing is stored.
        """
        text: list[str] = []
        calls: list[ToolCallPart] = []
        async for event in self._generation.stream(prepared.target, prepared.request):
            if isinstance(event, TextDelta):
                text.append(event.text)
                yield event
            elif isinstance(event, ToolCallEvent):
                calls.append(event.call)
            elif isinstance(event, StreamEnd):
                parts: list[Part] = [TextPart(text="".join(text))] if text or not calls else []
                result = GenerationResult(
                    provider=event.provider,
                    model=event.model,
                    message=Message(role=Role.ASSISTANT, parts=[*parts, *calls]),
                    finish_reason=event.finish_reason,
                    usage=event.usage,
                    response_id=event.response_id,
                )
                yield await self._save(prepared, result)

    async def _save(self, prepared: PreparedTurn, result: GenerationResult) -> TurnResult:
        messages = [
            NewMessage(message=prepared.user_message),
            NewMessage(
                message=result.message,
                provider=result.provider,
                model=result.model,
                finish_reason=result.finish_reason,
                usage=result.usage,
            ),
        ]
        conversation: Conversation | None = None
        if prepared.new_conversation is not None:
            conversation, stored = await self._repo.create(prepared.new_conversation, messages)
        else:
            stored = await self._repo.append(prepared.conversation_id, messages)
        return TurnResult(
            conversation=conversation,
            conversation_id=prepared.conversation_id,
            message=stored[-1],
            response_id=result.response_id,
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
