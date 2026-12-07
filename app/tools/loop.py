"""The tool loop: call the model, run the tools it asks for, send results back, repeat.

Every failure that the model can recover from is returned to it as a tool error result,
never raised: unknown tool, arguments that are not a JSON object or fail validation, a tool
that needs approval, a timeout, or a handler error. Only provider errors and reaching
``max_iterations`` (``ToolLoopLimitError``) end the turn.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from app.core.exceptions import ProviderError, ToolLoopLimitError
from app.core.logging import get_logger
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
    ToolChoice,
    ToolResultPart,
    Usage,
)
from app.repositories.conversations import NewMessage
from app.services.generation import GenerationService, Target
from app.tools.registry import Tool, ToolError, ToolOutput

log = get_logger(__name__)

# Calls beyond this in one model response get an error result instead of running.
MAX_CALLS_PER_STEP = 16


@dataclass(frozen=True)
class ToolExecution:
    call: ToolCallPart
    result: ToolResultPart
    duration_ms: int


@dataclass
class LoopResult:
    messages: list[NewMessage]  # assistant/tool messages produced, in order
    final: GenerationResult  # the last model response (no tool calls)
    executions: list[ToolExecution] = field(default_factory=list)
    model_calls: int = 0
    usage: Usage | None = None  # summed over all model calls


@dataclass(frozen=True)
class LoopSettings:
    max_iterations: int = 5
    timeout_seconds: float = 10.0
    max_result_chars: int = 20_000


class ToolLoop:
    def __init__(self, generation: GenerationService, settings: LoopSettings) -> None:
        self._generation = generation
        self._settings = settings

    async def run(
        self,
        target: Target,
        request: GenerationRequest,
        tools: Sequence[Tool[Any]] = (),
        tool_choice: ToolChoice | None = None,
    ) -> LoopResult:
        state = _State(request, tools, tool_choice)
        while True:
            result = await self._generation.generate(target, state.next_request())
            if await self._after_step(state, result) is None:
                return state.finish(result)

    async def stream(
        self,
        target: Target,
        request: GenerationRequest,
        tools: Sequence[Tool[Any]] = (),
        tool_choice: ToolChoice | None = None,
    ) -> AsyncIterator[TextDelta | ToolCallEvent | ToolExecution | LoopResult]:
        """Text deltas and tool events as they happen; the ``LoopResult`` is the last item."""
        state = _State(request, tools, tool_choice)
        while True:
            text: list[str] = []
            calls: list[ToolCallPart] = []
            end: StreamEnd | None = None
            async for event in self._generation.stream(target, state.next_request()):
                if isinstance(event, TextDelta):
                    text.append(event.text)
                    yield event
                elif isinstance(event, ToolCallEvent):
                    calls.append(event.call)
                    yield event
                elif isinstance(event, StreamEnd):
                    end = event
            if end is None:  # adapters always end with StreamEnd; guard anyway
                raise ProviderError("The model stream ended without completing")
            parts: list[Part] = [TextPart(text="".join(text))] if text or not calls else []
            result = GenerationResult(
                provider=end.provider,
                model=end.model,
                message=Message(role=Role.ASSISTANT, parts=[*parts, *calls]),
                finish_reason=end.finish_reason,
                usage=end.usage,
                response_id=end.response_id,
            )
            executions = await self._after_step(state, result)
            if executions is None:
                yield state.finish(result)
                return
            for execution in executions:
                yield execution

    async def _after_step(
        self, state: _State, result: GenerationResult
    ) -> list[ToolExecution] | None:
        """Record the step; run its tool calls. None when the model is done."""
        state.record(result)
        calls = result.tool_calls
        if not calls:
            return None
        if state.model_calls >= self._settings.max_iterations:
            raise ToolLoopLimitError(
                "The model did not finish within the tool-call limit",
                details={"max_iterations": self._settings.max_iterations},
                provider=result.provider.value,
            )
        executions = await asyncio.gather(
            *(
                self._execute(call, state.tools, over_limit=i >= MAX_CALLS_PER_STEP)
                for i, call in enumerate(calls)
            )
        )
        state.add_results(executions)
        return list(executions)

    async def _execute(
        self, call: ToolCallPart, tools: dict[str, Tool[Any]], *, over_limit: bool
    ) -> ToolExecution:
        started = time.perf_counter()
        content, is_error = await self._run_tool(call, tools, over_limit=over_limit)
        if len(content) > self._settings.max_result_chars:
            content = content[: self._settings.max_result_chars] + "\n[truncated]"
        duration_ms = round((time.perf_counter() - started) * 1000)
        # Arguments and results are not logged: they can contain personal data.
        log.info("tool_call", tool=call.name, is_error=is_error, duration_ms=duration_ms)
        return ToolExecution(
            call=call,
            result=ToolResultPart(
                tool_call_id=call.id, name=call.name, content=content, is_error=is_error
            ),
            duration_ms=duration_ms,
        )

    async def _run_tool(
        self, call: ToolCallPart, tools: dict[str, Tool[Any]], *, over_limit: bool
    ) -> tuple[str, bool]:
        if over_limit:
            return f"Not run: at most {MAX_CALLS_PER_STEP} tool calls per response.", True
        tool = tools.get(call.name)
        if tool is None:
            return f"Unknown tool '{call.name}'. Available: {', '.join(sorted(tools))}.", True
        if call.raw_arguments is not None:
            return "Invalid arguments: expected a JSON object.", True
        try:
            args = tool.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
                for e in exc.errors(include_url=False)
            )
            return f"Invalid arguments: {problems}. Fix them and call the tool again.", True
        if tool.sensitive:
            return "This tool needs human approval and cannot run here.", True
        try:
            output = await asyncio.wait_for(tool.handler(args), self._settings.timeout_seconds)
        except TimeoutError:
            return f"The tool timed out after {self._settings.timeout_seconds:g} seconds.", True
        except ToolError as exc:
            return str(exc), True
        except Exception:
            log.exception("tool_failed", tool=call.name)
            return "The tool failed unexpectedly.", True
        return _serialize(output), False


class _State:
    """Messages and counters of one loop run."""

    def __init__(
        self,
        request: GenerationRequest,
        tools: Sequence[Tool[Any]],
        tool_choice: ToolChoice | None,
    ) -> None:
        self.tools = {t.name: t for t in tools}
        self._base = request.model_copy(
            update={
                "tools": [t.spec() for t in tools],
                "tool_choice": tool_choice if tools else None,
            }
        )
        self.produced: list[NewMessage] = []
        self.executions: list[ToolExecution] = []
        self.model_calls = 0
        self._usage: Usage | None = None

    def next_request(self) -> GenerationRequest:
        update: dict[str, Any] = {
            "messages": [*self._base.messages, *(m.message for m in self.produced)]
        }
        if self.model_calls > 0:
            # A forced choice ("required" or a named tool) applies to the first call only;
            # keeping it would force a tool call on every step and never let the model answer.
            update["tool_choice"] = None
        return self._base.model_copy(update=update)

    def record(self, result: GenerationResult) -> None:
        self.model_calls += 1
        self.produced.append(
            NewMessage(
                message=result.message,
                provider=result.provider,
                model=result.model,
                finish_reason=result.finish_reason,
                usage=result.usage,
            )
        )
        if result.usage is not None:
            u = self._usage or Usage()
            self._usage = Usage(
                input_tokens=u.input_tokens + result.usage.input_tokens,
                output_tokens=u.output_tokens + result.usage.output_tokens,
                total_tokens=u.total_tokens + result.usage.total_tokens,
                cached_input_tokens=(
                    (u.cached_input_tokens or 0) + result.usage.cached_input_tokens
                    if result.usage.cached_input_tokens is not None
                    else u.cached_input_tokens
                ),
            )

    def add_results(self, executions: Sequence[ToolExecution]) -> None:
        self.executions.extend(executions)
        self.produced.append(
            NewMessage(message=Message(role=Role.TOOL, parts=[e.result for e in executions]))
        )

    def finish(self, final: GenerationResult) -> LoopResult:
        return LoopResult(
            messages=self.produced,
            final=final,
            executions=self.executions,
            model_calls=self.model_calls,
            usage=self._usage,
        )


def _serialize(output: ToolOutput) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    return json.dumps(output, default=str, ensure_ascii=False)
