"""/api/v1/ai: one-shot generation, SSE streaming and structured output."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse, format_sse_event
from pydantic import BaseModel

from app.api.dependencies import GenerationServiceDep
from app.api.errors import ErrorBody, ErrorResponse
from app.api.schemas.ai import (
    DeltaEvent,
    DoneEvent,
    GenerateRequest,
    GenerateResponse,
    SchemaInfo,
    StructuredRequest,
    StructuredResponse,
    UsageOut,
)
from app.core.exceptions import AppError
from app.core.logging import current_request_id, get_logger
from app.providers.types import StreamEnd, StreamEvent, TextDelta
from app.services.structured_schemas import describe_schemas, get_schema

router = APIRouter(prefix="/api/v1/ai", tags=["ai"])
log = get_logger(__name__)

ERRORS: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in (400, 404, 422, 429, 502, 503, 504)
}


@router.post("/generate", response_model=GenerateResponse, responses=ERRORS)
async def generate(body: GenerateRequest, service: GenerationServiceDep) -> GenerateResponse:
    """Generate a complete response."""
    target = service.resolve(body.provider, body.model)
    result = await service.generate(target, body.to_domain())
    return GenerateResponse.of(result)


# The handler returns the EventSourceResponse itself (not response_class=...), because it must
# await the first event *before* committing to a 200 streaming response.
@router.post(
    "/stream",
    response_model=None,
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": (
                "Server-sent events: `delta` ({text}) repeated, then `done` "
                "(provider, model, finish_reason, usage) or `error` (the standard error body)."
            ),
        },
        **ERRORS,
    },
)
async def stream(body: GenerateRequest, service: GenerationServiceDep) -> EventSourceResponse:
    """Stream a response as server-sent events.

    Errors that happen before the first event (validation, capability, auth, rate limit) are
    returned as normal JSON errors with their HTTP status. Errors after streaming started are
    sent as an ``error`` event, because the 200 status has already been sent.
    """
    target = service.resolve(body.provider, body.model)
    events = service.stream(target, body.to_domain())
    first = await anext(events)  # raises before any byte is sent -> JSON error response
    return EventSourceResponse(
        _sse(first, events),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _sse(first: StreamEvent, rest: AsyncIterator[StreamEvent]) -> AsyncIterator[bytes]:
    try:
        yield _frame(first)
        async for event in rest:
            yield _frame(event)
    except AppError as exc:
        log.warning("stream_failed", code=exc.code, provider=exc.provider)
        yield _error_frame(
            ErrorBody(
                code=exc.code,
                message=exc.message,
                request_id=current_request_id(),
                provider=exc.provider,
                details=exc.details,
            )
        )
    except Exception:
        log.exception("stream_failed_unexpectedly")
        yield _error_frame(
            ErrorBody(
                code="internal_error",
                message="An unexpected error occurred",
                request_id=current_request_id(),
            )
        )
    finally:
        aclose = getattr(rest, "aclose", None)
        if aclose is not None:
            await aclose()


def _frame(event: StreamEvent) -> bytes:
    payload: BaseModel
    if isinstance(event, TextDelta):
        return _encode("delta", DeltaEvent(text=event.text))
    if isinstance(event, StreamEnd):
        payload = DoneEvent(
            provider=event.provider,
            model=event.model,
            finish_reason=event.finish_reason,
            usage=UsageOut.of(event.usage),
            response_id=event.response_id,
        )
        return _encode("done", payload)
    # Tool calls are not requested on this endpoint (no tools are sent), so none are expected.
    return b""


def _error_frame(body: ErrorBody) -> bytes:
    return _encode("error", ErrorResponse(error=body), exclude_none=True)


def _encode(event: str, payload: BaseModel, *, exclude_none: bool = False) -> bytes:
    return format_sse_event(
        event=event, data_str=payload.model_dump_json(exclude_none=exclude_none)
    )


@router.post("/structured", response_model=StructuredResponse, responses=ERRORS)
async def structured(body: StructuredRequest, service: GenerationServiceDep) -> StructuredResponse:
    """Generate output validated against a named server-side schema."""
    schema = get_schema(body.schema_name)
    target = service.resolve(body.provider, body.model)
    out = await service.generate_structured(target, body.to_domain(), schema)
    return StructuredResponse(
        schema_name=body.schema_name,
        output=out.output.model_dump(mode="json"),
        provider=out.result.provider,
        model=out.result.model,
        finish_reason=out.result.finish_reason,
        usage=UsageOut.of(out.result.usage),
        response_id=out.result.response_id,
    )


@router.get("/schemas", response_model=dict[str, SchemaInfo])
async def schemas() -> dict[str, SchemaInfo]:
    """Output schemas available to /structured."""
    return {name: SchemaInfo.model_validate(info) for name, info in describe_schemas().items()}
