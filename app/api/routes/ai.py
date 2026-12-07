"""/api/v1/ai: one-shot generation, SSE streaming and structured output."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse

from app.api import sse
from app.api.dependencies import GenerationServiceDep
from app.api.errors import ErrorResponse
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
from app.providers.types import StreamEnd, StreamEvent, TextDelta
from app.services.structured_schemas import describe_schemas, get_schema

router = APIRouter(prefix="/api/v1/ai", tags=["ai"])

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
# await the first event *before* committing to a 200 streaming response (see app/api/sse.py).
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
    return await sse.open_stream(service.stream(target, body.to_domain()), _frame)


def _frame(event: StreamEvent) -> bytes | None:
    if isinstance(event, TextDelta):
        return sse.encode("delta", DeltaEvent(text=event.text))
    if isinstance(event, StreamEnd):
        return sse.encode(
            "done",
            DoneEvent(
                provider=event.provider,
                model=event.model,
                finish_reason=event.finish_reason,
                usage=UsageOut.of(event.usage),
                response_id=event.response_id,
            ),
        )
    # Tool calls are not requested on this endpoint (no tools are sent), so none are expected.
    return None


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
