"""/api/v1/rag: answers grounded in the uploaded documents, with sources."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse

from app.api import sse
from app.api.dependencies import RagServiceDep
from app.api.errors import ErrorResponse
from app.api.schemas.ai import DeltaEvent, UsageOut
from app.api.schemas.rag import (
    RagDoneEvent,
    RagQueryRequest,
    RagQueryResponse,
    SourceOut,
    SourcesEvent,
)
from app.providers.types import StreamEnd, StreamEvent, TextDelta
from app.rag.prompt import NO_SOURCES_ANSWER
from app.services.rag import Retrieval

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])

ERRORS: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in (400, 404, 422, 429, 502, 503, 504)
}


@router.post(
    "/query",
    response_model=None,
    responses={
        200: {
            "model": RagQueryResponse,
            "content": {"text/event-stream": {}},
            "description": (
                "JSON, or with `stream: true` server-sent events: `sources` (the retrieved "
                "chunks), `delta` ({text}) repeated, then `done` or `error`."
            ),
        },
        **ERRORS,
    },
)
async def query(
    body: RagQueryRequest, service: RagServiceDep
) -> RagQueryResponse | EventSourceResponse:
    """Answer a question from the indexed documents and return the sources used.

    The answer cites sources by number ([1], [2]). If no relevant content is found, the model is
    not called: `grounded` is false and `answer` says nothing was found.
    """
    if body.stream:
        return await sse.open_stream(service.stream(body.to_query()), _frame)
    return RagQueryResponse.of(await service.answer(body.to_query()))


def _frame(event: Retrieval | StreamEvent) -> bytes | None:
    if isinstance(event, Retrieval):
        grounded = bool(event.sources)
        frame = sse.encode(
            "sources",
            SourcesEvent(
                sources=[SourceOut.of(s) for s in event.sources],
                grounded=grounded,
                embedding_usage=UsageOut.of(event.embedding_usage),
            ),
        )
        if not grounded:  # the model is not called: send the fixed answer and finish
            done = RagDoneEvent(
                provider=None, model=None, finish_reason=None, usage=None, response_id=None
            )
            frame += sse.encode("delta", DeltaEvent(text=NO_SOURCES_ANSWER))
            frame += sse.encode("done", done)
        return frame
    if isinstance(event, TextDelta):
        return sse.encode("delta", DeltaEvent(text=event.text))
    if isinstance(event, StreamEnd):
        return sse.encode(
            "done",
            RagDoneEvent(
                provider=event.provider,
                model=event.model,
                finish_reason=event.finish_reason,
                usage=UsageOut.of(event.usage),
                response_id=event.response_id,
            ),
        )
    return None  # no tools are sent, so no tool calls are expected
