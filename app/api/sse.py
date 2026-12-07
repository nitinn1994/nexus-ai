"""Server-sent events shared by the streaming endpoints.

The first event is awaited *before* the response starts, so errors raised before streaming
(validation, capability, auth, rate limit, not found) are returned as normal JSON errors with
their HTTP status. Errors after that are sent as an ``error`` event (the standard error body),
because the 200 status has already been sent.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable

from fastapi.sse import EventSourceResponse, format_sse_event
from pydantic import BaseModel

from app.api.errors import ErrorBody, ErrorResponse
from app.core.exceptions import AppError
from app.core.logging import current_request_id, get_logger

log = get_logger(__name__)

HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


async def open_stream[T](
    events: AsyncIterator[T],
    encode: Callable[[T], bytes | None],
    *,
    headers: dict[str, str] | None = None,
) -> EventSourceResponse:
    """Await the first event (errors propagate as JSON responses), then stream the rest."""
    first = await anext(events)
    return EventSourceResponse(
        _frames(first, events, encode), headers={**HEADERS, **(headers or {})}
    )


async def _frames[T](
    first: T, rest: AsyncIterator[T], encode: Callable[[T], bytes | None]
) -> AsyncIterator[bytes]:
    try:
        if (frame := encode(first)) is not None:
            yield frame
        async for event in rest:
            if (frame := encode(event)) is not None:
                yield frame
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


def encode(event: str, payload: BaseModel, *, exclude_none: bool = False) -> bytes:
    return format_sse_event(
        event=event, data_str=payload.model_dump_json(exclude_none=exclude_none)
    )


def _error_frame(body: ErrorBody) -> bytes:
    return encode("error", ErrorResponse(error=body), exclude_none=True)
