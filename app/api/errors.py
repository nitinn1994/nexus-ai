"""Maps exceptions to the standard error envelope."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import AppError, ProviderRateLimitError
from app.core.logging import current_request_id, get_logger

log = get_logger(__name__)


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    provider: str | None = None
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


def _envelope(status: int, body: ErrorBody, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=ErrorResponse(error=body).model_dump(exclude_none=True),
        headers=headers,
    )


async def _app_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppError)
    if exc.status_code >= 500:
        log.error("app_error", code=exc.code, provider=exc.provider, error=exc.message)
    else:
        log.info("app_error", code=exc.code, provider=exc.provider)
    headers = None
    if isinstance(exc, ProviderRateLimitError) and exc.retry_after is not None:
        headers = {"Retry-After": str(max(1, round(exc.retry_after)))}
    body = ErrorBody(
        code=exc.code,
        message=exc.message,
        request_id=current_request_id(),
        provider=exc.provider,
        details=exc.details,
    )
    return _envelope(exc.status_code, body, headers)


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = [
        {"loc": list(e.get("loc", ())), "msg": e.get("msg"), "type": e.get("type")}
        for e in exc.errors()
    ]
    body = ErrorBody(
        code="validation_error",
        message="Request validation failed",
        request_id=current_request_id(),
        details={"errors": errors},
    )
    return _envelope(422, body)


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    body = ErrorBody(code=code, message=str(exc.detail), request_id=current_request_id())
    return _envelope(exc.status_code, body, dict(exc.headers) if exc.headers else None)


def internal_error_response(request_id: str | None) -> JSONResponse:
    """Generic 500. Never exposes exception details to the client.

    Unhandled exceptions are caught by RequestContextMiddleware, which calls this."""
    body = ErrorBody(
        code="internal_error", message="An unexpected error occurred", request_id=request_id
    )
    return _envelope(500, body)


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _app_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
