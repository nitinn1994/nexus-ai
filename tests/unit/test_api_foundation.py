from __future__ import annotations

import httpx
from fastapi import FastAPI
from pydantic import BaseModel

from app.core.exceptions import (
    CapabilityNotSupportedError,
    ProviderAuthError,
    ProviderRateLimitError,
)


async def test_health(client: httpx.AsyncClient) -> None:
    r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert body["default_provider"] == "openai"


async def test_request_id_generated_and_echoed(client: httpx.AsyncClient) -> None:
    r = await client.get("/health")
    assert len(r.headers["x-request-id"]) == 32

    r = await client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"


async def test_unsafe_request_id_is_replaced(client: httpx.AsyncClient) -> None:
    r = await client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert r.headers["x-request-id"] != "bad id\twith spaces"


async def test_404_uses_error_envelope(client: httpx.AsyncClient) -> None:
    r = await client.get("/nope", headers={"X-Request-ID": "rid-1"})
    assert r.status_code == 404
    assert r.json() == {
        "error": {"code": "not_found", "message": "Not Found", "request_id": "rid-1"}
    }


async def test_app_errors_map_to_status_and_envelope(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    @app.get("/_cap")
    async def cap() -> None:
        raise CapabilityNotSupportedError(
            "Structured output is not supported by this model", provider="bedrock"
        )

    @app.get("/_auth")
    async def auth() -> None:
        raise ProviderAuthError("credentials rejected", provider="azure")

    @app.get("/_rate")
    async def rate() -> None:
        raise ProviderRateLimitError("slow down", retry_after=7.2, provider="openai")

    r = await client.get("/_cap")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "capability_not_supported"
    assert r.json()["error"]["provider"] == "bedrock"

    r = await client.get("/_auth")
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "provider_auth_error"

    r = await client.get("/_rate")
    assert r.status_code == 429
    assert r.headers["retry-after"] == "7"


class Body(BaseModel):
    n: int


async def test_validation_errors_use_envelope(app: FastAPI, client: httpx.AsyncClient) -> None:
    @app.post("/_v")
    async def v(body: Body) -> int:
        return body.n

    r = await client.post("/_v", json={"n": "not-int"})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation_error"
    assert err["details"]["errors"][0]["loc"] == ["body", "n"]


async def test_unhandled_error_hides_details_and_keeps_request_id(app: FastAPI) -> None:
    @app.get("/_boom")
    async def boom() -> None:
        raise RuntimeError("database password is hunter2")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.get("/_boom", headers={"X-Request-ID": "rid-500"})
    assert r.status_code == 500
    assert r.headers["x-request-id"] == "rid-500"
    assert r.json() == {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred",
            "request_id": "rid-500",
        }
    }
    assert "hunter2" not in r.text
