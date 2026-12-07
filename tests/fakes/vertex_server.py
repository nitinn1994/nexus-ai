"""In-process fake of the Vertex AI REST API for google-genai clients.

Injected through the SDK's public ``HttpOptions(httpx_async_client=...)`` with an
``httpx2.MockTransport``. Requests are serialized by the SDK and recorded as JSON; canned
responses (including ``alt=sse`` streams) are parsed by the SDK itself.
"""

from __future__ import annotations

import json
from typing import Any

import httpx2
from google import genai
from google.genai import types as gt
from google.oauth2.credentials import Credentials


class FakeVertex:
    def __init__(self) -> None:
        self._queue: list[httpx2.Response] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []  # (url path, JSON body)

    def add(self, response: httpx2.Response) -> None:
        self._queue.append(response)

    def add_json(self, payload: dict[str, Any], status: int = 200) -> None:
        self.add(httpx2.Response(status, json=payload))

    def add_stream(self, chunks: list[dict[str, Any]]) -> None:
        body = "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks)
        self.add(httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"}))

    def add_error(self, code: int, status: str, message: str = "error") -> None:
        self.add_json({"error": {"code": code, "message": message, "status": status}}, code)

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [body for _, body in self.requests]

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append((request.url.path, json.loads(request.content or b"{}")))
        if not self._queue:
            raise AssertionError(f"Unexpected Vertex request to {request.url.path}")
        return self._queue.pop(0)

    def client(self) -> genai.Client:
        return genai.Client(
            vertexai=True,
            project="test-project",
            location="us-central1",
            credentials=Credentials(token="test-token"),  # type: ignore[no-untyped-call]  # fake token
            http_options=gt.HttpOptions(
                httpx_async_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))
            ),
        )


# --- response builders -----------------------------------------------------------------------


def usage(prompt: int = 5, candidates: int = 7, **extra: int) -> dict[str, int]:
    return {
        "promptTokenCount": prompt,
        "candidatesTokenCount": candidates,
        "totalTokenCount": prompt + candidates + extra.get("thoughtsTokenCount", 0),
        **extra,
    }


def response(
    parts: list[dict[str, Any]],
    finish: str | None = "STOP",
    usage_: dict[str, int] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}}
    if finish is not None:
        candidate["finishReason"] = finish
    return {
        "candidates": [candidate],
        "usageMetadata": usage_ or usage(),
        "modelVersion": "gemini-test-001",
        "responseId": "resp-1",
        **extra,
    }


def function_call(
    name: str, args: dict[str, Any], call_id: str | None = None, signature: str | None = None
) -> dict[str, Any]:
    call: dict[str, Any] = {"name": name, "args": args}
    if call_id is not None:
        call["id"] = call_id
    part: dict[str, Any] = {"functionCall": call}
    if signature is not None:
        part["thoughtSignature"] = signature
    return part


def text_chunks(chunks: list[str], finish: str = "STOP") -> list[dict[str, Any]]:
    out = [
        response([{"text": c}], finish=None, usage_=usage(5, i + 1)) for i, c in enumerate(chunks)
    ]
    out[-1]["candidates"][0]["finishReason"] = finish
    return out
