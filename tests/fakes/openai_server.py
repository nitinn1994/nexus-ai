"""In-process fake of the OpenAI HTTP API, plugged into the real SDK via ``http_client``.

openai 3.x uses ``httpx2`` (not ``httpx``), so respx cannot intercept it; httpx2's
MockTransport is used instead. Requests are recorded so tests can assert on what the adapter
actually sent over the wire.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any

import httpx2


def usage(inp: int = 10, out: int = 5, cached: int = 0) -> dict[str, Any]:
    return {
        "input_tokens": inp,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": out,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": inp + out,
    }


def text_item(text: str, *, refusal: bool = False) -> dict[str, Any]:
    content = (
        {"type": "refusal", "refusal": text}
        if refusal
        else {"type": "output_text", "text": text, "annotations": []}
    )
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [content],
    }


def call_item(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def response_body(
    output: list[dict[str, Any]],
    *,
    status: str = "completed",
    incomplete_reason: str | None = None,
    model: str = "gpt-test",
    usage_: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "resp_123",
        "object": "response",
        "created_at": 1_700_000_000,
        "model": model,
        "status": status,
        "output": output,
        "usage": usage_ or usage(),
        "error": None,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "instructions": None,
        "metadata": {},
        "parallel_tool_calls": True,
        "temperature": 1.0,
        "top_p": 1.0,
        "tool_choice": "auto",
        "tools": [],
    }


def sse(events: list[dict[str, Any]]) -> httpx2.Response:
    body = "".join(
        f"event: {e['type']}\ndata: {json.dumps({**e, 'sequence_number': i})}\n\n"
        for i, e in enumerate(events)
    )
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def error(status: int, code: str, message: str = "error", **headers: str) -> httpx2.Response:
    body = {"error": {"message": message, "type": "invalid_request_error", "code": code}}
    return httpx2.Response(status, json=body, headers=headers)


class FakeOpenAI:
    def __init__(self) -> None:
        self.responses: deque[httpx2.Response] = deque()
        self.requests: list[httpx2.Request] = []

    def add(self, response: httpx2.Response | dict[str, Any]) -> None:
        if isinstance(response, dict):
            response = httpx2.Response(200, json=response)
        self.responses.append(response)

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")
        return self.responses.popleft()

    def http_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))
