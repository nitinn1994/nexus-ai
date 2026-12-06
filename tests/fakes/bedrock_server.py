"""In-process fake of the Bedrock Runtime HTTP API for boto3 clients.

A ``before-send`` hook returns canned HTTP responses, so requests go through botocore's real
serializer (and are captured as JSON) and responses through botocore's real parser, including
the binary ``application/vnd.amazon.eventstream`` framing used by ConverseStream.
``botocore.stub.Stubber`` cannot stub event streams, which is why this exists.
"""

from __future__ import annotations

import io
import json
import struct
import zlib
from typing import Any

import boto3
import urllib3
from botocore.awsrequest import AWSResponse
from botocore.config import Config

JSON = {"content-type": "application/json"}


class FakeBedrock:
    def __init__(self) -> None:
        self._queue: list[tuple[int, dict[str, str], bytes]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []  # (url path, JSON body)

    def add(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self._queue.append((status, headers or JSON, body))

    def add_json(self, payload: dict[str, Any], status: int = 200) -> None:
        self.add(status, json.dumps(payload).encode())

    def add_events(self, events: list[bytes]) -> None:
        self.add(200, b"".join(events), {"content-type": "application/vnd.amazon.eventstream"})

    def add_error(self, status: int, code: str, message: str = "error") -> None:
        self.add(
            status,
            json.dumps({"message": message}).encode(),
            {**JSON, "x-amzn-ErrorType": f"{code}:http://internal.amazon.com/coral/"},
        )

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [body for _, body in self.requests]

    def client(self) -> Any:
        client = boto3.session.Session().client(
            "bedrock-runtime",
            region_name="us-east-1",
            aws_access_key_id="test",
            aws_secret_access_key="test",  # dummy credentials, only used to sign faked requests
            config=Config(retries={"total_max_attempts": 1}),
        )
        client.meta.events.register("before-send.bedrock-runtime", self._send)
        return client

    def _send(self, request: Any, **_: Any) -> AWSResponse:
        path = urllib3.util.parse_url(request.url).path or ""
        self.requests.append((path, json.loads(request.body or b"{}")))
        if not self._queue:
            raise AssertionError(f"Unexpected Bedrock request to {path}")
        status, headers, body = self._queue.pop(0)
        raw = urllib3.HTTPResponse(
            body=io.BytesIO(body), status=status, headers=headers, preload_content=False
        )
        return AWSResponse(request.url, status, headers, raw)


# --- response builders -----------------------------------------------------------------------


def usage(input_tokens: int = 5, output_tokens: int = 7, **extra: int) -> dict[str, int]:
    return {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "totalTokens": input_tokens + output_tokens,
        **extra,
    }


def converse(
    content: list[dict[str, Any]],
    stop_reason: str = "end_turn",
    usage_: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop_reason,
        "usage": usage_ or usage(),
        "metrics": {"latencyMs": 10},
    }


def tool_use(tool_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"toolUse": {"toolUseId": tool_id, "name": name, "input": args}}


def _header(name: str, value: str) -> bytes:
    n, v = name.encode(), value.encode()
    return struct.pack("!B", len(n)) + n + struct.pack("!BH", 7, len(v)) + v  # 7 = string


def _frame(headers: dict[str, str], payload: bytes) -> bytes:
    """One AWS event stream message: prelude, headers, payload, CRC32 checksums."""
    h = b"".join(_header(k, v) for k, v in headers.items())
    prelude = struct.pack("!II", 12 + len(h) + len(payload) + 4, len(h))
    prelude += struct.pack("!I", zlib.crc32(prelude))
    message = prelude + h + payload
    return message + struct.pack("!I", zlib.crc32(message))


def event(event_type: str, payload: dict[str, Any]) -> bytes:
    return _frame(
        {":event-type": event_type, ":message-type": "event", ":content-type": "application/json"},
        json.dumps(payload).encode(),
    )


def stream_exception(exception_type: str, message: str) -> bytes:
    return _frame(
        {
            ":exception-type": exception_type,
            ":message-type": "exception",
            ":content-type": "application/json",
        },
        json.dumps({"message": message}).encode(),
    )


def text_stream(chunks: list[str], stop_reason: str = "end_turn") -> list[bytes]:
    return [
        event("messageStart", {"role": "assistant"}),
        *(
            event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": c}})
            for c in chunks
        ),
        event("contentBlockStop", {"contentBlockIndex": 0}),
        event("messageStop", {"stopReason": stop_reason}),
        event("metadata", {"usage": usage(), "metrics": {"latencyMs": 10}}),
    ]


def tool_stream(tool_id: str, name: str, fragments: list[str]) -> list[bytes]:
    return [
        event("messageStart", {"role": "assistant"}),
        event(
            "contentBlockStart",
            {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": tool_id, "name": name}}},
        ),
        *(
            event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": f}}})
            for f in fragments
        ),
        event("contentBlockStop", {"contentBlockIndex": 0}),
        event("messageStop", {"stopReason": "tool_use"}),
        event("metadata", {"usage": usage(), "metrics": {"latencyMs": 10}}),
    ]
