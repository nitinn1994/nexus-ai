"""Per-provider harnesses for the ChatProvider contract suite.

Every adapter must pass tests/contract/test_chat_contract.py. A harness knows how to build
the adapter against a mocked SDK and how to queue provider-native responses.
New providers (Bedrock, Vertex, Azure) add a harness here and to HARNESSES.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from openai import AsyncOpenAI

from app.core.config import ProviderName
from app.providers.azure import provider as azure
from app.providers.base import BaseChatProvider
from app.providers.bedrock import provider as bedrock
from app.providers.capabilities import Capability, CapabilityResolver
from app.providers.openai.provider import BASELINE_CAPABILITIES, OpenAIChatProvider
from app.providers.resilience import RetryPolicy
from app.providers.vertex import provider as vertex
from tests.fakes import bedrock_server as br
from tests.fakes import openai_server as oa
from tests.fakes import vertex_server as vx


def fast_retry(max_attempts: int) -> RetryPolicy:
    return RetryPolicy(
        max_attempts=max_attempts, initial_backoff=0, max_backoff=0, timeout_seconds=5
    )


class ProviderHarness(ABC):
    server: Any  # the provider's fake, which records request ``bodies``

    name: ProviderName

    @abstractmethod
    def make(
        self, *, remove: frozenset[Capability] = frozenset(), max_attempts: int = 1
    ) -> BaseChatProvider: ...

    @property
    @abstractmethod
    def request_count(self) -> int: ...

    @abstractmethod
    def add_text(self, text: str, *, input_tokens: int, output_tokens: int) -> None: ...
    @abstractmethod
    def add_tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None: ...
    @abstractmethod
    def add_stream_text(self, chunks: list[str]) -> None: ...
    @abstractmethod
    def add_stream_tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None: ...
    @abstractmethod
    def add_structured(self, json_text: str) -> None: ...
    @abstractmethod
    def add_auth_error(self) -> None: ...
    @abstractmethod
    def add_rate_limit(self) -> None: ...

    @abstractmethod
    def last_request_tool_exchange(self) -> tuple[str, str, str]:
        """(tool call id sent back, tool name, tool result content) from the last request."""

    def last_request_contains(self, text: str) -> bool:
        """Whether ``text`` appears (JSON-escaped) anywhere in the last request body."""
        body = json.dumps(self.server.bodies[-1], ensure_ascii=False)
        return json.dumps(text, ensure_ascii=False)[1:-1] in body

    @abstractmethod
    def last_request_transcript(self) -> list[tuple[str, str]]:
        """(user|assistant, text) for each non-system turn sent in the last request."""


class OpenAIHarness(ProviderHarness):
    name = ProviderName.OPENAI

    def __init__(self) -> None:
        self.server = oa.FakeOpenAI()

    def make(
        self, *, remove: frozenset[Capability] = frozenset(), max_attempts: int = 1
    ) -> BaseChatProvider:
        client = AsyncOpenAI(
            api_key="sk-test", max_retries=0, http_client=self.server.http_client()
        )
        resolver = CapabilityResolver(self.name, BASELINE_CAPABILITIES - remove, {})
        return OpenAIChatProvider(
            client, default_model="gpt-test", capabilities=resolver, retry=fast_retry(max_attempts)
        )

    @property
    def request_count(self) -> int:
        return len(self.server.requests)

    def add_text(self, text: str, *, input_tokens: int, output_tokens: int) -> None:
        self.server.add(
            oa.response_body([oa.text_item(text)], usage_=oa.usage(input_tokens, output_tokens))
        )

    def add_tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        self.server.add(oa.response_body([oa.call_item(call_id, name, json.dumps(args))]))

    def add_stream_text(self, chunks: list[str]) -> None:
        events: list[dict[str, Any]] = [
            {"type": "response.created", "response": oa.response_body([], status="in_progress")}
        ]
        events += [
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": c,
                "logprobs": [],
            }
            for c in chunks
        ]
        events.append(
            {
                "type": "response.completed",
                "response": oa.response_body([oa.text_item("".join(chunks))]),
            }
        )
        self.server.add(oa.sse(events))

    def add_stream_tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        item = oa.call_item(call_id, name, json.dumps(args))
        self.server.add(
            oa.sse(
                [
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": item["id"],
                        "output_index": 0,
                        "delta": item["arguments"],
                    },
                    {"type": "response.output_item.done", "output_index": 0, "item": item},
                    {"type": "response.completed", "response": oa.response_body([item])},
                ]
            )
        )

    def add_structured(self, json_text: str) -> None:
        self.server.add(oa.response_body([oa.text_item(json_text)]))

    def add_auth_error(self) -> None:
        self.server.add(oa.error(401, "invalid_api_key", "Incorrect API key provided: sk-te**"))

    def add_rate_limit(self) -> None:
        self.server.add(oa.error(429, "rate_limit_exceeded", **{"retry-after-ms": "1"}))

    def last_request_tool_exchange(self) -> tuple[str, str, str]:
        items = self.server.bodies[-1]["input"]
        call = next(i for i in items if i.get("type") == "function_call")
        output = next(i for i in items if i.get("type") == "function_call_output")
        assert output["call_id"] == call["call_id"]
        return call["call_id"], call["name"], output["output"]

    def last_request_transcript(self) -> list[tuple[str, str]]:
        out = []
        for item in self.server.bodies[-1]["input"]:
            if item.get("role") in ("user", "assistant"):
                content = item["content"]
                text = content if isinstance(content, str) else "".join(c["text"] for c in content)
                out.append((item["role"], text))
        return out


class BedrockHarness(ProviderHarness):
    name = ProviderName.BEDROCK

    def __init__(self) -> None:
        self.server = br.FakeBedrock()

    def make(
        self, *, remove: frozenset[Capability] = frozenset(), max_attempts: int = 1
    ) -> BaseChatProvider:
        resolver = CapabilityResolver(self.name, bedrock.BASELINE_CAPABILITIES - remove, {})
        return bedrock.BedrockChatProvider(
            self.server.client(),
            default_model="anthropic.test-v1:0",
            capabilities=resolver,
            retry=fast_retry(max_attempts),
        )

    @property
    def request_count(self) -> int:
        return len(self.server.requests)

    def add_text(self, text: str, *, input_tokens: int, output_tokens: int) -> None:
        self.server.add_json(
            br.converse([{"text": text}], usage_=br.usage(input_tokens, output_tokens))
        )

    def add_tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        self.server.add_json(br.converse([br.tool_use(call_id, name, args)], "tool_use"))

    def add_stream_text(self, chunks: list[str]) -> None:
        self.server.add_events(br.text_stream(chunks))

    def add_stream_tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        raw = json.dumps(args)
        self.server.add_events(br.tool_stream(call_id, name, [raw[:5], raw[5:]]))

    def add_structured(self, json_text: str) -> None:
        self.server.add_json(br.converse([{"text": json_text}]))

    def add_auth_error(self) -> None:
        self.server.add_error(403, "AccessDeniedException", "User: arn:aws:iam::123:user/x is not")

    def add_rate_limit(self) -> None:
        self.server.add_error(429, "ThrottlingException", "Too many requests")

    def last_request_tool_exchange(self) -> tuple[str, str, str]:
        messages = self.server.bodies[-1]["messages"]
        blocks = [b for m in messages for b in m["content"]]
        use = next(b["toolUse"] for b in blocks if "toolUse" in b)
        result = next(b["toolResult"] for b in blocks if "toolResult" in b)
        assert result["toolUseId"] == use["toolUseId"]
        return use["toolUseId"], use["name"], result["content"][0]["text"]

    def last_request_transcript(self) -> list[tuple[str, str]]:
        return [
            (m["role"], "".join(b.get("text", "") for b in m["content"]))
            for m in self.server.bodies[-1]["messages"]
        ]


class VertexHarness(ProviderHarness):
    name = ProviderName.VERTEX

    def __init__(self) -> None:
        self.server = vx.FakeVertex()

    def make(
        self, *, remove: frozenset[Capability] = frozenset(), max_attempts: int = 1
    ) -> BaseChatProvider:
        resolver = CapabilityResolver(self.name, vertex.BASELINE_CAPABILITIES - remove, {})
        return vertex.VertexChatProvider(
            self.server.client(),
            default_model="gemini-test",
            capabilities=resolver,
            retry=fast_retry(max_attempts),
        )

    @property
    def request_count(self) -> int:
        return len(self.server.requests)

    def add_text(self, text: str, *, input_tokens: int, output_tokens: int) -> None:
        self.server.add_json(
            vx.response([{"text": text}], usage_=vx.usage(input_tokens, output_tokens))
        )

    def add_tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        self.server.add_json(vx.response([vx.function_call(name, args, call_id)]))

    def add_stream_text(self, chunks: list[str]) -> None:
        self.server.add_stream(vx.text_chunks(chunks))

    def add_stream_tool_call(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        self.server.add_stream([vx.response([vx.function_call(name, args, call_id)])])

    def add_structured(self, json_text: str) -> None:
        self.server.add_json(vx.response([{"text": json_text}]))

    def add_auth_error(self) -> None:
        self.server.add_error(
            403, "PERMISSION_DENIED", "Permission denied for sa@proj.iam.gserviceaccount.com"
        )

    def add_rate_limit(self) -> None:
        self.server.add_error(429, "RESOURCE_EXHAUSTED", "Resource exhausted")

    def last_request_tool_exchange(self) -> tuple[str, str, str]:
        contents = self.server.bodies[-1]["contents"]
        parts = [p for c in contents for p in c["parts"]]
        call = next(p["functionCall"] for p in parts if "functionCall" in p)
        result = next(p["functionResponse"] for p in parts if "functionResponse" in p)
        assert result["id"] == call["id"]
        assert result["name"] == call["name"]
        return call["id"], call["name"], result["response"]["output"]

    def last_request_transcript(self) -> list[tuple[str, str]]:
        roles = {"user": "user", "model": "assistant"}
        return [
            (roles[c["role"]], "".join(p.get("text", "") for p in c["parts"]))
            for c in self.server.bodies[-1]["contents"]
        ]


class AzureHarness(OpenAIHarness):
    """Azure OpenAI speaks the OpenAI Responses API; only the client wiring differs."""

    name = ProviderName.AZURE

    def make(
        self, *, remove: frozenset[Capability] = frozenset(), max_attempts: int = 1
    ) -> BaseChatProvider:
        client = AsyncOpenAI(
            api_key="test-key",
            base_url=azure.v1_base_url("https://res.openai.azure.com"),
            max_retries=0,
            http_client=self.server.http_client(),
        )
        resolver = CapabilityResolver(self.name, azure.BASELINE_CAPABILITIES - remove, {})
        return azure.AzureOpenAIChatProvider(
            client,
            default_model="my-gpt-deployment",
            capabilities=resolver,
            retry=fast_retry(max_attempts),
        )


HARNESSES: list[type[ProviderHarness]] = [
    OpenAIHarness,
    BedrockHarness,
    VertexHarness,
    AzureHarness,
]
