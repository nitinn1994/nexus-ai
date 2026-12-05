# NexusAI — Architecture

Status: **Proposed** (planning stage, no application code yet). Last updated 2026-12-05.

## 1. Goal

A single FastAPI backend whose business features (chat, structured output, tool calling, RAG,
an inventory agent) run unchanged on **OpenAI, Amazon Bedrock, Google Vertex AI and Azure AI**.
The provider is chosen by configuration. Providers are *not* assumed to be equivalent: each one
declares its capabilities, and an unsupported request fails loudly with a typed error.

## 2. Layers

```text
            HTTP (FastAPI routes, Pydantic schemas, SSE)          app/api
                              │  depends on
            Application services (use cases)                     app/services
   generation · conversation · tools · retrieval · agent (LangGraph)
          │                    │                      │
          ▼                    ▼                      ▼
  Provider ports        Repository ports        Vector store port
  (ChatProvider,        (ConversationRepo,      (VectorStore)
   EmbeddingProvider)    DocumentRepo)
          │                    │                      │
          ▼                    ▼                      ▼
  app/providers/*       app/repositories/*      app/integrations/qdrant
  openai | bedrock |    SQLAlchemy async +      AsyncQdrantClient
  vertex | azure        PostgreSQL

  Cross-cutting (app/core): config · errors · logging · telemetry (Langfuse) · retry/timeouts · usage & cost
```

Rules:

- `api` only talks to `services`. It never imports an SDK.
- `services` depend on **ports** (Protocols in `app/providers/base.py`, `app/repositories/base.py`),
  not on concrete adapters. Concrete adapters are wired once in `app/api/dependencies.py`.
- Each provider package is the **only** place its SDK is imported. Removing a provider means
  deleting one folder and one registry entry.
- Provider-specific extras (Bedrock Guardrails / Knowledge Bases, Vertex RAG Engine, Azure AI
  Search / Foundry project operations, OpenAI built-in tools) live behind **separate, optional
  interfaces**, not on the common `ChatProvider`. See ADR-0001.

## 3. Core domain model (provider-neutral)

```python
class Message:          role: system|user|assistant|tool; parts: list[Part]
class Part:             TextPart | ImagePart | ToolCallPart | ToolResultPart
class ToolSpec:         name, description, parameters (JSON Schema from a Pydantic model)
class GenerationRequest: messages, model?, tools?, tool_choice?, temperature?, max_output_tokens?,
                         response_schema? (for structured output), metadata
class GenerationResult: message (assistant Message), finish_reason, usage: Usage, provider, model,
                         raw_id
class StreamEvent:      TextDelta | ToolCallDelta | UsageEvent | Done | Error
class Usage:            input_tokens, output_tokens, total_tokens, cached_tokens?
```

Each adapter converts these to and from its SDK format. That conversion is the main thing the
mocked SDK tests check.

## 4. Provider port

```python
class ChatProvider(Protocol):
    name: str
    def capabilities(self, model: str) -> CapabilitySet: ...
    async def generate(self, req: GenerationRequest) -> GenerationResult: ...
    def stream(self, req: GenerationRequest) -> AsyncIterator[StreamEvent]: ...
    async def generate_structured(self, req: GenerationRequest, schema: type[T]) -> StructuredResult[T]: ...

class EmbeddingProvider(Protocol):
    name: str
    dimension(model) -> int
    async def embed(self, texts: list[str], *, task: Literal["document","query"]) -> list[list[float]]: ...
```

`CapabilitySet` flags: `streaming, tool_calling, structured_output, image_input, audio_input,
embeddings, native_rag, builtin_tools`. A capability depends on **provider and model**: on Bedrock
or Vertex, tool use and structured output differ per model. So the effective set is the provider
baseline merged with per-model overrides from config. Services call
`require(capability)` before dispatch. A missing capability raises `CapabilityNotSupportedError`,
which the API returns as **422** with code `capability_not_supported`.

## 5. Provider adapters (SDK surfaces verified 2026-12-05 by installing and inspecting the packages)

| Provider | Package (version checked) | Client | Generate / stream | Structured output | Tools | Embeddings |
|---|---|---|---|---|---|---|
| OpenAI | `openai` 3.65.0 | `AsyncOpenAI` | `responses.create` (`stream=True`) | `responses.parse` (`text` format) | Responses function tools | `embeddings.create` |
| Bedrock | `boto3` 1.44.19 | `boto3.client("bedrock-runtime")` | `converse` / `converse_stream` | `outputConfig.textFormat.jsonSchema` (model-dependent) | `toolConfig` | `invoke_model` (embedding models) |
| Vertex | `google-genai` 3.7.0 | `genai.Client(vertexai=True, project, location)` → `client.aio.models` | `generate_content` / `generate_content_stream` | `response_mime_type` + `response_json_schema` | `FunctionDeclaration`, **`automatic_function_calling` disabled** | `embed_content` |
| Azure OpenAI | `openai` 3.65.0 + `azure-identity` 1.27.1 | `AsyncOpenAI(base_url=<resource>/openai/v1/, api_key=<Entra token provider>)` | `responses.create` | `responses.parse` | Responses function tools | `embeddings.create` |
| Azure Foundry project | `azure-ai-projects` 2.11.0 | `azure.ai.projects.aio.AIProjectClient(endpoint, credential)` | via `get_openai_client()` | — | — | — |

Notes:

- **boto3 is synchronous.** Bedrock calls run through `asyncio.to_thread`. The `converse_stream`
  event iterator is read in a worker thread and bridged to an async iterator through a queue.
  That avoids an extra `aioboto3` dependency (ADR-0006).
- **google-genai runs function calls automatically** when given Python callables. We pass only
  declarations and disable automatic calling, so the application executes every tool itself
  (ADR-0003).
- **Azure is split in two** (ADR-0005). `AzureOpenAIProvider` handles inference through the
  OpenAI-compatible endpoint. `FoundryProjectService` handles project operations
  (`deployments`, `connections`, `indexes`, `agents`) through `AIProjectClient`. Inference never
  depends on the Foundry SDK.
- Bedrock Guardrails go in as optional `guardrailConfig` on Converse, plus `apply_guardrail` for
  checks on input alone. Bedrock Knowledge Bases (`bedrock-agent-runtime.retrieve_and_generate`)
  and Vertex RAG Engine are **native RAG extensions**. They are optional and never replace the
  provider-independent RAG pipeline.

## 6. Conversations and state

The application stores conversation history in PostgreSQL in the neutral message format and
sends the full (trimmed) history on each turn. Server-side state such as OpenAI
`previous_response_id` or `conversation` is **not** used. That keeps provider switching mid-
conversation possible and the behavior consistent (ADR-0002).

Tables (initial): `conversations`, `messages` (JSONB parts), `documents`, `document_chunks`
(metadata only; vectors live in Qdrant), `usage_records`, `agent_runs`.

## 7. Tool calling

`ToolRegistry` maps name to (Pydantic args model, async handler, `sensitive: bool`). The
`ToolLoop` service:

1. Calls `generate` with tool specs.
2. For each returned tool call: validate the args with Pydantic. On failure, send a validation
   error back to the model as the tool result. Do not raise.
3. Run the handler with a timeout and add the `ToolResultPart`.
4. Repeat until there are no tool calls left or `MAX_TOOL_ITERATIONS` is reached (then raise a
   typed error).

Sample tools (`get_order_status`, `search_products`, `check_inventory`, `calculate_total`) use a
seeded Postgres catalog/inventory, so the tool results are real database reads.

## 8. RAG (provider-independent)

Upload → extract (txt/md/pdf via `pypdf`) → chunk (recursive character splitter with overlap,
written in-house, ~40 lines) → embed (the configured **embedding** provider, which can differ
from the chat provider) → upsert into Qdrant (`AsyncQdrantClient`, one collection per
embedding model + dimension) → query (`query_points`) → grounded prompt with numbered sources →
answer + `sources[]` (document id, chunk id, score, snippet).

## 9. Agent (LangGraph)

The inventory assistant is a `StateGraph` with these nodes: `classify_intent → retrieve_context →
plan_and_call_tools (ToolLoop) → analyze → recommend → [approval gate] → execute_action → respond`.
The approval gate uses LangGraph `interrupt()`. The run pauses, the API returns
`status: awaiting_approval` with the proposed action, and
`POST /api/v1/agent/runs/{id}/approval` resumes it with `Command(resume=...)`. State is saved
with `AsyncPostgresSaver` (`langgraph-checkpoint-postgres`). The graph nodes call our own
`ChatProvider`, **not** LangChain chat-model wrappers, so the agent works on all four providers.

## 10. Cross-cutting

- **Config:** `pydantic-settings` with nested settings per provider. Only the **active**
  providers' settings are validated as required (ADR-0007).
- **Errors:** `AppError` hierarchy mapped to a single error envelope
  `{"error": {"code", "message", "provider?", "request_id"}}`. Provider SDK exceptions are
  translated in each adapter to `ProviderAuthError` (502), `ProviderRateLimitError` (429 +
  `Retry-After`), `ProviderTimeoutError` (504), `ProviderBadRequestError` (400) and
  `ProviderUnavailableError` (503).
- **Resilience:** per-request timeout, `tenacity` retry with exponential backoff + jitter, applied
  only to retryable errors (rate limits, 5xx, timeouts). SDK built-in retries are turned off so
  retries don't stack.
- **Observability:** `structlog` JSON logs with request id. Optional Langfuse tracing (`langfuse`
  5.x, which is OpenTelemetry-based), a no-op when its keys are absent. Prompts and outputs are
  not logged by default.
- **Usage and cost:** normalized `Usage` saved per call. Cost comes from a configurable price table
  (`config/pricing.yaml`) that operators maintain. Prices are never hard-coded.
- **Rate limiting:** optional Redis-backed per-client limiter. Without Redis, rate limiting is
  off. Nothing else requires Redis.
- **Security:** no secrets in code. Cloud identity uses IAM, ADC and Entra
  (`DefaultAzureCredential`). Optional API-key auth for the service itself. Upload size and type
  limits.
