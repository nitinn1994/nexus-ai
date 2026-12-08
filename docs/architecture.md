# NexusAI — Architecture

Status: **Accepted.** Foundation, provider core, all four provider adapters, the generation API, conversations, tool calling and RAG implemented (Phases 1–9). Last updated 2026-12-08.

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
mocked SDK tests check. Implemented in `app/providers/types.py`. A few details: a `ToolCallPart`
keeps `raw_arguments` when the model emits arguments that are not a JSON object, so the tool loop
can report it back. A `ToolResultPart` carries the tool `name` because Vertex requires it. Stream
errors are *raised* from the iterator, not yielded as events. Tool calls are streamed as a single
complete `ToolCallEvent`, never as argument fragments. `ToolCallPart.provider_data` carries opaque values a
provider requires back on the next turn. Today that is only Gemini's thought signature
(base64, key `vertex.thought_signature`). It is plain JSON so it is stored with the conversation.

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

All adapters subclass `BaseChatProvider` / `BaseEmbeddingProvider` (`app/providers/base.py`).
The base class resolves the model, checks capabilities *before* any SDK call, and wraps every call
in the shared timeout + retry + error-translation policy (`app/providers/resilience.py`). Adapters
implement only `_generate`, `_generate_structured`, `_open_stream`, `_embed` and `_translate_error`.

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
| Azure OpenAI | `openai` 3.65.0 + `azure-identity` 1.27.1 | `AsyncOpenAI(base_url=<resource>/openai/v1/, api_key=<Entra token provider, scope https://ai.azure.com/.default>)` | `responses.create` | `responses.parse` | Responses function tools | `embeddings.create` |
| Azure Foundry project | `azure-ai-projects` 2.11.0 | `azure.ai.projects.aio.AIProjectClient(endpoint, credential)` | via `get_openai_client()` | — | — | — |

Notes:

- **boto3 is synchronous.** Bedrock calls run through `asyncio.to_thread`. The `converse_stream`
  EventStream is read one event per thread hop. That avoids an extra `aioboto3` dependency
  (ADR-0006).
- **Bedrock Converse differences the adapter makes explicit, not silent:**
  - There is no `tool_choice: "none"`, so it fails with `capability_not_supported`.
  - Image URLs are not accepted (only inline bytes or `s3://`), so an `http(s)` image URL fails
    with `capability_not_supported`. The server never fetches URLs, which avoids SSRF.
  - Tool results travel inside a user turn, and consecutive same-role turns are merged.
  - `toolResult.status` is not sent, because Bedrock documents it for some model families only.
    Errors are carried in the result text.
  - Converse does not echo the model id, so results report the requested model id.
  - `malformed_tool_use` / `malformed_model_output` raise `invalid_model_output`.
- **Bedrock embeddings:** two families are supported, chosen from the model id:
  - Titan Text Embeddings: one text per `invoke_model` call, up to 16 in parallel.
  - Cohere Embed: 96 texts per call, with `search_document` / `search_query` input types.
    Cohere responses carry no token count, so usage reads 0.

  Any other embedding model fails at startup.
- **openai 3.x uses `httpx2`** (a fork of `httpx`) as its HTTP client. Tests mock it with
  `httpx2.MockTransport`; `respx` does not work with it.
- **The OpenAI adapter uses only the Responses API** (ADR-0008). Chat Completions is reserved for a
  future adapter for OpenAI-compatible third-party servers.
- **google-genai runs function calls automatically** when given Python callables. We pass only
  declarations and disable automatic calling, so the application executes every tool itself
  (ADR-0003).
- **Vertex AI specifics:**
  - The SDK sends the streaming request lazily, on the first iteration. The adapter reads the
    first chunk while opening the stream, so connection, auth and rate-limit errors are retried
    like on the other providers.
  - Gemini may omit function-call ids. The adapter then makes up ids with a `vtx_` prefix and
    never sends those back.
  - Results for parallel tool calls are merged into one `user` turn, as Gemini requires, and
    tool errors use the documented `error` key.
  - Images are accepted as inline bytes or `gs://` URIs. An `http(s)` URL fails with
    `capability_not_supported`.
  - Thinking tokens are counted as output tokens, because they are billed as output.
  - Thought parts are dropped from the reply text.
  - ADC is loaded on the first request, so the app starts without Google credentials.
  - The SDK's own retries stay off (`retry_options` unset).
- **Azure is split in two** (ADR-0005).
  - `AzureOpenAIChatProvider` / `AzureOpenAIEmbeddingProvider` handle inference through the
    v1 OpenAI-compatible endpoint, reusing the OpenAI mapping. `model` is the deployment name,
    so `MODEL_CAPABILITY_OVERRIDES` patterns match deployment names.
  - `FoundryProjectService` handles read-only project operations (`deployments`,
    `connections`) through `AIProjectClient`. Inference never depends on the Foundry SDK.
  - Azure's `content_filter` 400 becomes `content_refused` (422).
- **HTTP stacks:**
  - openai and google-genai: `httpx2`. Vertex is pinned to it explicitly, because google-genai
    otherwise prefers aiohttp when it is installed.
  - boto3: urllib3.
  - azure-core async (Foundry, managed-identity token requests): aiohttp, from
    `azure-core[aio]`.
- Bedrock Guardrails go in as optional `guardrailConfig` on Converse, plus `apply_guardrail` for
  checks on input alone. Bedrock Knowledge Bases (`bedrock-agent-runtime.retrieve_and_generate`)
  and Vertex RAG Engine are **native RAG extensions**. They are optional and never replace the
  provider-independent RAG pipeline.

## 5a. Generation API (Phase 6)

- `app/api/routes/ai.py`: `/api/v1/ai/generate`, `/stream` (SSE), `/structured` and `/schemas`.
  `app/api/routes/providers.py`: `/api/v1/providers`, `/capabilities` and `/azure/deployments`.
  The routes depend only on `GenerationService` (`app/services/generation.py`).
- **Provider and model selection:** `provider` must be enabled. `model` must be the provider's
  default or match an `ALLOWED_MODELS` glob, so clients cannot pick arbitrary (possibly
  expensive) models. Anything else is 400 `invalid_request`.
- **Streaming:** the route reads the first event *before* returning the
  `EventSourceResponse`, so validation, capability, auth and rate-limit errors are normal JSON
  responses with the right status. After that, failures are sent as `event: error` with the
  standard body. Unexpected exceptions become a generic `internal_error`. Events are `delta`
  `{text}` and `done` `{provider, model, finish_reason, usage, response_id}`.
- **Structured output:** uses named server-side schemas (ADR-0009).
- **Usage logging:** one `generation` log line per call (operation, provider, model, tokens,
  latency). Prompts and outputs are never logged. Persisting usage and cost comes in Phase 11.

## 6. Conversations and state

The application stores conversation history in PostgreSQL in the neutral message format and
sends the full (trimmed) history on each turn. Server-side state such as OpenAI
`previous_response_id` or `conversation` is **not** used. That keeps provider switching mid-
conversation possible and the behavior consistent (ADR-0002).

Tables (initial plan): `conversations`, `messages` (JSONB parts), `documents`, `document_chunks`
(metadata only; vectors live in Qdrant), `usage_records`, `agent_runs`. Phase 9 built
`documents` only: chunk text and position are kept in the Qdrant payload, so a separate
`document_chunks` table would only duplicate it (see §8).

Implemented in Phase 7 (details and trade-offs in ADR-0002):

- **Layers:** `app/api/routes/chat.py` → `ChatService` (`app/services/chat.py`) →
  `ConversationRepository` port (`app/repositories/conversations.py`) →
  `SqlConversationRepository` (SQLAlchemy 2.1 async, psycopg 3). Schema changes go through
  Alembic (`app/db/migrations`), applied with `python -m app.db.migrate` (the compose `migrate`
  service runs it before the API starts).
- **Endpoints:**

  | Method and path | What it does |
  |---|---|
  | `POST /api/v1/chat` | Start a conversation with its first message: 201 with the reply, or SSE with `stream: true` |
  | `POST /api/v1/chat/{id}/messages` | Next turn: 200 with the reply, or SSE |
  | `GET /api/v1/chat/{id}` | Conversation and its latest messages (`limit`, `before` paging) |
  | `DELETE /api/v1/chat/{id}` | Delete it and its messages (204) |

- **A turn:** resolve provider and model (the conversation's defaults, or this turn's
  override, subject to `ALLOWED_MODELS`) → load and trim history → call the provider → store
  the user message and reply in one transaction. Nothing is stored if the provider fails or a
  stream is interrupted.
- **Streaming:** `delta` events, then `done` `{conversation_id, message_id, seq, provider,
  model, finish_reason, usage, response_id}` once the reply is stored. The conversation id is
  also in the `X-Conversation-Id` header. The SSE plumbing is shared with `/ai/stream`
  (`app/api/sse.py`).
- **Availability:** without `DATABASE_URL` the chat endpoints return 503
  `feature_not_configured`, and the rest of the API works. The engine connects lazily, so the
  app starts even if PostgreSQL is down; database outages return 503 `database_unavailable`, and
  a database without the schema returns 503 with a hint in the server log.
- **Not yet:** ownership of conversations (they are addressed by unguessable UUIDs until API-key
  auth arrives in Phase 11, which is also when listing conversations becomes safe), and
  summarizing trimmed history.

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

Implemented in Phase 8 (details and trade-offs in ADR-0003):

- **Code:** `app/tools/registry.py` (`Tool`, `ToolRegistry`, `ToolError`, portable schemas),
  `app/tools/loop.py` (`ToolLoop.run` / `.stream`), `app/tools/catalog_tools.py` (the four
  read-only sample tools), `app/repositories/catalog.py` + `sql_catalog.py`, migration `0002`
  (products, inventory, orders, order_items) and `python -m app.db.seed` (fictional data,
  idempotent).
- **Chat:** every turn runs through the loop. `tools` (names) and `tool_choice` are per request.
  All assistant and tool messages of a turn are stored together, after the turn completes. The
  JSON response adds `tool_calls` (id, name, arguments, is_error, result, duration), `model_calls`
  and `usage` summed over the turn. The stream adds `tool_call` and `tool_result` events.
- **`GET /api/v1/tools`:** names, descriptions, argument schemas and the `sensitive` flag. Empty
  without a database, because the sample tools read the catalog.
- **Provider differences** in replaying tool history are handled by the adapters (see
  `provider-comparison.md`).
- **Order lookup is not scoped to a customer.** Acceptable for the fictional demo data only.

## 8. RAG (provider-independent)

Upload → extract (txt/md/pdf via `pypdf`) → chunk (recursive character splitter with overlap,
written in-house, ~40 lines) → embed (the configured **embedding** provider, which can differ
from the chat provider) → upsert into Qdrant (`AsyncQdrantClient`, one collection per
embedding model + dimension) → query (`query_points`) → grounded prompt with numbered sources →
answer + `sources[]` (document id, chunk id, score, snippet).

Implemented in Phase 9 (ADR-0004):

- **Code:** `app/rag/extraction.py` (txt/md/pdf, text layer only), `app/rag/chunking.py`,
  `app/rag/prompt.py`, the `VectorStore` port (`app/rag/vector_store.py`) and its Qdrant
  implementation (`app/integrations/qdrant.py`), `DocumentRepository` + `SqlDocumentRepository`
  (migration `0003`), `RagService` (`app/services/rag.py`), routes `app/api/routes/documents.py`
  and `app/api/routes/rag.py`.
- **Endpoints:**

  | Method and path | What it does |
  |---|---|
  | `POST /api/v1/documents/upload` | Multipart `file`: index it (201), or return the existing document if this file is already indexed with the current embedding model (200) |
  | `GET /api/v1/documents` | Documents, newest first (`limit`, `offset`); `searchable` is false for documents indexed with another embedding model |
  | `GET /api/v1/documents/{id}`, `DELETE /api/v1/documents/{id}` | One document; delete it and its chunks (204) |
  | `POST /api/v1/rag/query` | Answer with numbered citations and `sources[]`; SSE with `stream: true` (`sources`, `delta`, `done`) |

- **Storage:** PostgreSQL `documents` is the source of truth (file metadata, sha256, embedding
  provider and model, collection). Qdrant holds the vectors and, in each point's payload, the
  chunk text, chunk index, page and document id. Collections are named
  `<prefix>_<provider>_<model slug>_<hash>_<dimension>`, created on first use with cosine
  distance and a keyword index on `document_id`. Point ids derive from (document id, chunk
  index), so a retried upsert overwrites.
- **Consistency without a distributed transaction:** an upload writes the chunks first and the
  document record last; if the record cannot be written, the chunks are deleted (best effort).
  Search drops hits whose document has no record, so leftovers are never shown. Delete removes
  the chunks first, then the record, so a failure is fixed by retrying. A unique constraint on
  (sha256, embedding provider, embedding model) resolves concurrent identical uploads to one
  document; the losers remove their chunks.
- **Chunking:** recursive character splitter (paragraph, line, sentence, word, character) with
  whole-piece overlap; PDF pages are chunked separately so each chunk has one page number.
- **Answering:** the provider and model are validated (allowlist) before anything is embedded.
  The question is embedded with `input_type="query"` (documents with `"document"`; this matters
  for Cohere and Vertex). With no hit (or none above `RAG_MIN_SCORE`) the model is **not
  called**: `grounded` is false and the answer is a fixed message. Document text goes into
  `<source>` elements and the system prompt tells the model to treat it as data, which reduces
  but cannot prevent prompt injection from uploaded files.
- **Limits:** upload size, PDF pages and chunks per document (which bounds the embedding cost of
  one upload). Indexing runs inside the request; there is no background queue.
- **Availability:** without `QDRANT_URL`, `EMBEDDING_PROVIDER` or `DATABASE_URL` these endpoints
  return 503 `feature_not_configured` naming what is missing. Qdrant outages return 503
  `vector_store_unavailable`. The Qdrant client skips its startup version check, so the API
  starts while Qdrant is down.
- **Not built:** the native RAG extensions (Bedrock Knowledge Bases, Vertex RAG Engine, Azure AI
  Search). They are optional in ADR-0004, each needs a pre-provisioned cloud resource and live
  credentials to verify, and none is needed for the provider-independent pipeline. OCR for
  scanned PDFs, Word/HTML files, and hybrid (keyword + vector) search are also not built.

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
