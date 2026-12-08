# NexusAI — Implementation Plan

Status: **Approved; Phases 1–9 complete.** Last updated 2026-12-08.

## 1. Repository assessment

| Item | Finding |
|---|---|
| Existing code | None. The directory was empty, so this is a new project. |
| Version control | Not a git repo before this session. `git init` run (branch `main`), nothing committed yet. |
| Tooling on host | Python 3.12.3, `uv`, Docker. |
| Docs | None existed. This plan, `architecture.md`, `provider-comparison.md` and ADRs 0001–0007 are new. |
| Compatibility risks | Several SDKs are on new major versions (`openai` 3.x, `google-genai` 3.x, `azure-ai-projects` 2.x, `langfuse` 5.x). Every API used is checked against the installed package (done for the planning surface, see `architecture.md` §5) and its official docs during each phase. `langgraph-checkpoint-postgres` needs **psycopg 3**, so the app uses psycopg 3 for SQLAlchemy too and keeps one Postgres driver. |
| Credentials | Unknown which cloud accounts are available. All adapters get mocked SDK tests. Live tests are opt-in (`pytest -m live`) and skipped without credentials. |

## 2. Technology and dependency decisions

Runtime (all versions current on PyPI as of 2026-12-05; pinned with lower bounds in `pyproject.toml`, locked by `uv.lock`):

| Concern | Choice | Why |
|---|---|---|
| Web | `fastapi`, `uvicorn` | Required. FastAPI has native SSE (`fastapi.sse.EventSourceResponse`), so no `sse-starlette` needed. |
| Validation/config | `pydantic`, `pydantic-settings` | Required. |
| OpenAI + Azure OpenAI inference | `openai` | One SDK for both. Azure uses the OpenAI-compatible v1 endpoint with an Entra token provider (`api_key` accepts an async callable in 3.x). |
| Bedrock | `boto3` | Official. Sync, wrapped with `asyncio.to_thread` (ADR-0006). |
| Vertex | `google-genai` | Official, replaces deprecated `vertexai.generative_models`. |
| Azure identity / Foundry | `azure-identity`, `azure-ai-projects` | Entra auth. Foundry project operations only. |
| Azure AI Search | `azure-search-documents` | **Optional extra** (`[azure-search]`), added only in the RAG phase if we build that extension. |
| DB | `sqlalchemy[asyncio]`, `psycopg[binary]`, `alembic` | One driver shared with the LangGraph checkpointer. |
| Vectors | `qdrant-client` | Required. Uses `AsyncQdrantClient.query_points`. |
| Agent | `langgraph`, `langgraph-checkpoint-postgres` | Required. Brings `langchain-core` transitively. **No** `langchain-openai` / provider wrappers (ADR-0001). |
| Docs extraction | `pypdf`, `python-multipart` | Minimal. Chunker written in-house. |
| Resilience | `tenacity` | Retry with backoff + jitter. |
| Logging | `structlog` | JSON logs, context vars for request id. |
| Observability | `langfuse` | Optional, no-op without keys. |
| Rate limit | `redis` | Optional. |

Dev: `pytest`, `pytest-asyncio`, `httpx2.MockTransport` (mocks OpenAI/Azure HTTP; see Phase 2 log),
a botocore `before-send` fake transport (no `moto`), `ruff`, `mypy`.

**Not adding:** LangChain provider packages, `aioboto3`, `sse-starlette`, `moto`, a separate
task queue. Each was considered and isn't needed yet.

## 3. Phases

Each phase ends with: tests run (real output reported), docs updated, a summary of the changes,
one commit, and **a stop for your approval**.

| # | Phase | Delivers | Done when |
|---|---|---|---|
| 1 ✅ | **Foundation** | `pyproject.toml` (uv), `app/main.py`, settings, error envelope, structlog, `/health`, Dockerfile, docker-compose (Postgres, Qdrant, Redis), CI (ruff + mypy + pytest), `.env.example` | App boots; `/health` 200; CI config valid; unit tests pass |
| 2 ✅ | **Provider core + OpenAI** | `base.py` (ports, domain model), `capabilities.py`, `registry.py`, error translation, retry/timeout policy, OpenAI adapter: generate, stream, structured, tools, embeddings | Mocked (`httpx2.MockTransport`) tests for request building, normalization, streaming, error mapping |
| 3 | **Bedrock** | Converse / ConverseStream, tool config, `outputConfig` structured output, Guardrails option, Titan/Cohere embeddings via `invoke_model`, thread bridge | botocore-level fake transport (see Phase 3 log) incl. stream events and `ThrottlingException` → 429 |
| 4 | **Vertex AI** | google-genai adapter, ADC, streaming, function declarations (auto-calling off), JSON schema output, image input, `embed_content` | Mocked-client tests |
| 5 | **Azure** | `AzureOpenAIProvider` (Entra or key), `FoundryProjectService` (list deployments/connections) | `httpx2.MockTransport` tests (see Phase 5 log); Foundry client mocked |
| 6 | **Generation API** | `/ai/generate`, `/ai/stream` (SSE), `/ai/structured`, `/providers`, `/providers/capabilities`; per-request provider/model override (whitelisted) | API tests via `httpx.AsyncClient` + fake provider; capability contract tests run against **all four** adapters |
| 7 ✅ | **Conversations** | Postgres models + Alembic, repositories, `/chat`, `/chat/{id}/messages` (JSON + SSE), history trimming | Repository tests on a real Postgres (docker) marked `integration` |
| 8 ✅ | **Tool calling** | `ToolRegistry`, `ToolLoop`, 4 sample tools on a seeded catalog, chat integration | Loop tests: valid args, invalid args fed back, iteration cap, tool timeout |
| 9 ✅ | **RAG** | Upload, extraction, chunking, embeddings, Qdrant store, `/documents/upload`, `/rag/query` with sources; optional native-RAG extensions behind flags | Chunker unit tests; Qdrant integration test; grounded answer includes sources |
| 10 | **Agent** | LangGraph inventory assistant with `interrupt()` approval, Postgres checkpointer, `/agent/runs` endpoints | Graph tests with fake provider: approve path, reject path, resume after restart |
| 11 | **Production hardening** | Usage + cost tracking, Langfuse tracing, Redis rate limit, API-key auth, upload limits, `docs/api-reference.md`, `docs/testing.md`, provider setup guides | Full test suite green; `docker compose up` smoke test |

Phases 3–5 depend only on phase 2 and could run in any order. I'd keep the order above.

## 4. Testing strategy

- `tests/unit`: pure logic (chunker, config, capability resolution, tool loop with fakes).
- `tests/contract`: one parametrized suite that every `ChatProvider` adapter must pass with its
  SDK mocked. It checks normalization, streaming event order, tool-call round trip, structured
  output, unsupported-capability errors, and auth/rate-limit error mapping.
- `tests/integration`: need `docker compose` services (Postgres, Qdrant). Marked `integration`.
  Unit tests use qdrant-client's in-process local mode instead of a Qdrant server.
- `tests/live`: real cloud calls, marked `live`, skipped unless `NEXUS_LIVE_TESTS=1` **and** that
  provider's credentials are present. They cost money. Never run in CI by default.

## 5. What needs live credentials (cannot be verified with mocks alone)

Real model behavior per provider. Bedrock model access grants per region. Vertex ADC/project
setup. Azure Entra role assignments (`Cognitive Services OpenAI User`, Foundry project
roles). Guardrail and Knowledge Base IDs. These get documented setup guides, with live tests
you can run yourself.

## 6. Out of scope for now

Frontend UI, multi-tenant auth/RBAC, deploying cloud infrastructure (no billable resources will be
created), fine-tuning, audio input beyond capability flags.

## 7. Phase log

### Phase 1: Foundation (2026-12-05)
- Done: config (ADR-0007), error hierarchy + envelope, structlog JSON logging, pure-ASGI request-id/access-log middleware (safe for SSE), `/health`, Dockerfile (multi-stage, non-root, healthcheck), docker-compose, GitHub Actions CI, `.env.example`, README, `docs/testing.md`.
- Verified: 19 tests pass; ruff and mypy (strict) clean; `docker compose config` valid; real uvicorn process serves `/health` and the 404 envelope with JSON logs.
- **Not verified:** `docker build` / `docker compose up`. No Docker daemon was running on the dev machine. The CI `docker` job builds the image on each push.
- Changed from plan: the Langfuse compose profile moved to Phase 11. Self-hosted Langfuse (v3+) needs ClickHouse, object storage and a worker, which is too heavy for the default stack; Langfuse Cloud or its own compose file is the likely route.
- Deviation note: unhandled exceptions are handled in the request middleware rather than a FastAPI `Exception` handler, so 500 responses still carry the request id.

### Phase 2: Provider core + OpenAI (2026-12-05)
- Done: neutral domain model (`app/providers/types.py`), ports and the shared adapter base (`base.py`), capabilities with per-model glob overrides (`capabilities.py`, `MODEL_CAPABILITY_OVERRIDES`), timeout/retry/error translation (`resilience.py`), lazy provider registry wired into app startup/shutdown (`registry.py`), OpenAI adapter (`providers/openai/`: Responses API generate/stream/parse, function tools, embeddings), ChatProvider contract suite + OpenAI harness, opt-in live tests.
- Verified: 75 tests pass (12 contract, 23 OpenAI adapter, 21 core provider, 19 Phase 1); ruff and strict mypy clean.
- **Not verified:** real OpenAI calls. `tests/live/test_openai_live.py` exists, but no API key was available. Run: `NEXUS_LIVE_TESTS=1 uv run pytest -m live`.
- Discovery: `openai` 3.x uses **`httpx2`**, not `httpx`, so `respx` cannot mock it. The tests inject `httpx2.MockTransport` through the SDK's public `http_client` parameter instead. `respx` was removed (one dependency fewer).
- Decisions: Responses API only (ADR-0008). Tool schemas are sent `strict: false` because the app validates arguments itself (Phase 8). Structured output uses `responses.parse` (strict JSON schema). Structured generation rejects tools (run the tool loop first). Only *opening* a stream is retried; a failure mid-stream is final. `insufficient_quota` 429s map to a non-retryable `provider_quota_exceeded`, unlike transient rate limits.
- Bug caught by tests and fixed: errors raised by adapter mapping code (e.g. a mid-stream `error` event) were missing the provider name.

### Phase 3: Amazon Bedrock (2026-12-06)
- Done: `app/providers/bedrock/`:
  - Converse `generate`, `stream` and structured output (`outputConfig.textFormat.json_schema`)
  - `toolConfig` with tool choice auto / any / tool
  - optional Guardrails (`guardrailConfig`)
  - Titan and Cohere embeddings via `invoke_model`
  - botocore error mapping, including errors raised inside the stream
  - the registry entry
  - `BedrockHarness` in the contract suite
  - 44 Bedrock unit tests
  - opt-in live tests
- Verified: 131 tests pass (24 contract, of which 12 are Bedrock). ruff and strict mypy are clean. A
  deliberate break in the mapping code made the wire-format tests fail, which confirms they check
  real behaviour.
- **Not verified:** real Bedrock calls. No `AWS_REGION` / `AWS_BEDROCK_MODEL_ID` / credentials
  were available. Also unverified:
  - which models accept `outputConfig` structured output and `toolChoice`
  - the exact Cohere Embed response shape on Bedrock (both documented shapes are handled)

  Run `NEXUS_LIVE_TESTS=1 uv run pytest -m live tests/live/test_bedrock_live.py`.
- Testing approach changed from plan: `botocore.stub.Stubber` cannot stub `converse_stream`
  (it rejects anything that isn't an EventStream). `tests/fakes/bedrock_server.py` instead hooks
  botocore's `before-send` event. Requests go through the real serializer and responses through
  the real parser, including binary event-stream frames.
- Changed from ADR-0006 proposal: the stream is read one event per `to_thread` hop instead of
  through a worker thread and queue. It is simpler and needs no cancellation handshake; ADR-0006 is
  updated.
- Discovery: botocore resolves credentials when the client is created. Without credentials, that
  includes a probe of the EC2 metadata endpoint (about 2 s per client), so the test fixture now
  disables IMDS and points the AWS config files at nothing. Tests stay hermetic and fast.
- Refactor: JSON tool-argument parsing moved to `ToolCallPart.from_json` (shared by all
  adapters; the Bedrock package must not import the OpenAI SDK).
- New dependency: `boto3` (botocore ships no type hints; mypy ignores its imports rather than
  adding `boto3-stubs`).

### Phase 4: Google Vertex AI (2026-12-07)
- Done: `app/providers/vertex/`:
  - `google-genai` in Vertex mode: `generate_content`, `generate_content_stream`
  - structured output (`response_mime_type` + `response_json_schema`)
  - function declarations with `tool_config` modes (AUTO / ANY / NONE / allowed names) and
    automatic function calling explicitly disabled
  - embeddings via `embed_content` with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`
  - error mapping for API, google-auth and httpx2 errors
  - the registry entry
  - `VertexHarness` in the contract suite
  - 45 Vertex unit tests
  - opt-in live tests, including a full tool round trip
- Verified: 192 tests pass (39 contract across three providers). ruff and strict mypy are clean.
- **Not verified:** real Vertex calls. No project or ADC was available. Also unverified:
  - whether a given Gemini model accepts every feature
  - batch limits for `gemini-embedding-*` models on Vertex (the adapter sends up to 32 texts
    per request; the SDK routes Gemini embedding models to `batchEmbedContents`)

  Run `NEXUS_LIVE_TESTS=1 uv run pytest -m live tests/live/test_vertex_live.py`.
- Bug caught by tests and fixed: the SDK sends the streaming request lazily, so a rate limit on
  opening a Vertex stream escaped the retry policy. The adapter now reads the first chunk
  while opening. A new contract test, "stream opening is retried", now applies to every
  provider.
- Domain-model change: `ToolCallPart.provider_data` (opaque JSON round-trip values).
  Gemini 3 thinking models reject tool-call history without the thought signature
  (`MISSING_THOUGHT_SIGNATURE`), so it must be stored with the conversation and sent back.
- Dependency note: `google-genai` 3.7 requires `tenacity<9.2`, so the project pin was relaxed
  from `>=9.2.1` to `>=9.1,<10` (now 9.1.4). The backoff in `resilience.py` was rebuilt from
  `wait_exponential` + `wait_random`, which behave the same on all 9.x versions. A unit test
  covers its bounds.
- New dependency: `google-genai` (pulls in `google-auth`; it uses the `httpx2` already present).
- Tests: the fixture now also clears `GOOGLE_*` / `GEMINI_*` env vars, so a developer's
  `GOOGLE_API_KEY` or ADC path cannot leak into tests.

### Phase 5: Azure (2026-12-07)
- Done:
  - `app/providers/azure/provider.py`: Azure OpenAI chat and embeddings on the v1 endpoint, with
    the OpenAI mapping reused. Auth is Entra ID through `azure.identity.aio` (default) or an
    API key. Azure's `content_filter` 400 maps to `content_refused`. Each provider closes its
    own credential.
  - `app/providers/azure/foundry.py`: `FoundryProjectService` (list deployments and
    connections, with error mapping); optional.
  - The registry entry. `AzureHarness` in the contract suite. 19 Azure unit tests. Opt-in live
    tests, including Foundry.
- Verified: 224 tests pass (52 contract: 13 per provider × 4). ruff and strict mypy are clean.
- **Not verified:** real Azure calls. No resource, deployment or Entra sign-in was available.
  Foundry operations are mocked at the client-operation level, using the SDK's real model
  classes. Their HTTP layer is not exercised. Run
  `NEXUS_LIVE_TESTS=1 uv run pytest -m live tests/live/test_azure_live.py`.
- Verified against Microsoft docs (v1 API lifecycle and Responses how-to): the base URL format,
  no `api-version`, the token provider passed as `api_key`, the scope `https://ai.azure.com/.default`,
  `model` = deployment name, and the `content_filter` error code. The docs do not mention
  embeddings on v1 explicitly. They are served by the same OpenAI-compatible surface, which is
  unverified live.
- Changed from ADR-0005 proposal: the token scope is `https://ai.azure.com/.default`, as Microsoft
  documents for v1, instead of `cognitiveservices.azure.com`. It can be overridden with
  `AZURE_OPENAI_TOKEN_SCOPE`.
- Found by tests and fixed:
  1. azure-core's async clients need aiohttp, so `AIProjectClient` could not be built, and
     managed-identity Entra auth would have failed in production. Fixed by adding
     `azure-core[aio]`.
  2. With aiohttp installed, google-genai silently switches Vertex to aiohttp. The Vertex client
     is now pinned to httpx2 (`async_client_args={"transport": httpx2.AsyncHTTPTransport()}`),
     and a test guards it.
  3. Foundry connection types are an enum, so the value (e.g. `CognitiveSearch`) is now reported.
- Type change: adapter error translators may now return any `AppError` (previously only
  `ProviderError`), so a provider refusal can become `content_refused`. Only retryable
  `ProviderError`s are retried.
- Not wired yet: `FoundryProjectService` has no route. Phase 6 exposes it (e.g. under
  `/providers`).
- New dependencies: `azure-identity`, `azure-ai-projects`, `azure-core[aio]` (aiohttp).

### Phase 6: Generation API (2026-12-07)
- Done:
  - `POST /api/v1/ai/generate`, `/stream` (SSE), `/structured`; `GET /api/v1/ai/schemas`
  - `GET /api/v1/providers`, `/providers/capabilities` (optionally per provider and model),
    `/providers/azure/deployments` (Foundry)
  - `GenerationService` (provider and model resolution, `ALLOWED_MODELS`, usage logging)
  - Request models: `prompt` or `messages`, with text and image parts and size limits;
    `extra="forbid"`.
  - Foundry service lifecycle in the app.
- Verified:
  - 284 tests pass:
    - 28 route tests on a scripted provider
    - 32 API contract tests that run the HTTP endpoints against **all four real adapters**
      through their SDK fakes
  - ruff and strict mypy are clean.
  - Smoke test on a real uvicorn process against a local stand-in for the OpenAI HTTP API:
    generate, the SSE wire format through the middleware, error envelope, capabilities, and
    usage log lines without content.
- Decisions:
  - Structured output uses named server-side schemas (ADR-0009). There are three sample
    schemas: `sentiment_analysis`, `product_extraction`, `ticket_triage`.
  - Model override is deny-by-default through `ALLOWED_MODELS`.
  - Stream errors before the first event are JSON responses; after it, `event: error`.
- Found while building: FastAPI 0.165 treats `response_class=EventSourceResponse` as "the
  endpoint is a generator". The stream route returns the response object itself, so it can
  read the first event first.
- Not in scope here: tool calling over HTTP (Phase 8, with conversations), API-key auth and
  rate limiting (Phase 11), and persisted usage and cost (Phase 11).

### Phase 7: Conversations (2026-12-07)
- Done:
  - PostgreSQL storage: SQLAlchemy 2.1 async models, the `ConversationRepository` port and its
    SQL implementation, Alembic migration `0001`, and `python -m app.db.migrate`
  - `ChatService`: provider and model resolution per conversation and per turn, history
    trimming at turn boundaries, write-only-on-success
  - `POST /api/v1/chat`, `POST /api/v1/chat/{id}/messages` (JSON or SSE), `GET` with paging,
    `DELETE`
  - Shared SSE module for `/ai/stream` and chat
  - docker compose `migrate` service; CI `integration` job with a PostgreSQL service container
  - Inline images in requests are now capped at 5 MiB (7,000,000 base64 characters); they had no
    limit before.
- Verified:
  - 344 tests pass without a database, and the 15 PostgreSQL integration tests pass against a
    real PostgreSQL **16.2** server. Docker was unavailable, so the server came from the
    `pgserver` wheel's bundled binaries in a scratch environment (not a project dependency).
    Compose and CI use PostgreSQL 17, which I could not run here.
  - The same repository contract suite runs on the in-memory fake and on PostgreSQL.
  - The migration matches the ORM models (Alembic autogenerate comparison), and downgrades and
    upgrades cleanly. It was also run from the built wheel installed in a clean venv, which is
    how the Docker image runs it.
  - A multi-turn chat contract test runs against all four real adapters through their SDK fakes:
    the stored history is sent back in each provider's own format.
  - ruff and strict mypy are clean.
- Not verified: `docker compose up` and the image build (no Docker daemon here).
- New dependencies: `sqlalchemy[asyncio]`, `psycopg[binary]`, `alembic`.

### Phase 8: Tool calling (2026-12-07)
- Done:
  - `ToolRegistry`, `ToolLoop` (JSON and streaming), four read-only sample tools over a demo
    catalog (migration `0002`, `python -m app.db.seed`, run by the compose `migrate` service)
  - Chat integration: per-request `tools` / `tool_choice`, the whole tool exchange stored with the
    turn, tool traces in responses, `tool_call` / `tool_result` stream events, `GET /api/v1/tools`
  - Bedrock adapter: tool history is sent as text when a request declares no tools (Converse
    rejects tool blocks without `toolConfig`). Found while testing follow-up turns.
  - New settings: `TOOL_MAX_ITERATIONS`, `TOOL_TIMEOUT_SECONDS`, `TOOL_MAX_RESULT_CHARS`
- Verified:
  - 405 tests pass without a database, and 24 PostgreSQL integration tests pass on PostgreSQL
    16.2 (same scratch server as Phase 7), including the catalog contract on seeded data and a
    chat turn running tools against the real catalog.
  - Loop tests: valid arguments, invalid arguments fed back and corrected, non-object arguments,
    unknown tool, expected and unexpected handler errors (no leak), sensitive tool refused,
    timeout, concurrent parallel calls, per-response call cap, truncation, iteration limit,
    forced choice only on the first call, stream event order, summed usage.
  - API contract: a tool round trip (JSON and SSE) on all four real adapters through their SDK
    fakes, then a follow-up turn replaying the exchange from storage. The Gemini thought
    signature is sent back on later model calls and turns, and never returned by the API.
  - ruff and strict mypy are clean.
  - Smoke test on a real uvicorn process with a migrated and seeded PostgreSQL and a local
    stand-in for the OpenAI API that requests `check_inventory`: JSON and SSE turns return the
    real stock (17) after 2 model calls, with `tool_call`, `tool_result`, `delta`, `done` events.
- Not verified (needs credentials): real models choosing and calling the tools, and each
  provider accepting tool history in a request without tool declarations. The opt-in live test
  `test_tool_loop_then_follow_up_without_tools` checks both on each provider.
- No new dependencies.

### Phase 9: RAG (2026-12-08)
- Done:
  - Extraction (txt, md, pdf text layer via `pypdf`), recursive chunker with overlap and page
    numbers, grounded prompt with numbered `<source>` elements
  - `VectorStore` port and `QdrantVectorStore` (`AsyncQdrantClient`): one collection per
    embedding model and dimension, deterministic point ids, document filter, score cut-off,
    errors translated to 503 `vector_store_unavailable`
  - PostgreSQL `documents` table (migration `0003`) and `DocumentRepository`, with duplicate
    detection per (file hash, embedding model)
  - `RagService`: ingest, list, get, delete, retrieve, answer and stream
  - `POST /api/v1/documents/upload`, `GET /api/v1/documents`, `GET`/`DELETE
    /api/v1/documents/{id}`, `POST /api/v1/rag/query` (JSON or SSE: `sources`, `delta`, `done`)
  - New settings: `QDRANT_TIMEOUT_SECONDS`, `RAG_*` (see `.env.example`); CI `integration` job
    gains a Qdrant service container
- Changed from plan:
  - No `document_chunks` table: chunk text lives in the Qdrant payload (ADR-0004 notes).
  - The native RAG extensions (Bedrock Knowledge Bases, Vertex RAG Engine, Azure AI Search) are
    **not built**. They were optional and each needs a provisioned cloud resource to verify.
- Verified:
  - 488 tests pass without a database or Qdrant server. RAG unit and API tests run the real
    `QdrantVectorStore` against qdrant-client's in-process local mode.
  - 32 PostgreSQL integration tests pass on PostgreSQL 16.2 (scratch server as before),
    including the document repository contract, RAG end to end, and 4 concurrent identical
    uploads resolving to one document (a mutation check confirmed the test exercises the
    race path).
  - Smoke test on a real uvicorn process: migrated PostgreSQL, the real OpenAI adapter against a
    local stand-in for the Responses and Embeddings API, multipart uploads of a Markdown file and
    a PDF, duplicate (200), unsupported type (415), list, JSON and SSE queries with sources and
    page numbers, the exact prompt sent upstream, delete, and a database outage (503) and
    recovery. Qdrant ran in local mode inside the app process for this test.
  - ruff and strict mypy are clean.
- Not verified:
  - A real Qdrant server: the contract suite `tests/integration/test_qdrant_server.py` is
    written but was skipped (no Docker here, and downloading a Qdrant binary was not done). CI
    runs it against `qdrant/qdrant:v1.20.3`.
  - Real embedding and chat models (opt-in live test `tests/live/test_rag_live.py`).
  - `docker compose up` and the image build.
- New dependencies: `qdrant-client`, `pypdf`, `python-multipart` (all in the original plan).

