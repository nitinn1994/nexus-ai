# NexusAI — Implementation Plan

Status: **Approved; Phase 1 complete.** Last updated 2026-12-05.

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

Dev: `pytest`, `pytest-asyncio`, `respx` (mocks OpenAI/Azure HTTP, since the SDK uses httpx),
`botocore.stub.Stubber` (built into botocore, so no `moto`), `ruff`, `mypy`.

**Not adding:** LangChain provider packages, `aioboto3`, `sse-starlette`, `moto`, a separate
task queue. Each was considered and isn't needed yet.

## 3. Phases

Each phase ends with: tests run (real output reported), docs updated, a summary of the changes,
one commit, and **a stop for your approval**.

| # | Phase | Delivers | Done when |
|---|---|---|---|
| 1 ✅ | **Foundation** | `pyproject.toml` (uv), `app/main.py`, settings, error envelope, structlog, `/health`, Dockerfile, docker-compose (Postgres, Qdrant, Redis), CI (ruff + mypy + pytest), `.env.example` | App boots; `/health` 200; CI config valid; unit tests pass |
| 2 | **Provider core + OpenAI** | `base.py` (ports, domain model), `capabilities.py`, `registry.py`, error translation, retry/timeout policy, OpenAI adapter: generate, stream, structured, tools, embeddings | Mocked (`respx`) tests for request building, normalization, streaming, error mapping |
| 3 | **Bedrock** | Converse / ConverseStream, tool config, `outputConfig` structured output, Guardrails option, Titan/Cohere embeddings via `invoke_model`, thread bridge | `Stubber` tests incl. stream events and `ThrottlingException` → 429 |
| 4 | **Vertex AI** | google-genai adapter, ADC, streaming, function declarations (auto-calling off), JSON schema output, image input, `embed_content` | Mocked-client tests |
| 5 | **Azure** | `AzureOpenAIProvider` (Entra or key), `FoundryProjectService` (list deployments/connections) | `respx` tests; Foundry client mocked |
| 6 | **Generation API** | `/ai/generate`, `/ai/stream` (SSE), `/ai/structured`, `/providers`, `/providers/capabilities`; per-request provider/model override (whitelisted) | API tests via `httpx.AsyncClient` + fake provider; capability contract tests run against **all four** adapters |
| 7 | **Conversations** | Postgres models + Alembic, repositories, `/chat`, `/chat/{id}/messages` (JSON + SSE), history trimming | Repository tests on a real Postgres (docker) marked `integration` |
| 8 | **Tool calling** | `ToolRegistry`, `ToolLoop`, 4 sample tools on a seeded catalog, chat integration | Loop tests: valid args, invalid args fed back, iteration cap, tool timeout |
| 9 | **RAG** | Upload, extraction, chunking, embeddings, Qdrant store, `/documents/upload`, `/rag/query` with sources; optional native-RAG extensions behind flags | Chunker unit tests; Qdrant integration test; grounded answer includes sources |
| 10 | **Agent** | LangGraph inventory assistant with `interrupt()` approval, Postgres checkpointer, `/agent/runs` endpoints | Graph tests with fake provider: approve path, reject path, resume after restart |
| 11 | **Production hardening** | Usage + cost tracking, Langfuse tracing, Redis rate limit, API-key auth, upload limits, `docs/api-reference.md`, `docs/testing.md`, provider setup guides | Full test suite green; `docker compose up` smoke test |

Phases 3–5 depend only on phase 2 and could run in any order. I'd keep the order above.

## 4. Testing strategy

- `tests/unit`: pure logic (chunker, config, capability resolution, tool loop with fakes).
- `tests/contract`: one parametrized suite that every `ChatProvider` adapter must pass with its
  SDK mocked. It checks normalization, streaming event order, tool-call round trip, structured
  output, unsupported-capability errors, and auth/rate-limit error mapping.
- `tests/integration`: need `docker compose` services (Postgres, Qdrant). Marked `integration`.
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
