# Testing

| Suite | Location | Marker | Needs | Runs in CI |
|---|---|---|---|---|
| Unit | `tests/unit` | none | nothing | yes |
| Contract | `tests/contract` | none | nothing (SDKs mocked) | yes |
| Integration | `tests/integration` | `integration` | PostgreSQL via `NEXUS_TEST_DATABASE_URL`; the Qdrant server suite also needs `NEXUS_TEST_QDRANT_URL` (e.g. `docker compose up postgres qdrant`) | yes (service containers) |
| Live | `tests/live` | `live` | real cloud credentials, **may cost money** | never by default |

```bash
uv run pytest                              # everything not skipped
uv run pytest -m "not integration and not live"
# Integration: point at a DISPOSABLE database (the schema is dropped and re-created)
docker compose up -d postgres
docker compose up -d qdrant   # optional: the Qdrant server suite; each test uses its own collection
NEXUS_TEST_DATABASE_URL=postgresql://nexus:nexus@127.0.0.1:5432/nexus \
  NEXUS_TEST_QDRANT_URL=http://127.0.0.1:6333 uv run pytest -m integration
NEXUS_LIVE_TESTS=1 uv run pytest -m live   # opt-in; also needs provider credentials
```

## Isolation

`tests/conftest.py` clears every application environment variable before each test, and tests build settings with `load_settings(env_file=None)`. Your shell and `.env` never affect results. The live tests are skipped unless `NEXUS_LIVE_TESTS=1`.

## Mocking provider SDKs

- **OpenAI / Azure OpenAI:** (Azure reuses the same fake with the v1 base URL; Entra ID is tested with a fake `AsyncTokenCredential` behind the real `get_bearer_token_provider`) `tests/fakes/openai_server.py` is an in-process fake HTTP API injected via the SDK's `http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(...))`. It records requests, so tests assert on the exact JSON sent, and replays realistic Responses payloads including SSE streams. (`openai` 3.x uses `httpx2`, so `respx` does not apply.)
- **Vertex AI:** `tests/fakes/vertex_server.py` injects `httpx2.MockTransport` through the SDK's public `HttpOptions(httpx_async_client=...)`, with a static OAuth token so ADC is never consulted. google-genai serializes requests (recorded as JSON) and parses canned responses, including `alt=sse` streams.
- **Bedrock:** `tests/fakes/bedrock_server.py` registers a botocore `before-send` hook on a real `bedrock-runtime` client. Requests are serialized by botocore and recorded as JSON. Canned HTTP responses, including binary `vnd.amazon.eventstream` frames for ConverseStream and stream exception frames, are parsed by botocore itself. `Stubber` is not used because it cannot stub event streams. The test fixture disables the EC2 metadata probe and ignores `~/.aws`, so no test ever touches AWS.

## Contract suite

`tests/contract/test_chat_contract.py` is the behaviour every `ChatProvider` must satisfy: text and usage normalization, the tool-call round trip, streaming order, streamed tool calls, structured output, unsupported capability failing *before* any SDK call, auth errors not retried, rate limits retried, then given up. Each provider adds a harness in `tests/contract/harness.py`.

## What is covered today

- Configuration: only enabled providers are validated; missing values are named; `AI_MODEL` scoping; secrets never in repr or errors.
- API foundation: `/health`, request-id generation and echo (unsafe ids rejected), error envelope for app errors, 404, validation errors and unhandled errors (no internal details leaked), `Retry-After` on provider rate limits.

Phase 2 adds:
- Provider core: domain-model validation, capability resolution and overrides, retry/timeout/error translation, the registry (lazy imports, disabled/unknown providers, startup failure for unimplemented ones).
- OpenAI adapter: exact wire format (roles, images, tool history, tool choice, `store: false`, strict JSON schema for structured output), cached tokens, length/refusal/failed/incomplete responses, malformed tool arguments, stream error events and truncated streams, every HTTP error class, `Retry-After` parsing, quota vs rate limit, embeddings batching and order.
- Live (opt-in): `tests/live/test_openai_live.py` covers generate, stream, structured, tool call and embeddings against the real API.

Phase 3 adds:
- Bedrock adapter:
  - Converse wire format: system blocks, merged user/tool turns, image bytes and `s3://` images, `inferenceConfig`, `toolConfig` / tool choice, `guardrailConfig`, `outputConfig`
  - explicit rejection of `tool_choice: none` and http image URLs
  - every stop reason
  - cached tokens
  - streamed text and tool-use fragments, mid-stream throttling (translated, not retried), retry of stream opening, truncated streams
  - every modeled service error
  - botocore credential, timeout and connection errors
  - Titan and Cohere embeddings
  - registry wiring with Guardrails
- Live (opt-in): `tests/live/test_bedrock_live.py`.

Phase 4 adds:
- Vertex adapter:
  - wire format: system instruction, merged parallel tool results, `output` / `error` keys, inline and `gs://` images, generation config, function declarations, every tool-choice mode
  - made-up function-call ids never sent back
  - thought-signature round trip, including through JSON persistence
  - finish reasons, malformed output, blocked prompts, empty candidates
  - thought parts dropped, thinking tokens counted as output
  - structured output schema, safety blocks, invalid JSON
  - streaming: deltas, signed tool calls, blocked prompts, truncated streams, retry of stream opening
  - API, google-auth and httpx2 errors
  - embeddings: task types, token counts, batching, MaaS single-input models
  - registry wiring: timeout in ms, SDK retries off
- Contract: stream opening is retried on rate limits (all providers).
- Resilience: backoff bounds, jitter, cap and `Retry-After`.
- Live (opt-in): `tests/live/test_vertex_live.py`.

Phase 5 adds:
- Azure adapter:
  - the v1 URL (idempotent normalization, no `api-version`)
  - key vs Entra ID auth: documented scope, scope override, token caching, no token fetched at startup, credential closed on shutdown
  - deployment name sent as `model`
  - `content_filter` 400 becomes a refusal and is not retried; output content-filter finish reason
  - auth errors don't echo the message
  - embeddings on the embedding deployment
  - registry wiring
- Foundry: deployment and connection mapping from the SDK's model classes, enum connection types, no credentials requested, error translation and retry, optional construction.
- Vertex: the client stays on httpx2 even though aiohttp is installed.
- Live (opt-in): `tests/live/test_azure_live.py`.

Phase 6 adds:
- API routes, using `tests/fakes/scripted_provider.py` (a real `BaseChatProvider` with scripted
  hooks):
  - prompt and messages input, image parts, validation errors
  - provider selection, disabled providers, the model allowlist
  - capability 422 with no provider call
  - error envelope and `Retry-After`
  - the SSE wire format: errors before the first event are JSON; mid-stream errors become an
    `error` event; internal details are never leaked
  - structured output: valid, invalid (502) and unknown schemas
  - schema listing, providers, the capability matrix with per-model overrides, Foundry
    deployments, and the OpenAPI paths
- API contract (`tests/contract/test_api_contract.py`): the HTTP endpoints against all four
  real adapters through their SDK fakes. It covers generate, stream, structured output,
  capability 422 for structured, stream and image input, auth errors, and 429 on stream
  opening.

Phase 7 adds:
- Repository contract (`tests/repository/contract.py`), run against the in-memory fake
  (`tests/fakes/memory_conversations.py`) and PostgreSQL: create and get, a full round trip of
  every part type including tool calls with thought signatures, sequence continuation, appending
  to a missing conversation, paging, 8 concurrent appends, and cascade delete.
- PostgreSQL only: parts stored as JSONB, unreachable database and missing schema become 503,
  migrations match the models, downgrade and upgrade, the chat API end to end, and concurrent
  turns through the API.
- History trimming (`tests/unit/test_history.py`): budgets by count and characters, whole turns
  only, tool exchanges kept together, cost of each part type.
- Chat routes (`tests/unit/api/test_chat_routes.py`): start and continue, history sent to the
  provider, per-turn provider switch, model pinning and the allowlist, nothing stored after
  provider failures (JSON, before the stream, mid-stream), capability 422, streaming events and
  headers, paging, provider round-trip data not exposed, delete, 503 without a database or
  during an outage, database URL validation.
- Multi-turn chat in the API contract suite against all four adapters.

Phase 8 adds:
- Tool loop (`tests/unit/tools/test_loop.py`) with small in-test tools: every failure path is fed
  back to the model, concurrency, limits, truncation, forced choice, streaming order.
- Registry and portable schemas; the four sample tools on the in-memory catalog (exact Decimal
  totals and tax rounding, validation, unknown SKUs and orders).
- Catalog contract (`tests/repository/catalog_contract.py`) on the in-memory fake and on seeded
  PostgreSQL; seed idempotency.
- Chat with tools (`tests/unit/api/test_chat_tools.py`): stored exchange, replay in later turns,
  traces and usage, stream events, `tool_choice` validation, unknown tools, providers without tool
  calling, iteration limit (JSON and mid-stream).
- API contract: tool round trip on all four adapters (JSON and SSE) plus the follow-up turn, and
  the Vertex thought signature surviving storage.
- Bedrock: tool history as text when no tools are declared.
- Live (opt-in): `test_tool_loop_then_follow_up_without_tools` for each provider.
- The in-memory conversation fake now round-trips messages through JSON, like the JSONB column.

Phase 9 adds:
- Chunking, extraction (text cleanup, UTF-8, PDF pages, page limit, no text layer, broken and
  password-protected PDFs, owner-password-only PDFs), content-type detection, the grounded prompt
  (escaping) and collection naming (`tests/unit/rag`). PDFs are built by `tests/pdf.py`.
- Vector store contract (`tests/repository/vector_contract.py`) on `QdrantVectorStore` with
  qdrant-client's in-process local mode, and on a real Qdrant server when
  `NEXUS_TEST_QDRANT_URL` is set. Error translation: connection refused, 5xx and 401/403 become
  503; concurrent collection creation.
- Document repository contract (`tests/repository/documents_contract.py`) on the in-memory fake
  and PostgreSQL.
- Documents and RAG routes (`tests/unit/api/test_rag_routes.py`) with deterministic hashed
  bag-of-words embeddings (`tests/fakes/fake_embeddings.py`): upload, duplicates, limits, every
  upload error, outages (nothing stored; chunks removed when the record fails), list/get/delete,
  embedding-model change, answers with sources, no-source answers without a model call,
  document filter, score cut-off, orphan chunks ignored, streaming, model allowlist checked
  before embedding, configuration 503.
- PostgreSQL: RAG end to end and concurrent identical uploads.
- Live (opt-in): `tests/live/test_rag_live.py` with the configured embedding and chat providers.

