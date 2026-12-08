# NexusAI

A multi-cloud generative AI backend (FastAPI). It runs the same chat, structured output, tool calling, RAG and agent features on **OpenAI, Amazon Bedrock, Google Vertex AI and Azure AI**, with the provider chosen by configuration.

**Status:** Phases 1–9 complete: foundation, provider core, adapters for OpenAI, Amazon Bedrock, Google Vertex AI and Azure, the generation API (`/api/v1/ai/*`, `/api/v1/providers*`), conversations stored in PostgreSQL (`/api/v1/chat`), tool calling in chat (`/api/v1/tools`) and RAG on Qdrant (`/api/v1/documents`, `/api/v1/rag/query`). The LangGraph agent comes next. See the [implementation plan](docs/implementation-plan.md).

## Quick start (local)

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # fill in only the provider(s) you use
uv sync                       # creates .venv from uv.lock
uv run uvicorn app.main:create_app --factory --reload
curl localhost:8000/health
```

Conversations and RAG need PostgreSQL (RAG also needs Qdrant). Start them and apply the schema once (and after each upgrade):

```bash
docker compose up -d postgres qdrant
uv run python -m app.db.migrate
uv run python -m app.db.seed      # fictional demo catalog for the sample tools
```

With Docker (API + Postgres + Qdrant + Redis; migrations run automatically first):

```bash
cp .env.example .env
docker compose up --build
```

## Using the API

Interactive docs: `http://localhost:8000/docs` (disabled when `APP_ENV=production`).

```bash
# One-shot generation (default provider and model)
curl -s localhost:8000/api/v1/ai/generate -H 'content-type: application/json' \
  -d '{"prompt": "Summarize RAG in one sentence.", "max_output_tokens": 200}'

# Pick another enabled provider (and an allowlisted model, see ALLOWED_MODELS)
curl -s localhost:8000/api/v1/ai/generate -H 'content-type: application/json' \
  -d '{"provider": "bedrock", "messages": [{"role": "user", "content": "Hello"}]}'

# Streaming (server-sent events: delta ... then done, or error)
curl -sN localhost:8000/api/v1/ai/stream -H 'content-type: application/json' \
  -d '{"prompt": "Count to five."}'

# Structured output against a named schema (list them: GET /api/v1/ai/schemas)
curl -s localhost:8000/api/v1/ai/structured -H 'content-type: application/json' \
  -d '{"prompt": "My parcel is 2 weeks late!", "schema_name": "ticket_triage"}'

# What is enabled, and what each provider/model supports
curl -s localhost:8000/api/v1/providers
curl -s localhost:8000/api/v1/providers/capabilities
```

Conversations (history is stored and sent back to the model each turn):

```bash
# Start one (201; the reply includes conversation_id)
curl -s localhost:8000/api/v1/chat -H 'content-type: application/json' \
  -d '{"content": "Plan a 3-day trip to Lisbon.", "system": "Be concise."}'

# Continue it, streaming; any enabled provider can take over mid-conversation
curl -sN localhost:8000/api/v1/chat/<conversation_id>/messages -H 'content-type: application/json' \
  -d '{"content": "Make day 2 cheaper.", "stream": true, "provider": "vertex"}'

# Let the model call tools (list them: GET /api/v1/tools); the app runs them and stores the exchange
curl -s localhost:8000/api/v1/chat -H 'content-type: application/json' \
  -d '{"content": "Is the 2-person tent in stock, and what do 2 of them cost with 8% tax?",
       "tools": ["search_products", "check_inventory", "calculate_total"]}'

curl -s localhost:8000/api/v1/chat/<conversation_id>          # history (paged)
curl -s -X DELETE localhost:8000/api/v1/chat/<conversation_id>
```

RAG (needs Qdrant, PostgreSQL and `EMBEDDING_PROVIDER`; `docker compose up -d postgres qdrant`):

```bash
# Index a .txt, .md or .pdf file (201; 200 if the same file is already indexed)
curl -s localhost:8000/api/v1/documents/upload -F 'file=@handbook.pdf'

# Ask; the answer cites sources as [1], [2] and the response lists them
curl -s localhost:8000/api/v1/rag/query -H 'content-type: application/json' \
  -d '{"question": "When must rented kayaks be returned?"}'

# Streaming: `sources` first, then `delta` ... `done`
curl -sN localhost:8000/api/v1/rag/query -H 'content-type: application/json' \
  -d '{"question": "When must rented kayaks be returned?", "stream": true}'

curl -s localhost:8000/api/v1/documents                       # list (newest first)
curl -s -X DELETE localhost:8000/api/v1/documents/<document_id>
```

Errors always use one shape: `{"error": {"code", "message", "request_id", "provider?", "details?"}}`.
A feature the provider or model can't do returns **422 `capability_not_supported`** before any
provider call. Upstream failures are 429 / 502 / 503 / 504, and rate limits include `Retry-After`
when the provider sends one.

## Configuration

All configuration comes from environment variables (or `.env`). Only the providers you enable need settings. A missing value fails at startup with a message naming the variable.

| Variable | Purpose |
|---|---|
| `AI_PROVIDER` | Default chat provider: `openai`, `bedrock`, `vertex`, `azure` |
| `AI_MODEL` | Optional; overrides the default provider's model/deployment |
| `ENABLED_PROVIDERS` | Comma list of extra chat providers selectable per request |
| `EMBEDDING_PROVIDER` | Provider used for RAG embeddings (may differ from `AI_PROVIDER`) |
| `ALLOWED_MODELS` | JSON of model globs clients may request per provider (default: only the configured models) |
| `DATABASE_URL` | PostgreSQL (`postgresql+psycopg://...`); enables `/api/v1/chat` |
| `CHAT_HISTORY_MAX_MESSAGES`, `CHAT_HISTORY_MAX_CHARS` | History budget per turn (defaults 50 messages, 100,000 characters) |
| `TOOL_MAX_ITERATIONS`, `TOOL_TIMEOUT_SECONDS`, `TOOL_MAX_RESULT_CHARS` | Tool loop limits (defaults 5 model calls per turn, 10 s per tool, 20,000 characters per result) |
| `QDRANT_URL`, `QDRANT_API_KEY` | Qdrant; with `EMBEDDING_PROVIDER` and `DATABASE_URL` enables `/api/v1/documents` and `/api/v1/rag` |
| `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MIN_SCORE` | Chunking (defaults 1200 / 200 characters) and retrieval (5 chunks; no score cut-off) |
| `RAG_MAX_UPLOAD_BYTES`, `RAG_MAX_PDF_PAGES`, `RAG_MAX_CHUNKS_PER_DOCUMENT` | Upload limits (defaults 10 MiB, 500 pages, 2000 chunks) |

Per-provider variables and how authentication works:

| Provider | Required when enabled | Authentication |
|---|---|---|
| OpenAI | `OPENAI_API_KEY`, `OPENAI_MODEL` | API key |
| Bedrock | `AWS_REGION`, `AWS_BEDROCK_MODEL_ID` | AWS default credential chain (profile, SSO, instance/task role). The model must be enabled for your account in that region. |
| Vertex AI | `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `VERTEX_MODEL` | Application Default Credentials (`gcloud auth application-default login` locally; a service account in production) |
| Azure | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | Microsoft Entra ID via `DefaultAzureCredential` (`az login` locally; managed identity in production). `AZURE_OPENAI_API_KEY` is an optional fallback. `AZURE_AI_PROJECT_ENDPOINT` enables Foundry project operations. |

See [.env.example](.env.example) for the full list.

## Development

```bash
uv run pytest                          # unit + contract tests (no network, no cost)
uv run alembic revision --autogenerate -m "..."   # after changing app/db/models.py
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

See [docs/testing.md](docs/testing.md) for integration and live (paid) tests.

## Documentation

- [Implementation plan](docs/implementation-plan.md): phases and status
- [Architecture](docs/architecture.md)
- [Provider comparison](docs/provider-comparison.md)
- [Testing](docs/testing.md)
- [Architecture decision records](docs/decisions/)
