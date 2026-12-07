# NexusAI

A multi-cloud generative AI backend (FastAPI). It runs the same chat, structured output, tool calling, RAG and agent features on **OpenAI, Amazon Bedrock, Google Vertex AI and Azure AI**, with the provider chosen by configuration.

**Status:** Phases 1–5 complete: foundation, provider core (interfaces, capabilities, retries, registry), and adapters for OpenAI, Amazon Bedrock, Google Vertex AI and Azure (Azure OpenAI + Foundry project operations). The HTTP API for generation comes next. See the [implementation plan](docs/implementation-plan.md).

## Quick start (local)

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # fill in only the provider(s) you use
uv sync                       # creates .venv from uv.lock
uv run uvicorn app.main:create_app --factory --reload
curl localhost:8000/health
```

With Docker (API + Postgres + Qdrant + Redis):

```bash
cp .env.example .env
docker compose up --build
```

## Configuration

All configuration comes from environment variables (or `.env`). Only the providers you enable need settings. A missing value fails at startup with a message naming the variable.

| Variable | Purpose |
|---|---|
| `AI_PROVIDER` | Default chat provider: `openai`, `bedrock`, `vertex`, `azure` |
| `AI_MODEL` | Optional; overrides the default provider's model/deployment |
| `ENABLED_PROVIDERS` | Comma list of extra chat providers selectable per request |
| `EMBEDDING_PROVIDER` | Provider used for RAG embeddings (may differ from `AI_PROVIDER`) |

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
