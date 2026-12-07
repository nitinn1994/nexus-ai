# ADR-0005: Separate Azure OpenAI inference from Foundry project operations

- Status: Accepted (implemented in Phase 5)
- Date: 2026-12-05, updated 2026-12-07

## Context
`azure-ai-projects` 2.11 `AIProjectClient` exposes project operations (`deployments`,
`connections`, `indexes`, `agents`, `evaluators`, ...) and `get_openai_client()`, which
returns an `openai.AsyncOpenAI`. Azure OpenAI inference is OpenAI-compatible.

## Decision
- `AzureOpenAIChatProvider` / `AzureOpenAIEmbeddingProvider` (`app/providers/azure/provider.py`)
  use a plain `openai.AsyncOpenAI` against the **v1 endpoint**
  `AZURE_OPENAI_ENDPOINT` + `/openai/v1/` (no `api-version`). `model` is the deployment name.
  They reuse the OpenAI Responses mapping unchanged.
- Auth, as in Microsoft's v1 documentation (verified 2026-12-07):
  - **Entra ID (default).** `get_bearer_token_provider(DefaultAzureCredential(), scope)` from
    `azure.identity.aio` is passed as `api_key`. openai 3.x awaits it before each request,
    and azure-core caches the token until it is near expiry.
  - Scope: **`https://ai.azure.com/.default`**, the scope Microsoft documents for the v1 API.
    The original proposal said `cognitiveservices.azure.com`. The scope can be changed with
    `AZURE_OPENAI_TOKEN_SCOPE`, for sovereign clouds.
  - **API key:** used instead when `AZURE_OPENAI_API_KEY` is set (development fallback).
- Azure's input content filter (HTTP 400, code `content_filter`) maps to `content_refused`
  (422), not `provider_bad_request`.
- `FoundryProjectService` (`app/providers/azure/foundry.py`) uses
  `AIProjectClient(endpoint=AZURE_AI_PROJECT_ENDPOINT, credential=DefaultAzureCredential())`
  for read-only project operations: listing deployments and connections. It never requests
  connection credentials. It is built only when the project endpoint is set.
- Inference never requires the Foundry SDK or a project endpoint.

## Consequences
+ A plain Azure OpenAI resource works without Foundry. Foundry features are additive.
+ Most Azure behaviour is covered by the shared OpenAI mapping tests and the contract suite.
− Two Azure endpoints to configure when both are used.
− azure-core's async pipeline needs aiohttp, which comes in through `azure-core[aio]`. Its
  presence makes google-genai prefer aiohttp, so the Vertex client is pinned to httpx2
  explicitly.
