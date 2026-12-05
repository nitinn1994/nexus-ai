# ADR-0005: Separate Azure OpenAI inference from Foundry project operations

- Status: Proposed
- Date: 2026-12-05

## Context
`azure-ai-projects` 2.11 `AIProjectClient` exposes project operations (`deployments`, `connections`, `indexes`, `agents`, `evaluators`, ...) and `get_openai_client()`, which returns an `openai.AsyncOpenAI`. Azure OpenAI inference is OpenAI-compatible.

## Decision
- `AzureOpenAIProvider` (a `ChatProvider` / `EmbeddingProvider`) uses `openai.AsyncOpenAI` against `AZURE_OPENAI_ENDPOINT` + `/openai/v1/`. Auth is an Entra token provider (`azure.identity.aio.get_bearer_token_provider(DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")`), with an API key as a dev fallback. The exact endpoint format and scope will be confirmed against Microsoft docs in the Azure phase.
- `FoundryProjectService` uses `AIProjectClient(endpoint=AZURE_AI_PROJECT_ENDPOINT, credential=...)` for project-level operations only: listing deployments and connections, and resolving the Azure AI Search connection.
- Inference never requires the Foundry SDK or a project endpoint.

## Consequences
+ A plain Azure OpenAI resource works without Foundry. Foundry features are additive.
− Two Azure endpoints to configure when both are used.
