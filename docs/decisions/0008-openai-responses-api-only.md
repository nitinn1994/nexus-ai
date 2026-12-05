# ADR-0008: OpenAI adapter uses the Responses API; Chat Completions not implemented (yet)

- Status: Accepted
- Date: 2026-12-05

## Context
The spec asks for the Responses API, plus Chat Completions "where appropriate". The OpenAI SDK (3.65) offers both. Responses is OpenAI's primary API for generation, tools, structured output (`responses.parse`) and streaming. Azure OpenAI's v1 endpoint also supports it.

## Decision
The OpenAI and Azure OpenAI adapters use only the Responses API. A second code path through Chat Completions would duplicate the mapping, streaming and error handling for no gain on these two providers.

Chat Completions becomes appropriate if we add an **OpenAI-compatible third-party endpoint** (vLLM, Ollama, LiteLLM, etc. via `OPENAI_BASE_URL`), since many of those don't implement Responses. If that's needed, it becomes a separate adapter (`openai_compatible`) with its own capability baseline. It would not be a mode switch inside this one.

## Consequences
+ One mapping module (`app/providers/openai/mapping.py`) shared by OpenAI and Azure OpenAI.
− `OPENAI_BASE_URL` pointing at a server without `/v1/responses` will fail with a provider error. This is documented.
