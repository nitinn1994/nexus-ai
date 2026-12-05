# ADR-0001: Narrow provider port + declared capabilities

- Status: Proposed
- Date: 2026-12-05

## Context
The four providers differ in message formats, tool semantics, structured-output support (per model on Bedrock and Vertex), and native features (Guardrails, Knowledge Bases, RAG Engine, AI Search, built-in tools). One big interface would either hide these differences or pretend they don't exist.

## Decision
- The common `ChatProvider` port has only `generate`, `stream` and `generate_structured`, plus `capabilities(model)`. Embeddings are a separate `EmbeddingProvider` port.
- Capabilities are data: a provider baseline merged with per-model overrides from config. Services call `require(...)`. Missing support raises `CapabilityNotSupportedError` (HTTP 422). Nothing falls back silently. For example, structured output is never quietly swapped for "prompt for JSON".
- Provider-native features are separate optional interfaces (e.g. `NativeRagProvider`, `GuardrailProvider`), found through the registry. They are never added to `ChatProvider`.
- No LangChain chat-model wrappers. Our adapters are the single translation layer, used by both the services and the LangGraph agent.

## Consequences
+ Provider differences show up in one place and are tested by one contract suite.
+ Adding a provider means one package and one registry entry.
− We maintain four adapters ourselves instead of using LangChain integrations.
