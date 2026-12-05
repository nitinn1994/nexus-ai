# ADR-0004: Provider-independent RAG on Qdrant; native RAG as optional extension

- Status: Proposed
- Date: 2026-12-05

## Decision
The RAG pipeline (extract, chunk, embed, Qdrant, retrieve, grounded prompt) depends only on the `EmbeddingProvider` and `VectorStore` ports. The embedding provider is configured separately from the chat provider (`EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`). There is one Qdrant collection per embedding model and dimension, so vectors from different models never mix. Bedrock Knowledge Bases, Vertex RAG Engine and Azure AI Search are optional `NativeRagProvider` extensions, enabled by config, with their own endpoint parameter. They never replace the default pipeline silently.

## Consequences
+ Switching the chat provider does not require re-indexing.
− Switching the embedding model does require re-indexing (shown by a collection-name mismatch).
