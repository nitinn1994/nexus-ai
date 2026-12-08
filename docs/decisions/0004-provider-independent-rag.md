# ADR-0004: Provider-independent RAG on Qdrant; native RAG as optional extension

- Status: Accepted (implemented in Phase 9, 2026-12-08)
- Date: 2026-12-05

## Decision
The RAG pipeline (extract, chunk, embed, Qdrant, retrieve, grounded prompt) depends only on the `EmbeddingProvider` and `VectorStore` ports. The embedding provider is configured separately from the chat provider (`EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`). There is one Qdrant collection per embedding model and dimension, so vectors from different models never mix. Bedrock Knowledge Bases, Vertex RAG Engine and Azure AI Search are optional `NativeRagProvider` extensions, enabled by config, with their own endpoint parameter. They never replace the default pipeline silently.

## Consequences
+ Switching the chat provider does not require re-indexing.
− Switching the embedding model does require re-indexing (shown by a collection-name mismatch).

## Implementation notes (Phase 9)
- The embedding model is set by `EMBEDDING_PROVIDER` and that provider's embedding setting (for
  example `OPENAI_EMBEDDING_MODEL`); there is no separate `EMBEDDING_MODEL` variable.
- Collection names include the provider, model and vector dimension. A document records the
  model it was indexed with. After a model change, old documents are listed with
  `searchable: false` and are not searched; uploading the file again indexes it with the new
  model (its old record stays until deleted).
- Chunk text is stored in the Qdrant payload only (no `document_chunks` table). Re-indexing after
  a model change therefore needs the original file. Keeping chunk text in PostgreSQL would allow
  re-indexing without it, at the cost of storing every chunk twice; revisit if that becomes a
  requirement.
- PostgreSQL is the source of truth for which documents exist; search ignores chunks without a
  document record (see architecture §8 for the write order).
- With nothing retrieved, the model is not called and a fixed answer is returned
  (`grounded: false`), instead of letting the model answer without sources.
- Native RAG extensions are not built yet (see architecture §8).
