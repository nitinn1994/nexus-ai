"""RAG use cases: index uploaded documents and answer questions from them (ADR-0004).

Indexing: extract → chunk → embed (the configured embedding provider) → upsert into the
collection for that embedding model → record the document in PostgreSQL. The record is written
last, so a document is listed only once its chunks are stored; if writing it fails, the chunks
are removed again (best effort; leftovers are ignored by search, see below).

Answering: embed the question → search the current model's collection → keep hits whose
document still exists in PostgreSQL → grounded prompt with numbered sources → generate. With no
relevant chunk, the model is not called.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import PurePath

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    DocumentUnreadableError,
    InvalidRequestError,
    ModelOutputError,
    NotFoundError,
    PayloadTooLargeError,
)
from app.core.logging import get_logger
from app.providers.base import EmbeddingProvider
from app.providers.types import (
    GenerationRequest,
    GenerationResult,
    StreamEvent,
    Usage,
)
from app.rag.chunking import chunk_document
from app.rag.extraction import detect_content_type, extract
from app.rag.prompt import NO_SOURCES_ANSWER, PromptSource, grounded_request
from app.rag.vector_store import VectorChunk, VectorStore, collection_name
from app.repositories.documents import (
    Document,
    DocumentExistsError,
    DocumentRepository,
    NewDocument,
)
from app.services.generation import GenerationService, Target

log = get_logger(__name__)


@dataclass(frozen=True)
class IngestResult:
    document: Document
    created: bool  # False when the same content was already indexed with this model
    embedding_usage: Usage | None


@dataclass(frozen=True)
class Source:
    number: int  # as cited in the answer: [1], [2], ...
    document: Document
    chunk_index: int
    page: int | None
    score: float
    text: str


@dataclass(frozen=True)
class RagQuery:
    question: str
    provider: ProviderName | None = None
    model: str | None = None
    top_k: int | None = None
    document_ids: tuple[uuid.UUID, ...] | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None


@dataclass(frozen=True)
class Retrieval:
    sources: list[Source]
    embedding_usage: Usage | None


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    retrieval: Retrieval
    generation: GenerationResult | None  # None when nothing relevant was found


class RagService:
    def __init__(
        self,
        generation: GenerationService,
        embeddings: EmbeddingProvider,
        documents: DocumentRepository,
        vectors: VectorStore,
        settings: Settings,
    ) -> None:
        self._generation = generation
        self._embeddings = embeddings
        self._documents = documents
        self._vectors = vectors
        self._settings = settings

    # --- indexing -----------------------------------------------------------------------

    async def ingest(self, filename: str, declared_type: str | None, data: bytes) -> IngestResult:
        name = _clean_filename(filename)
        content_type = detect_content_type(name, declared_type)
        if not data:
            raise InvalidRequestError("The file is empty")
        if len(data) > self._settings.rag_max_upload_bytes:
            raise PayloadTooLargeError(
                f"The file is larger than {self._settings.rag_max_upload_bytes} bytes"
            )
        sha256 = hashlib.sha256(data).hexdigest()
        provider, model = self._embeddings.name, self._embeddings.model
        existing = await self._documents.find(sha256, provider, model)
        if existing is not None:
            return IngestResult(existing, created=False, embedding_usage=None)

        # PDF parsing is CPU-bound; keep it off the event loop.
        extracted = await asyncio.to_thread(
            extract, data, content_type, max_pdf_pages=self._settings.rag_max_pdf_pages
        )
        chunks = chunk_document(
            extracted,
            chunk_size=self._settings.rag_chunk_size,
            overlap=self._settings.rag_chunk_overlap,
        )
        if not chunks:
            raise DocumentUnreadableError("The document contains no text")
        if len(chunks) > self._settings.rag_max_chunks_per_document:
            raise PayloadTooLargeError(
                f"The document is too long: {len(chunks)} chunks, at most "
                f"{self._settings.rag_max_chunks_per_document} are allowed"
            )

        embedded = await self._embeddings.embed([c.text for c in chunks], input_type="document")
        collection = self._collection(embedded.vectors)
        document_id = uuid.uuid4()
        await self._vectors.upsert(
            collection,
            [
                VectorChunk(document_id, c.index, c.page, c.text, vector)
                for c, vector in zip(chunks, embedded.vectors, strict=True)
            ],
        )
        new = NewDocument(
            id=document_id,
            filename=name,
            content_type=content_type,
            size_bytes=len(data),
            sha256=sha256,
            page_count=extracted.page_count,
            char_count=extracted.char_count,
            chunk_count=len(chunks),
            embedding_provider=provider,
            embedding_model=model,
            collection=collection,
        )
        try:
            document = await self._documents.create(new)
        except DocumentExistsError as exc:  # a concurrent upload of the same file won
            await self._remove_chunks(collection, document_id)
            return IngestResult(exc.existing, created=False, embedding_usage=embedded.usage)
        except Exception:
            await self._remove_chunks(collection, document_id)
            raise
        log.info(
            "document_indexed",
            document_id=str(document.id),
            content_type=content_type,
            chunks=len(chunks),
            collection=collection,
        )
        return IngestResult(document, created=True, embedding_usage=embedded.usage)

    async def _remove_chunks(self, collection: str, document_id: uuid.UUID) -> None:
        try:
            await self._vectors.delete_document(collection, document_id)
        except Exception:
            # Leftover chunks are harmless: search ignores chunks without a document record.
            log.warning("orphan_chunks_not_removed", document_id=str(document_id))

    # --- documents ----------------------------------------------------------------------

    def is_searchable(self, document: Document) -> bool:
        """False for documents indexed with a different embedding model than the current one."""
        return (document.embedding_provider, document.embedding_model) == (
            self._embeddings.name,
            self._embeddings.model,
        )

    async def list_documents(self, *, limit: int, offset: int) -> list[Document]:
        return await self._documents.list(limit=limit, offset=offset)

    async def get_document(self, document_id: uuid.UUID) -> Document:
        document = await self._documents.get(document_id)
        if document is None:
            raise NotFoundError("Document not found")
        return document

    async def delete_document(self, document_id: uuid.UUID) -> None:
        """Chunks first, then the record: if the vector store is down nothing changes, and a
        failure after the chunks are gone leaves a record that a retry deletes."""
        document = await self.get_document(document_id)
        await self._vectors.delete_document(document.collection, document.id)
        await self._documents.delete(document.id)

    # --- answering ----------------------------------------------------------------------

    def resolve(self, query: RagQuery) -> Target:
        """Validate the provider and model before any embedding is paid for."""
        return self._generation.resolve(query.provider, query.model)

    async def retrieve(self, query: RagQuery) -> Retrieval:
        embedded = await self._embeddings.embed([query.question], input_type="query")
        vector = embedded.vectors[0]
        hits = await self._vectors.search(
            self._collection([vector]),
            vector,
            limit=query.top_k or self._settings.rag_top_k,
            document_ids=query.document_ids,
            min_score=self._settings.rag_min_score,
        )
        documents = await self._documents.get_many([h.document_id for h in hits])
        kept = [h for h in hits if h.document_id in documents]
        if len(kept) < len(hits):
            log.warning("orphan_chunks_ignored", count=len(hits) - len(kept))
        sources = [
            Source(
                number=n,
                document=documents[h.document_id],
                chunk_index=h.index,
                page=h.page,
                score=h.score,
                text=h.text,
            )
            for n, h in enumerate(kept, start=1)
        ]
        return Retrieval(sources=sources, embedding_usage=embedded.usage)

    async def answer(self, query: RagQuery) -> RagAnswer:
        target = self.resolve(query)
        retrieval = await self.retrieve(query)
        if not retrieval.sources:
            return RagAnswer(answer=NO_SOURCES_ANSWER, retrieval=retrieval, generation=None)
        result = await self._generation.generate(target, self._prompt(query, retrieval))
        return RagAnswer(answer=result.text, retrieval=retrieval, generation=result)

    async def stream(self, query: RagQuery) -> AsyncIterator[Retrieval | StreamEvent]:
        """The retrieval first (so the sources can be shown at once), then the answer stream.

        With no sources the stream ends after the retrieval: the model is not called.
        """
        target = self.resolve(query)
        retrieval = await self.retrieve(query)
        yield retrieval
        if not retrieval.sources:
            return
        async for event in self._generation.stream(target, self._prompt(query, retrieval)):
            yield event

    def _prompt(self, query: RagQuery, retrieval: Retrieval) -> GenerationRequest:
        return grounded_request(
            query.question,
            [
                PromptSource(s.number, s.document.filename, s.page, s.text)
                for s in retrieval.sources
            ],
            temperature=query.temperature,
            max_output_tokens=query.max_output_tokens,
        )

    def _collection(self, vectors: Sequence[list[float]]) -> str:
        if not vectors or not vectors[0]:
            raise ModelOutputError("The embedding provider returned no vector")
        return collection_name(
            self._settings.rag_collection_prefix,
            self._embeddings.name,
            self._embeddings.model,
            len(vectors[0]),
        )


def _clean_filename(filename: str) -> str:
    # Browsers send a bare name, but some clients send a path; keep only the last part.
    name = PurePath(filename.replace("\\", "/")).name
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if not name:
        raise InvalidRequestError("The file needs a name")
    return name[-255:]
