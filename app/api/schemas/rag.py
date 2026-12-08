"""Request/response models for /api/v1/documents and /api/v1/rag."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from app.api.schemas.ai import InputModel, UsageOut
from app.core.config import ProviderName
from app.providers.types import FinishReason
from app.repositories.documents import Document
from app.services.rag import RagAnswer, RagQuery, Source

MAX_QUESTION_CHARS = 4000


class DocumentOut(BaseModel):
    id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    page_count: int | None
    char_count: int
    chunk_count: int
    embedding_provider: ProviderName
    embedding_model: str
    searchable: bool = Field(
        description="False if indexed with a different embedding model than the current one; "
        "upload it again to index it with the current model"
    )
    created_at: datetime

    @classmethod
    def of(cls, document: Document, *, searchable: bool) -> DocumentOut:
        return cls(
            id=document.id,
            filename=document.filename,
            content_type=document.content_type,
            size_bytes=document.size_bytes,
            sha256=document.sha256,
            page_count=document.page_count,
            char_count=document.char_count,
            chunk_count=document.chunk_count,
            embedding_provider=document.embedding_provider,
            embedding_model=document.embedding_model,
            searchable=searchable,
            created_at=document.created_at,
        )


class UploadResponse(BaseModel):
    document: DocumentOut
    duplicate: bool = Field(
        description="True if the same file was already indexed with the current embedding "
        "model; the existing document is returned and nothing is embedded again"
    )
    embedding_usage: UsageOut | None


class RagQueryRequest(InputModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    top_k: int | None = Field(default=None, ge=1, le=50, description="Default: RAG_TOP_K")
    document_ids: list[uuid.UUID] | None = Field(
        default=None, min_length=1, max_length=100, description="Search only these documents"
    )
    provider: ProviderName | None = Field(default=None, description="Default: AI_PROVIDER")
    model: str | None = Field(default=None, max_length=256)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, gt=0, le=128_000)
    stream: bool = False

    def to_query(self) -> RagQuery:
        return RagQuery(
            question=self.question,
            provider=self.provider,
            model=self.model,
            top_k=self.top_k,
            document_ids=tuple(self.document_ids) if self.document_ids else None,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )


class SourceOut(BaseModel):
    number: int = Field(description="The number the answer cites, as in [1]")
    document_id: uuid.UUID
    filename: str
    page: int | None
    chunk_index: int
    score: float = Field(description="Cosine similarity to the question")
    text: str

    @classmethod
    def of(cls, source: Source) -> SourceOut:
        return cls(
            number=source.number,
            document_id=source.document.id,
            filename=source.document.filename,
            page=source.page,
            chunk_index=source.chunk_index,
            score=source.score,
            text=source.text,
        )


class RagQueryResponse(BaseModel):
    answer: str
    grounded: bool = Field(
        description="False when no relevant content was found; the model was not called and "
        "`answer` is a fixed message"
    )
    sources: list[SourceOut]
    provider: ProviderName | None
    model: str | None
    finish_reason: FinishReason | None
    usage: UsageOut | None
    embedding_usage: UsageOut | None
    response_id: str | None

    @classmethod
    def of(cls, answer: RagAnswer) -> RagQueryResponse:
        result = answer.generation
        return cls(
            answer=answer.answer,
            grounded=result is not None,
            sources=[SourceOut.of(s) for s in answer.retrieval.sources],
            provider=result.provider if result else None,
            model=result.model if result else None,
            finish_reason=result.finish_reason if result else None,
            usage=UsageOut.of(result.usage) if result else None,
            embedding_usage=UsageOut.of(answer.retrieval.embedding_usage),
            response_id=result.response_id if result else None,
        )


# --- SSE payloads -----------------------------------------------------------------------------


class SourcesEvent(BaseModel):
    """``event: sources``: the retrieved sources, sent before the answer."""

    sources: list[SourceOut]
    grounded: bool
    embedding_usage: UsageOut | None


class RagDoneEvent(BaseModel):
    """``event: done``: final event. Provider fields are null when the model was not called."""

    provider: ProviderName | None
    model: str | None
    finish_reason: FinishReason | None
    usage: UsageOut | None
    response_id: str | None
