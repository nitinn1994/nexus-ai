"""/api/v1/documents: upload documents for RAG, list and delete them."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Query, Response, UploadFile, status

from app.api.dependencies import RagServiceDep, SettingsDep
from app.api.errors import ErrorResponse
from app.api.schemas.ai import UsageOut
from app.api.schemas.rag import DocumentOut, UploadResponse
from app.core.exceptions import InvalidRequestError, PayloadTooLargeError

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

ERRORS: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in (400, 404, 413, 415, 422, 429, 502, 503, 504)
}


@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
    response_model=UploadResponse,
    responses={200: {"model": UploadResponse, "description": "Already indexed"}, **ERRORS},
)
async def upload(
    file: Annotated[UploadFile, File(description="A .txt, .md or .pdf file")],
    service: RagServiceDep,
    settings: SettingsDep,
    response: Response,
) -> UploadResponse:
    """Index a document for /api/v1/rag/query (extract, chunk, embed, store).

    Indexing runs within the request. Returns 201 with the new document, or 200 with the
    existing one if the same file was already indexed with the current embedding model.
    """
    if not file.filename:
        raise InvalidRequestError("The file needs a name")
    limit = settings.rag_max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLargeError(f"The file is larger than {limit} bytes")
    result = await service.ingest(file.filename, file.content_type, data)
    if not result.created:
        response.status_code = status.HTTP_200_OK
    response.headers["Location"] = f"{router.prefix}/{result.document.id}"
    return UploadResponse(
        document=DocumentOut.of(result.document, searchable=service.is_searchable(result.document)),
        duplicate=not result.created,
        embedding_usage=UsageOut.of(result.embedding_usage),
    )


@router.get("", response_model=list[DocumentOut], responses=ERRORS)
async def list_documents(
    service: RagServiceDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
) -> list[DocumentOut]:
    """Indexed documents, newest first."""
    documents = await service.list_documents(limit=limit, offset=offset)
    return [DocumentOut.of(d, searchable=service.is_searchable(d)) for d in documents]


@router.get("/{document_id}", response_model=DocumentOut, responses=ERRORS)
async def get_document(document_id: uuid.UUID, service: RagServiceDep) -> DocumentOut:
    document = await service.get_document(document_id)
    return DocumentOut.of(document, searchable=service.is_searchable(document))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, responses=ERRORS)
async def delete_document(document_id: uuid.UUID, service: RagServiceDep) -> Response:
    """Delete a document and its indexed chunks."""
    await service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
