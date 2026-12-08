"""DocumentRepository contract (in-memory fake and PostgreSQL)."""

from __future__ import annotations

import uuid

import pytest

from app.core.config import ProviderName
from app.repositories.documents import DocumentExistsError, DocumentRepository, NewDocument


def new_document(
    *,
    sha256: str = "a" * 64,
    provider: ProviderName = ProviderName.OPENAI,
    model: str = "embed-1",
    filename: str = "policy.pdf",
) -> NewDocument:
    return NewDocument(
        id=uuid.uuid4(),
        filename=filename,
        content_type="application/pdf",
        size_bytes=1234,
        sha256=sha256,
        page_count=3,
        char_count=900,
        chunk_count=2,
        embedding_provider=provider,
        embedding_model=model,
        collection="nexus_chunks_openai_embed-1_abcd1234_64",
    )


class DocumentContract:
    """Subclasses provide an empty ``documents`` repository fixture."""

    async def test_create_and_get(self, documents: DocumentRepository) -> None:
        new = new_document()
        created = await documents.create(new)
        assert created.id == new.id and created.created_at is not None
        assert created.embedding_provider == ProviderName.OPENAI
        assert await documents.get(new.id) == created
        assert await documents.get(uuid.uuid4()) is None

    async def test_same_content_and_model_is_a_duplicate(
        self, documents: DocumentRepository
    ) -> None:
        first = await documents.create(new_document())
        with pytest.raises(DocumentExistsError) as info:
            await documents.create(new_document(filename="copy.pdf"))
        assert info.value.existing == first
        # The same content with another embedding model is a separate document.
        await documents.create(new_document(model="embed-2"))
        await documents.create(new_document(provider=ProviderName.BEDROCK))

    async def test_find(self, documents: DocumentRepository) -> None:
        created = await documents.create(new_document())
        assert await documents.find("a" * 64, ProviderName.OPENAI, "embed-1") == created
        assert await documents.find("a" * 64, ProviderName.OPENAI, "embed-2") is None
        assert await documents.find("b" * 64, ProviderName.OPENAI, "embed-1") is None

    async def test_get_many(self, documents: DocumentRepository) -> None:
        one = await documents.create(new_document(sha256="1" * 64))
        two = await documents.create(new_document(sha256="2" * 64))
        found = await documents.get_many([one.id, two.id, uuid.uuid4()])
        assert found == {one.id: one, two.id: two}
        assert await documents.get_many([]) == {}

    async def test_list_newest_first_with_paging(self, documents: DocumentRepository) -> None:
        created = [await documents.create(new_document(sha256=str(i) * 64)) for i in range(3)]
        listed = await documents.list(limit=10)
        assert [d.id for d in listed] == [d.id for d in reversed(created)]
        assert [d.id for d in await documents.list(limit=1, offset=1)] == [created[1].id]
        assert await documents.list(limit=5, offset=3) == []

    async def test_delete(self, documents: DocumentRepository) -> None:
        created = await documents.create(new_document())
        assert await documents.delete(created.id) is True
        assert await documents.get(created.id) is None
        assert await documents.delete(created.id) is False
        await documents.create(new_document())  # the content can be indexed again
