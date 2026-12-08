from __future__ import annotations

import pytest

from app.repositories.documents import DocumentRepository
from tests.fakes.memory_documents import MemoryDocumentRepository
from tests.repository.documents_contract import DocumentContract


class TestMemoryDocuments(DocumentContract):
    @pytest.fixture
    def documents(self) -> DocumentRepository:
        return MemoryDocumentRepository()
