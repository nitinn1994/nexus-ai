from __future__ import annotations

import pytest

from app.db.engine import Database
from app.repositories.documents import DocumentRepository
from app.repositories.sql_documents import SqlDocumentRepository
from tests.repository.documents_contract import DocumentContract

pytestmark = pytest.mark.integration


class TestSqlDocuments(DocumentContract):
    @pytest.fixture
    def documents(self, database: Database) -> DocumentRepository:
        return SqlDocumentRepository(database.sessions)
