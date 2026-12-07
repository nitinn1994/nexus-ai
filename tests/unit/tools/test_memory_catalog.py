from __future__ import annotations

import pytest

from app.repositories.catalog import CatalogRepository
from tests.fakes.memory_catalog import MemoryCatalogRepository
from tests.repository.catalog_contract import CatalogContract


class TestMemoryCatalog(CatalogContract):
    @pytest.fixture
    def catalog(self) -> CatalogRepository:
        return MemoryCatalogRepository()
