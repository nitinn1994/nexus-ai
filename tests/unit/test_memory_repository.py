from __future__ import annotations

import pytest

from app.repositories.conversations import ConversationRepository
from tests.fakes.memory_conversations import MemoryConversationRepository
from tests.repository.contract import RepositoryContract


class TestMemoryRepository(RepositoryContract):
    @pytest.fixture
    def repo(self) -> ConversationRepository:
        return MemoryConversationRepository()
