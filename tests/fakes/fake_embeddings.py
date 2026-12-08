"""A deterministic EmbeddingProvider: hashed bag of words.

Texts that share words get similar vectors, so retrieval in tests behaves like real semantic
search for simple word overlap, without any network call.
"""

from __future__ import annotations

import hashlib
import re

from app.core.config import ProviderName
from app.providers.base import EmbeddingInputType
from app.providers.types import EmbeddingResult, Usage

_WORDS = re.compile(r"[a-z0-9]+")


def hashed_vector(text: str, dimension: int) -> list[float]:
    vector = [0.0] * dimension
    for word in _WORDS.findall(text.lower()):
        bucket = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % dimension
        vector[bucket] += 1.0
    if not any(vector):
        vector[0] = 1.0  # cosine needs a non-zero vector
    return vector


class FakeEmbeddingProvider:
    def __init__(
        self,
        name: ProviderName = ProviderName.OPENAI,
        model: str = "fake-embed",
        dimension: int = 64,
    ) -> None:
        self.name = name
        self.model = model
        self.dimension = dimension
        self.calls: list[tuple[list[str], EmbeddingInputType]] = []
        self.fail_with: Exception | None = None

    async def embed(
        self, texts: list[str], *, input_type: EmbeddingInputType = "document"
    ) -> EmbeddingResult:
        self.calls.append((list(texts), input_type))
        if self.fail_with is not None:
            raise self.fail_with
        tokens = sum(len(_WORDS.findall(t.lower())) for t in texts)
        return EmbeddingResult(
            provider=self.name,
            model=self.model,
            vectors=[hashed_vector(t, self.dimension) for t in texts],
            usage=Usage(input_tokens=tokens, total_tokens=tokens),
        )

    async def aclose(self) -> None:
        pass
