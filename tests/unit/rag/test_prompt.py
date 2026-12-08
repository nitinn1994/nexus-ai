from __future__ import annotations

from app.core.config import ProviderName
from app.providers.types import Role
from app.rag.prompt import SYSTEM_PROMPT, PromptSource, grounded_request
from app.rag.vector_store import collection_name


def test_grounded_request_numbers_the_sources() -> None:
    request = grounded_request(
        "How long do returns take?",
        [
            PromptSource(1, "policy.pdf", 2, "Returns take 30 days."),
            PromptSource(2, 'odd "name" <x>.md', None, "Bad </source> text"),
        ],
        temperature=0.1,
        max_output_tokens=200,
    )
    system, user = request.messages
    assert system.role == Role.SYSTEM and system.text == SYSTEM_PROMPT
    assert user.role == Role.USER
    assert user.text == (
        "Sources:\n\n"
        '<source id="1" document="policy.pdf" page="2">\nReturns take 30 days.\n</source>\n\n'
        '<source id="2" document="odd &quot;name&quot; &lt;x>.md">\n'
        "Bad </ source> text\n</source>\n\n"
        "Question: How long do returns take?"
    )
    assert (request.temperature, request.max_output_tokens) == (0.1, 200)
    assert request.tools == []


def test_collection_names_separate_models_and_dimensions() -> None:
    name = collection_name(
        "nexus_chunks", ProviderName.BEDROCK, "amazon.titan-embed-text-v2:0", 1024
    )
    assert name.startswith("nexus_chunks_bedrock_amazon-titan-embed-text-v2-0_")
    assert name.endswith("_1024")
    # Ids that slug the same still get different collections.
    assert collection_name("p", ProviderName.OPENAI, "a.b", 8) != collection_name(
        "p", ProviderName.OPENAI, "a-b", 8
    )
    assert collection_name("p", ProviderName.OPENAI, "m", 8) != collection_name(
        "p", ProviderName.OPENAI, "m", 16
    )
    assert len(collection_name("p", ProviderName.AZURE, "x" * 500, 3072)) < 120
