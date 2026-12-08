from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings, load_settings
from app.main import create_app

# Env vars read by app settings. Cleared for every test so the developer's shell or
# .env can never leak into results.
_ENV_PREFIXES = (
    "OPENAI_",
    "AWS_",
    "GOOGLE_",  # incl. GOOGLE_API_KEY, GOOGLE_GENAI_*, GOOGLE_APPLICATION_CREDENTIALS
    "GEMINI_",
    "VERTEX_",
    "AZURE_",
    "AI_",
    "APP_",
    "LOG_",
    "RAG_",
)
_ENV_NAMES = {
    "MODEL_CAPABILITY_OVERRIDES",
    "ALLOWED_MODELS",
    "PROVIDER_MAX_ATTEMPTS",
    "ENABLED_PROVIDERS",
    "EMBEDDING_PROVIDER",
    "REQUEST_TIMEOUT_SECONDS",
    "DATABASE_URL",
    "DATABASE_POOL_SIZE",
    "CHAT_HISTORY_MAX_MESSAGES",
    "CHAT_HISTORY_MAX_CHARS",
    "TOOL_MAX_ITERATIONS",
    "TOOL_TIMEOUT_SECONDS",
    "TOOL_MAX_RESULT_CHARS",
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "QDRANT_TIMEOUT_SECONDS",
    "REDIS_URL",
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("NEXUS_LIVE_TESTS") == "1":
        return
    skip_live = pytest.mark.skip(reason="live cloud test; set NEXUS_LIVE_TESTS=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(autouse=True)
def clean_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live"):
        return  # live tests deliberately read real credentials from the environment
    for key in list(os.environ):
        if key.startswith(_ENV_PREFIXES) or key in _ENV_NAMES:
            monkeypatch.delenv(key)
    # Keep boto3 hermetic: botocore resolves credentials when a client is created, and without
    # these it would read ~/.aws and probe the EC2 metadata endpoint over the network.
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent/aws-config")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent/aws-credentials")


@pytest.fixture
def make_settings(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Settings]:
    """Build Settings from the given env vars only (no .env file)."""

    def _make(**env: str) -> Settings:
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return load_settings(env_file=None)

    return _make


@pytest.fixture
def settings(make_settings: Callable[..., Settings]) -> Settings:
    return make_settings(
        APP_ENV="test", AI_PROVIDER="openai", OPENAI_API_KEY="sk-test", OPENAI_MODEL="test-model"
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
