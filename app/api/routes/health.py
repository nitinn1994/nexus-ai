from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from app import __version__
from app.api.dependencies import SettingsDep

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    environment: str
    default_provider: str


@router.get("/health", response_model=HealthResponse)
async def health(settings: SettingsDep) -> HealthResponse:
    """Liveness probe. Does not call AI providers or databases (readiness comes later)."""
    return HealthResponse(
        status="ok",
        version=__version__,
        environment=settings.app_env,
        default_provider=settings.ai_provider.value,
    )
