"""/api/v1/tools: the tools chat requests can enable."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.dependencies import ToolRegistryDep
from app.api.schemas.chat import ToolInfo

router = APIRouter(prefix="/api/v1/tools", tags=["tools"])


@router.get("", response_model=list[ToolInfo])
async def list_tools(tools: ToolRegistryDep) -> list[ToolInfo]:
    """Registered tools with their argument schemas. Empty without a database (the sample
    tools read the demo catalog)."""
    return [
        ToolInfo(
            name=t.name,
            description=t.description,
            parameters=t.spec().parameters,
            sensitive=t.sensitive,
        )
        for t in tools.all()
    ]
