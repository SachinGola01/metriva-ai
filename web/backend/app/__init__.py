"""MetrivaAI Web Platform FastAPI backend package."""

from __future__ import annotations

from web.backend.app.config import BackendSettings
from web.backend.app.main import create_backend_app
from web.backend.app.services import WebPlatformService

__all__ = [
    "BackendSettings",
    "WebPlatformService",
    "create_backend_app",
]
