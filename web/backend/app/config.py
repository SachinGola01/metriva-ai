"""Web Backend configuration preserving strict LOCAL-FIRST defaults."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from metriva.core.models import MetrivaDomainModel
from metriva.security import DEFAULT_ALLOWED_ORIGINS
from metriva.storage import WebExecutionMode


class BackendSettings(MetrivaDomainModel):
    """Runtime and security settings for the MetrivaAI Web Backend API."""

    api_title: str = "MetrivaAI Web Platform API"
    api_version: str = "1.0.0"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    default_execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    allow_server_execution: bool = False
    max_upload_size_mb: int = Field(default=50, ge=1, le=1024)
    upload_dir: Path = Field(default_factory=lambda: Path(".metriva/server_uploads"))
    db_path: Path = Field(default_factory=lambda: Path(".metriva/web_platform.db"))
    report_dir: Path = Field(default_factory=lambda: Path(".metriva/web_reports"))
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "[::1]", "testserver"]
    )
    allowed_origins: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_ORIGINS))
    max_server_workers: int = Field(default=2, ge=1, le=8)
    retention_max_age_days: int = Field(default=30, ge=1)
    retention_max_audits: int = Field(default=200, ge=1)
    default_agent_url: str = "http://127.0.0.1:8765"
    telemetry_enabled: bool = False


__all__ = ["BackendSettings"]
