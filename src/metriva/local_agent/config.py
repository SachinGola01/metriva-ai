"""Configuration contract for the local-first MetrivaAI Local Agent."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator

from metriva.core.constants import DEFAULT_MAX_MODEL_SIZE_MB
from metriva.core.models import MetrivaDomainModel
from metriva.security import (
    DEFAULT_ALLOWED_ORIGINS,
    expand_loopback_origins,
    normalize_approved_roots,
    validate_agent_bind_host,
)


class LocalAgentConfig(MetrivaDomainModel):
    """Strict local-first security and runtime configuration for MetrivaAI Local Agent."""

    agent_name: str = "metriva-local-agent"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    allow_non_loopback: bool = False
    approved_directories: list[Path] = Field(default_factory=lambda: [Path.cwd().resolve()])
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "[::1]", "testserver"]
    )
    allowed_origins: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_ORIGINS))
    token_ttl_seconds: int = Field(default=3600, ge=30, le=86400)
    max_workers: int = Field(default=2, ge=1, le=8)
    max_model_size_mb: int = Field(default=DEFAULT_MAX_MODEL_SIZE_MB, ge=1)
    max_dataset_size_mb: int = Field(default=100, ge=1, le=2048)
    upload_subdir: str = ".metriva_uploads"
    trust_pickle_default: bool = False
    telemetry_enabled: bool = False
    storage_db_path: Path = Field(default_factory=lambda: Path(".metriva/agent_state.db"))
    report_output_dir: Path = Field(default_factory=lambda: Path(".metriva/agent_reports"))

    @field_validator("host")
    @classmethod
    def _check_bind_host(cls, value: str, info: object) -> str:
        # allow_non_loopback may appear in data; re-checked in model_post_init too
        _ = info
        return value.strip()

    def model_post_init(self, __context: object) -> None:
        validate_agent_bind_host(self.host, allow_non_loopback=self.allow_non_loopback)
        normalized = normalize_approved_roots(self.approved_directories)
        object.__setattr__(self, "approved_directories", list(normalized))
        object.__setattr__(
            self, "allowed_origins", expand_loopback_origins(self.allowed_origins)
        )


__all__ = ["LocalAgentConfig"]
