"""Persistence domain models for Web Platform and Local Agent metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.exceptions import StorageError
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float, validate_timezone_aware


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class WebExecutionMode(str, Enum):
    """Explicit separation between Local-First execution and optional Server execution."""

    LOCAL_FIRST = "local_first"
    SERVER = "server"


class JobLifecycleStatus(str, Enum):
    """Lifecycle states for background audit and comparison executions."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RegisteredModelRecord(MetrivaDomainModel):
    """Persisted metadata record for a registered model artifact (no raw weights stored)."""

    model_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    framework: str = "unknown"
    domain: str = "tabular"
    artifact_format: str = "unknown"
    local_path: str | None = None
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    size_bytes: int = Field(default=0, ge=0)
    sha256_prefix: str | None = None
    requires_trust_opt_in: bool = False
    trust_approved: bool = False
    inspection_status: str = "inspected"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)

    @field_validator("created_at")
    @classmethod
    def _check_dt(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "created_at")


class RegisteredDatasetRecord(MetrivaDomainModel):
    """Persisted metadata record for a registered dataset (no raw rows stored)."""

    dataset_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    domain: str = "tabular"
    dataset_format: str = "csv"
    local_path: str | None = None
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    size_bytes: int = Field(default=0, ge=0)
    row_count: int | None = Field(default=None, ge=0)
    feature_count: int | None = Field(default=None, ge=0)
    feature_names: list[str] = Field(default_factory=list)
    target_column: str | None = None
    timestamp_column: str | None = None
    text_column: str | None = None
    validation_status: str = "validated"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)

    @field_validator("created_at")
    @classmethod
    def _check_dt(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "created_at")


class WebAuditRecord(MetrivaDomainModel):
    """Persisted audit lifecycle state, summary metrics, and structured report reference."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    model_id: str | None = None
    model_name: str = "model"
    dataset_id: str | None = None
    dataset_name: str | None = None
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    status: JobLifecycleStatus = JobLifecycleStatus.QUEUED
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    current_stage: str = "queued"
    domain: str = "tabular"
    task_type: str | None = None
    health_score: float | None = Field(default=None, ge=0.0, le=100.0)
    config: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    report_payload: dict[str, Any] | None = None
    report_dir: str | None = None
    error_message: str | None = None
    agent_id: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("progress_pct", "health_score")
    @classmethod
    def _check_float(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "audit_numeric")

    @field_validator("created_at")
    @classmethod
    def _check_created(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "created_at")


class WebComparisonRecord(MetrivaDomainModel):
    """Persisted multi-model comparison execution record and ranking output."""

    comparison_id: str = Field(default_factory=lambda: str(uuid4()))
    model_ids: list[str] = Field(default_factory=list)
    dataset_id: str | None = None
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    status: JobLifecycleStatus = JobLifecycleStatus.QUEUED
    winner_name: str | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] | None = None
    error_message: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    completed_at: datetime | None = None


class RegisteredAgentRecord(MetrivaDomainModel):
    """Persisted Local Agent pairing & heartbeat state (stores SHA-256 token hash only)."""

    agent_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = "metriva-local-agent"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    base_url: str = "http://127.0.0.1:8765"
    token_hash: str
    approved_roots: list[str] = Field(default_factory=list)
    status: str = "online"
    agent_version: str = "0.1.0"
    platform: str = "unknown"
    last_heartbeat_at: datetime = Field(default_factory=_utcnow)
    registered_at: datetime = Field(default_factory=_utcnow)

    @field_validator("token_hash")
    @classmethod
    def _check_hash(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) != 64:
            raise StorageError("agent token_hash must be a 64-character SHA-256 hex digest.")
        return cleaned


__all__ = [
    "JobLifecycleStatus",
    "RegisteredAgentRecord",
    "RegisteredDatasetRecord",
    "RegisteredModelRecord",
    "WebAuditRecord",
    "WebComparisonRecord",
    "WebExecutionMode",
]
