"""Pydantic v2 request and response schemas for Local Agent protocol."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from metriva.core.models import MetrivaDomainModel
from metriva.storage.models import JobLifecycleStatus, WebExecutionMode


class AgentHealthResponse(MetrivaDomainModel):
    """Health & security posture readout from the Local Agent."""

    status: str = "healthy"
    agent_id: str
    agent_name: str
    version: str
    bind_host: str
    port: int
    local_only: bool = True
    telemetry_enabled: bool = False
    approved_directory_count: int
    active_jobs: int = 0


class AgentVersionResponse(MetrivaDomainModel):
    """Version and environment capability readout."""

    agent_version: str
    metriva_version: str
    python_version: str
    platform: str
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST


class AgentPairRequest(MetrivaDomainModel):
    """Explicit pairing request establishing a short-lived local bearer session."""

    client_name: str = "metriva-web"
    pairing_secret: str
    ttl_seconds: int | None = Field(default=None, ge=30, le=86400)


class AgentPairResponse(MetrivaDomainModel):
    """Pairing acknowledgement returning bearer token for immediate in-memory session use."""

    agent_id: str
    agent_name: str
    token_id: str
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    approved_directories: list[str]
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST


class AgentHeartbeatRequest(MetrivaDomainModel):
    """Heartbeat payload tracking backend/UI connectivity."""

    client_timestamp: datetime | None = None


class AgentHeartbeatResponse(MetrivaDomainModel):
    """Heartbeat acknowledgement."""

    agent_id: str
    status: str = "online"
    active_jobs: int = 0
    heartbeat_at: datetime


class AgentInspectModelRequest(MetrivaDomainModel):
    """Request safe non-deserializing artifact inspection inside approved paths."""

    model_path: str


class AgentInspectDatasetRequest(MetrivaDomainModel):
    """Request safe schema inspection for a local dataset inside approved paths."""

    dataset_path: str
    domain: str = "tabular"
    target_column: str | None = None
    text_column: str | None = None
    timestamp_column: str | None = None


class AgentAuditSubmitRequest(MetrivaDomainModel):
    """Local audit execution request referencing approved local artifact paths."""

    audit_id: str | None = None
    model_path: str
    dataset_path: str
    model_name: str | None = None
    dataset_name: str | None = None
    domain: str = "tabular"
    task_type: str | None = None
    audit_mode: Literal["auto", "labelled", "unlabelled"] = "auto"
    target_column: str | None = None
    current_dataset_path: str | None = None
    text_column: str | None = None
    timestamp_column: str | None = None
    forecast_horizon: int | None = None
    primary_metric: str | None = None
    additional_metrics: list[str] = Field(default_factory=list)
    trust_model: bool = False
    seed: int = Field(default=42, ge=0)
    include_data_quality: bool = True
    include_evaluation: bool = True
    include_robustness: bool = True
    include_perturbation: bool = True
    include_drift: bool = True
    include_explainability: bool = True
    include_adversarial: bool = False
    include_deployment: bool = True
    include_advisor: bool = True
    include_health: bool = True
    adversarial_epsilon: float = Field(default=0.05, gt=0.0, le=1.0)
    auto_prepare: bool = False
    preparation_config: dict[str, Any] | None = None


class AgentCompareSubmitRequest(MetrivaDomainModel):
    """Local multi-model comparison request across approved model and dataset paths."""

    comparison_id: str | None = None
    model_paths: list[str] = Field(min_length=2, max_length=20)
    model_names: list[str] | None = None
    dataset_path: str
    task_type: str | None = None
    target_column: str | None = None
    primary_metric: str | None = None
    trust_model: bool = False
    seed: int = Field(default=42, ge=0)


class AgentJobStatusResponse(MetrivaDomainModel):
    """Progress and status response for a background agent job."""

    audit_id: str
    status: JobLifecycleStatus
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    current_stage: str
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class AgentJobResultResponse(MetrivaDomainModel):
    """Full audit/comparison result returned after local Core Engine completion."""

    audit_id: str
    status: JobLifecycleStatus
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    health_score: float | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    structured_report: dict[str, Any] | None = None
    raw_report: dict[str, Any] | None = None
    report_dir: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None


class AgentUploadModelResponse(MetrivaDomainModel):
    """Safe metadata returned after storing an uploaded model locally inside approved workspace."""

    resolved_path: str
    filename: str
    sanitized_filename: str
    size_bytes: int = Field(ge=0)
    detected_format: str
    inferred_framework: str = "unknown"
    candidate_frameworks: list[str] = Field(default_factory=list)
    missing_dependencies: list[str] = Field(default_factory=list)
    requires_trust_opt_in: bool = True
    sha256_prefix: str | None = None
    warnings: list[str] = Field(default_factory=list)
    overwritten: bool = False


class AgentUploadDatasetResponse(MetrivaDomainModel):
    """Safe metadata and bounded schema preview after saving an uploaded dataset locally."""

    resolved_path: str
    filename: str
    sanitized_filename: str
    domain: str = "tabular"
    dataset_format: str = "csv"
    size_bytes: int = Field(ge=0)
    row_count: int | None = None
    feature_count: int | None = None
    feature_names: list[str] = Field(default_factory=list)
    available_columns: list[str] = Field(default_factory=list)
    suggested_target_column: str | None = None
    suggested_target_reason: str | None = None
    timestamp_column: str | None = None
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    overwritten: bool = False


class AgentPrepareInspectRequest(MetrivaDomainModel):
    """Local dataset profiling, compatibility analysis, and preparation plan request."""

    dataset_path: str
    model_path: str | None = None
    trust_model: bool = False
    domain: str = "tabular"
    target_column: str | None = None
    time_column: str | None = None
    mode: str = "assisted"
    preparation_config: dict[str, Any] = Field(default_factory=dict)


class AgentPrepareApplyRequest(MetrivaDomainModel):
    """Local non-mutating preparation execution request returning saved copy metadata."""

    dataset_path: str
    model_path: str | None = None
    trust_model: bool = False
    domain: str = "tabular"
    target_column: str | None = None
    time_column: str | None = None
    mode: str = "assisted"
    approved_step_ids: list[str] = Field(default_factory=list)
    rejected_step_ids: list[str] = Field(default_factory=list)
    preparation_config: dict[str, Any] = Field(default_factory=dict)
    export_format: str | None = None
    export_stem: str | None = None


__all__ = [
    "AgentAuditSubmitRequest",
    "AgentCompareSubmitRequest",
    "AgentHealthResponse",
    "AgentHeartbeatRequest",
    "AgentHeartbeatResponse",
    "AgentInspectDatasetRequest",
    "AgentInspectModelRequest",
    "AgentJobResultResponse",
    "AgentJobStatusResponse",
    "AgentPairRequest",
    "AgentPairResponse",
    "AgentPrepareApplyRequest",
    "AgentPrepareInspectRequest",
    "AgentUploadDatasetResponse",
    "AgentUploadModelResponse",
    "AgentVersionResponse",
]
