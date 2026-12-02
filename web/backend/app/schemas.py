"""Validated Pydantic v2 HTTP request and response schemas for `/api/v1`."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from metriva.core.models import MetrivaDomainModel
from metriva.storage import (
    JobLifecycleStatus,
    RegisteredDatasetRecord,
    RegisteredModelRecord,
    WebAuditRecord,
    WebComparisonRecord,
    WebExecutionMode,
)


class CreateModelRequest(MetrivaDomainModel):
    """Register a local or uploaded model reference without loading untrusted weights."""

    name: str | None = None
    domain: str = "tabular"
    framework: str | None = None
    local_path: str | None = None
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    trust_model: bool = False
    artifact_format: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CreateDatasetRequest(MetrivaDomainModel):
    """Register a local or uploaded dataset reference with schema validation."""

    name: str | None = None
    domain: str = "tabular"
    local_path: str | None = None
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    target_column: str | None = None
    timestamp_column: str | None = None
    text_column: str | None = None
    dataset_format: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CreateAuditRequest(MetrivaDomainModel):
    """Start an asynchronous model audit in LOCAL_FIRST or opt-in SERVER mode."""

    model_id: str
    dataset_id: str
    current_dataset_id: str | None = None
    execution_mode: WebExecutionMode | None = None
    domain: str | None = None
    task_type: str | None = None
    audit_mode: Literal["auto", "labelled", "unlabelled"] = "auto"
    target_column: str | None = None
    timestamp_column: str | None = None
    text_column: str | None = None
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


class CreateComparisonRequest(MetrivaDomainModel):
    """Compare two or more registered models on a registered dataset."""

    model_ids: list[str] = Field(min_length=2, max_length=20)
    dataset_id: str
    execution_mode: WebExecutionMode | None = None
    task_type: str | None = None
    target_column: str | None = None
    primary_metric: str | None = None
    trust_model: bool = False
    seed: int = Field(default=42, ge=0)


class RegisterAgentRequest(MetrivaDomainModel):
    """Register or pair a Local Agent instance with the Web Backend."""

    agent_id: str | None = None
    name: str = "metriva-local-agent"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    base_url: str | None = None
    pairing_secret: str | None = None
    bearer_token: str | None = None
    approved_roots: list[str] = Field(default_factory=list)
    agent_version: str = "0.1.0"
    platform: str = "unknown"


class HeartbeatAgentRequest(MetrivaDomainModel):
    """Update Local Agent liveness heartbeat timestamp."""

    agent_id: str
    status: str = "online"
    active_jobs: int = Field(default=0, ge=0)


class PaginatedModelsResponse(MetrivaDomainModel):
    """Paginated model registry response."""

    items: list[RegisteredModelRecord]
    total: int
    limit: int
    offset: int


class PaginatedDatasetsResponse(MetrivaDomainModel):
    """Paginated dataset registry response."""

    items: list[RegisteredDatasetRecord]
    total: int
    limit: int
    offset: int


class PaginatedAuditsResponse(MetrivaDomainModel):
    """Paginated audit history response."""

    items: list[WebAuditRecord]
    total: int
    limit: int
    offset: int


class AuditStatusResponse(MetrivaDomainModel):
    """Lightweight polling status payload for an active or terminal audit."""

    audit_id: str
    status: JobLifecycleStatus
    progress_pct: float
    current_stage: str
    execution_mode: WebExecutionMode
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class AgentStatusResponse(MetrivaDomainModel):
    """Public agent status view with zero plaintext credentials."""

    connected: bool
    agent_id: str | None = None
    name: str | None = None
    base_url: str | None = None
    status: str = "disconnected"
    approved_roots: list[str] = Field(default_factory=list)
    agent_version: str | None = None
    platform: str | None = None
    last_heartbeat_at: datetime | None = None
    execution_mode_default: WebExecutionMode = WebExecutionMode.LOCAL_FIRST
    server_execution_enabled: bool = False


class AgentUploadSessionResponse(MetrivaDomainModel):
    """Ephemeral localhost session descriptor enabling direct browser-to-agent upload."""

    agent_id: str
    base_url: str
    access_token: str
    max_model_size_mb: int = 500
    max_dataset_size_mb: int = 100
    approved_roots: list[str] = Field(default_factory=list)
    execution_mode: WebExecutionMode = WebExecutionMode.LOCAL_FIRST


class DashboardOverviewResponse(MetrivaDomainModel):
    """Real aggregated dashboard metrics derived strictly from persisted audit records."""

    total_audits: int = 0
    successful_audits: int = 0
    failed_audits: int = 0
    active_audits: int = 0
    average_health_score: float | None = None
    total_models: int = 0
    total_datasets: int = 0
    recent_audits: list[WebAuditRecord] = Field(default_factory=list)
    recent_comparisons: list[WebComparisonRecord] = Field(default_factory=list)
    recent_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    agent_status: AgentStatusResponse


class PrepareInspectRequest(MetrivaDomainModel):
    """Inspect a registered dataset for quality issues, model compatibility, and repair steps."""

    model_id: str | None = None
    trust_model: bool = False
    domain: str | None = None
    target_column: str | None = None
    time_column: str | None = None
    mode: str = "assisted"
    preparation_config: dict[str, Any] = Field(default_factory=dict)


class PrepareApplyRequest(MetrivaDomainModel):
    """Apply approved data preparation steps cleanly to produce a separate prepared dataset."""

    model_id: str | None = None
    trust_model: bool = False
    domain: str | None = None
    target_column: str | None = None
    time_column: str | None = None
    mode: str = "assisted"
    approved_step_ids: list[str] = Field(default_factory=list)
    rejected_step_ids: list[str] = Field(default_factory=list)
    preparation_config: dict[str, Any] = Field(default_factory=dict)
    export_format: str | None = None
    register_prepared: bool = True
    prepared_name: str | None = None


__all__ = [
    "AgentStatusResponse",
    "AgentUploadSessionResponse",
    "AuditStatusResponse",
    "CreateAuditRequest",
    "CreateComparisonRequest",
    "CreateDatasetRequest",
    "CreateModelRequest",
    "DashboardOverviewResponse",
    "HeartbeatAgentRequest",
    "PaginatedAuditsResponse",
    "PaginatedDatasetsResponse",
    "PaginatedModelsResponse",
    "PrepareApplyRequest",
    "PrepareInspectRequest",
    "RegisterAgentRequest",
]
