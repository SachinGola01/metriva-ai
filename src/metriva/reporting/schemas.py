"""Structured, JSON-safe Pydantic v2 report, chart, and history contracts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field, field_validator

from metriva._version import __version__
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float, validate_timezone_aware

REPORT_SCHEMA_VERSION = "1.0.0"


def _opt_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, name)


class VisualizationStatus(str, Enum):
    """Availability status of an individual visualization card."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class ChartSpec(MetrivaDomainModel):
    """Validated data contract for a single chart or explicit unavailability placeholder."""

    chart_id: str
    chart_type: Literal[
        "gauge",
        "bar",
        "grouped_bar",
        "heatmap",
        "line",
        "scatter",
    ]
    title: str
    subtitle: str | None = None
    section_id: str
    status: VisualizationStatus = VisualizationStatus.AVAILABLE
    unavailable_reason: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    labels: list[str] = Field(default_factory=list)
    series: list[dict[str, Any]] = Field(default_factory=list)
    matrix: list[list[float]] | None = None
    matrix_labels: list[str] = Field(default_factory=list)
    value: float | None = None
    min_value: float | None = None
    max_value: float | None = None
    thresholds: dict[str, float] = Field(default_factory=dict)
    legend: list[str] = Field(default_factory=list)
    explanation: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("value", "min_value", "max_value")
    @classmethod
    def _check_opt_float(cls, value: float | None) -> float | None:
        return _opt_finite(value, "chart_scalar")


class ReportMetadata(MetrivaDomainModel):
    """Canonical metadata attached to every structured audit or comparison report."""

    report_id: str = Field(default_factory=lambda: str(uuid4()))
    schema_version: str = REPORT_SCHEMA_VERSION
    metriva_version: str = __version__
    report_kind: Literal["audit", "comparison"] = "audit"
    title: str = "MetrivaAI Report"
    generated_at: datetime
    redacted: bool = True
    source_types: list[str] = Field(default_factory=list)

    @field_validator("generated_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "generated_at")


class ExecutiveSummaryBlock(MetrivaDomainModel):
    """Non-technical & executive decision summary anchored in measured report facts."""

    model_name: str
    audit_id: str
    audit_timestamp: datetime | None = None
    task_type: str = "unknown"
    domain: str = "tabular"
    framework: str = "unknown"
    overall_health_score: float | None = Field(default=None, ge=0.0, le=100.0)
    health_status: str = "inconclusive"
    score_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    evaluated_dimension_count: int = Field(default=0, ge=0)
    total_dimension_count: int = Field(default=6, ge=1)
    critical_findings_count: int = Field(default=0, ge=0)
    high_findings_count: int = Field(default=0, ge=0)
    total_findings_count: int = Field(default=0, ge=0)
    recommendation_count: int = Field(default=0, ge=0)
    deployment_readiness: str = "Inconclusive — insufficient operational evidence"
    plain_language_summary: str = ""
    key_highlights: list[str] = Field(default_factory=list)
    key_risks: list[str] = Field(default_factory=list)

    @field_validator("overall_health_score", "score_coverage")
    @classmethod
    def _check_exec_floats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "executive_summary_float")


class StructuredAuditReport(MetrivaDomainModel):
    """Unified Phase 12 structured audit report contract across Sections A-K and Charts."""

    metadata: ReportMetadata
    executive_summary: ExecutiveSummaryBlock
    health: dict[str, Any] = Field(default_factory=dict)
    performance: dict[str, Any] = Field(default_factory=dict)
    data_quality: dict[str, Any] = Field(default_factory=dict)
    generalization: dict[str, Any] = Field(default_factory=dict)
    robustness: dict[str, Any] = Field(default_factory=dict)
    drift: dict[str, Any] = Field(default_factory=dict)
    explainability: dict[str, Any] = Field(default_factory=dict)
    advisor: dict[str, Any] = Field(default_factory=dict)
    deployment: dict[str, Any] = Field(default_factory=dict)
    data_preparation: dict[str, Any] = Field(default_factory=dict)
    universal: dict[str, Any] = Field(default_factory=dict)
    limitations: dict[str, Any] = Field(default_factory=dict)
    visualizations: list[ChartSpec] = Field(default_factory=list)
    source_payload: dict[str, Any] = Field(default_factory=dict)


class StructuredComparisonReport(MetrivaDomainModel):
    """Unified Phase 12 structured multi-model comparison report contract."""

    metadata: ReportMetadata
    comparison_id: str
    compared_at: datetime | None = None
    task_type: str
    primary_metric: str
    ranking_mode: str
    model_names: list[str] = Field(default_factory=list)
    ranking_weights: dict[str, float] = Field(default_factory=dict)
    effective_weights: dict[str, float] = Field(default_factory=dict)
    ranking: list[dict[str, Any]] = Field(default_factory=list)
    metric_table: list[dict[str, Any]] = Field(default_factory=list)
    generalization_rows: list[dict[str, Any]] = Field(default_factory=list)
    robustness_rows: list[dict[str, Any]] = Field(default_factory=list)
    benchmark_rows: list[dict[str, Any]] = Field(default_factory=list)
    constraint_results: dict[str, Any] = Field(default_factory=dict)
    recommendation: dict[str, Any] = Field(default_factory=dict)
    tradeoffs: list[str] = Field(default_factory=list)
    unsupported_capabilities: dict[str, list[str]] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    visualizations: list[ChartSpec] = Field(default_factory=list)
    source_payload: dict[str, Any] = Field(default_factory=dict)


class AuditHistoryEntry(MetrivaDomainModel):
    """Lightweight metadata entry stored in local audit history index."""

    history_id: str
    audit_id: str
    recorded_at: datetime
    audited_at: datetime | None = None
    report_version: str = REPORT_SCHEMA_VERSION
    metriva_version: str = __version__
    report_kind: Literal["audit", "comparison"] = "audit"
    model_name: str = "unknown_model"
    task_type: str = "unknown"
    domain: str = "tabular"
    framework: str = "unknown"
    overall_health_score: float | None = Field(default=None, ge=0.0, le=100.0)
    health_status: str = "inconclusive"
    score_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    primary_metric: str | None = None
    primary_metric_value: float | None = None
    critical_findings_count: int = Field(default=0, ge=0)
    recommendation_count: int = Field(default=0, ge=0)
    payload_file: str

    @field_validator("recorded_at")
    @classmethod
    def _check_rec_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "recorded_at")

    @field_validator("overall_health_score", "score_coverage", "primary_metric_value")
    @classmethod
    def _check_hist_floats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "history_scalar")


class HistoricalMetricDelta(MetrivaDomainModel):
    """Delta between two historical audit runs for one numeric indicator."""

    metric_name: str
    baseline_value: float | None = None
    current_value: float | None = None
    delta: float | None = None

    @field_validator("baseline_value", "current_value", "delta")
    @classmethod
    def _check_delta_floats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "historical_delta")


class AuditHistoryComparison(MetrivaDomainModel):
    """Comparison summary between two locally stored historical audit reports."""

    baseline_history_id: str
    current_history_id: str
    model_names: tuple[str, str]
    task_types: tuple[str, str]
    compatible: bool = True
    health_score_delta: float | None = None
    metric_deltas: list[HistoricalMetricDelta] = Field(default_factory=list)
    recommendation_count_delta: int = 0
    critical_findings_delta: int = 0
    notes: list[str] = Field(default_factory=list)

    @field_validator("health_score_delta")
    @classmethod
    def _check_hdelta(cls, value: float | None) -> float | None:
        return _opt_finite(value, "health_score_delta")


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "AuditHistoryComparison",
    "AuditHistoryEntry",
    "ChartSpec",
    "ExecutiveSummaryBlock",
    "HistoricalMetricDelta",
    "ReportMetadata",
    "StructuredAuditReport",
    "StructuredComparisonReport",
    "VisualizationStatus",
]
