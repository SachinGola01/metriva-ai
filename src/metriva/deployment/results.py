"""Structured JSON-safe Pydantic v2 contracts for Deployment Readiness & Performance."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.benchmarking.results import EnvironmentSnapshot, LatencyStats
from metriva.core.enums import SeverityLevel
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.deployment.config import (
    CompatibilityStatus,
    ConstraintStatus,
    DeploymentConstraints,
    DeploymentWeights,
    ReadinessStatus,
)

if TYPE_CHECKING:
    from metriva.reporting import (
        ReportConfig,
        ReportDashboard,
        ReportExportFormat,
    )


def _opt_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, name)


class LatencyAssessmentReport(MetrivaDomainModel):
    """Structured cold/warm inference latency report reusing LatencyStats."""

    executed: bool = False
    single_sample: LatencyStats | None = None
    batch: LatencyStats | None = None
    cold_start_ms: float | None = Field(default=None, ge=0.0)
    warm_single_mean_ms: float | None = Field(default=None, ge=0.0)
    model_load_time_ms: float | None = Field(default=None, ge=0.0)
    failed: bool = False
    failure_reason: str | None = None
    limitations: list[str] = Field(default_factory=list)

    @field_validator("cold_start_ms", "warm_single_mean_ms", "model_load_time_ms")
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "latency_assessment_ms")


class ThroughputAssessmentReport(MetrivaDomainModel):
    """Measured single-sample and batch prediction throughput (warm-up excluded)."""

    single_samples_per_sec: float | None = Field(default=None, ge=0.0)
    single_predictions_per_sec: float | None = Field(default=None, ge=0.0)
    batch_samples_per_sec: float | None = Field(default=None, ge=0.0)
    batch_predictions_per_sec: float | None = Field(default=None, ge=0.0)
    single_sample_count: int | None = Field(default=None, ge=0)
    batch_sample_count: int | None = Field(default=None, ge=0)
    single_elapsed_ms: float | None = Field(default=None, ge=0.0)
    batch_elapsed_ms: float | None = Field(default=None, ge=0.0)
    methodology: str = (
        "Measured using monotonic perf_counter after warm-up passes; zero fabrication."
    )
    failed_runs: list[str] = Field(default_factory=list)

    @field_validator(
        "single_samples_per_sec",
        "single_predictions_per_sec",
        "batch_samples_per_sec",
        "batch_predictions_per_sec",
        "single_elapsed_ms",
        "batch_elapsed_ms",
    )
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "throughput_metric")


class BatchSweepEntry(MetrivaDomainModel):
    """Measured latency, throughput, and status for one requested batch size."""

    requested_batch_size: int = Field(ge=1)
    effective_batch_size: int = Field(ge=1)
    succeeded: bool = True
    mean_latency_ms: float | None = Field(default=None, ge=0.0)
    p95_latency_ms: float | None = Field(default=None, ge=0.0)
    samples_per_sec: float | None = Field(default=None, ge=0.0)
    predictions_per_sec: float | None = Field(default=None, ge=0.0)
    elapsed_ms: float | None = Field(default=None, ge=0.0)
    error: str | None = None

    @field_validator(
        "mean_latency_ms",
        "p95_latency_ms",
        "samples_per_sec",
        "predictions_per_sec",
        "elapsed_ms",
    )
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "batch_sweep_metric")


class BatchSweepReport(MetrivaDomainModel):
    """Multi-batch scaling analysis identifying practical optimal batch size ranges."""

    tested_batch_sizes: list[int] = Field(default_factory=list)
    entries: list[BatchSweepEntry] = Field(default_factory=list)
    optimal_throughput_batch_size: int | None = None
    lowest_latency_batch_size: int | None = None
    recommended_batch_range: tuple[int, int] | None = None
    failed_batch_sizes: dict[int, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class CPUUtilizationReport(MetrivaDomainModel):
    """Measured CPU cores, process CPU time, and optional utilization."""

    cpu_count: int | None = Field(default=None, ge=1)
    process_cpu_time_seconds: float | None = Field(default=None, ge=0.0)
    wall_time_seconds: float | None = Field(default=None, ge=0.0)
    cpu_utilization_pct: float | None = Field(default=None, ge=0.0)
    measurement_method: str = "unavailable"
    limitations: list[str] = Field(default_factory=list)

    @field_validator("process_cpu_time_seconds", "wall_time_seconds", "cpu_utilization_pct")
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "cpu_metric")


class MemoryProfileReport(MetrivaDomainModel):
    """Process-level RSS before/after/peak and Python tracemalloc allocations."""

    rss_before_mb: float | None = Field(default=None, ge=0.0)
    rss_after_mb: float | None = Field(default=None, ge=0.0)
    peak_rss_mb: float | None = Field(default=None, ge=0.0)
    rss_delta_mb: float | None = Field(default=None, ge=0.0)
    tracemalloc_peak_kb: float | None = Field(default=None, ge=0.0)
    measurement_method: str = "unavailable"
    limitations: list[str] = Field(default_factory=list)

    @field_validator(
        "rss_before_mb",
        "rss_after_mb",
        "peak_rss_mb",
        "rss_delta_mb",
        "tracemalloc_peak_kb",
    )
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "memory_metric")


class GPUProfileReport(MetrivaDomainModel):
    """Honest GPU hardware availability vs active model GPU execution telemetry."""

    gpu_available: bool = False
    gpu_used_by_model: bool = False
    gpu_measured: bool = False
    device_name: str | None = None
    memory_allocated_mb: float | None = Field(default=None, ge=0.0)
    memory_total_mb: float | None = Field(default=None, ge=0.0)
    utilization_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    unavailable_reason: str | None = None
    limitations: list[str] = Field(default_factory=list)

    @field_validator("memory_allocated_mb", "memory_total_mb", "utilization_pct")
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "gpu_metric")


class ResourceProfileReport(MetrivaDomainModel):
    """Combined CPU, memory, and GPU profiling bundle."""

    cpu: CPUUtilizationReport
    memory: MemoryProfileReport
    gpu: GPUProfileReport


class ConcurrencyTestReport(MetrivaDomainModel):
    """Bounded concurrent inference benchmark and thread-safety outcome."""

    requested: bool = False
    executed: bool = False
    supported: bool = False
    strategy: str = "sequential_only"
    num_workers: int = Field(default=0, ge=0)
    concurrent_requests: int = Field(default=0, ge=0)
    total_requests: int = Field(default=0, ge=0)
    completed_requests: int = Field(default=0, ge=0)
    failed_requests: int = Field(default=0, ge=0)
    elapsed_seconds: float | None = Field(default=None, ge=0.0)
    throughput_requests_per_sec: float | None = Field(default=None, ge=0.0)
    mean_latency_ms: float | None = Field(default=None, ge=0.0)
    p95_latency_ms: float | None = Field(default=None, ge=0.0)
    error_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)

    @field_validator(
        "elapsed_seconds",
        "throughput_requests_per_sec",
        "mean_latency_ms",
        "p95_latency_ms",
        "error_rate",
    )
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "concurrency_metric")


class ArtifactAnalysisReport(MetrivaDomainModel):
    """Safe, non-deserializing artifact inspection summary."""

    available: bool = False
    artifact_path: str | None = None
    detected_format: str = "unknown"
    size_bytes: int | None = Field(default=None, ge=0)
    size_mb: float | None = Field(default=None, ge=0.0)
    sha256_prefix: str | None = None
    requires_trust_opt_in: bool | None = None
    is_safe_declarative_format: bool | None = None
    candidate_frameworks: list[str] = Field(default_factory=list)
    missing_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)

    @field_validator("size_mb")
    @classmethod
    def _check_opt(cls, value: float | None) -> float | None:
        return _opt_finite(value, "artifact_size_mb")


class EnvironmentCompatibilityReport(MetrivaDomainModel):
    """Offline runtime environment snapshot and dependency compatibility assessment."""

    environment: EnvironmentSnapshot
    metriva_version: str
    framework: str
    adapter_name: str
    installed_package_versions: dict[str, str] = Field(default_factory=dict)
    missing_required_packages: list[str] = Field(default_factory=list)
    compatibility_status: CompatibilityStatus = CompatibilityStatus.UNKNOWN
    compatibility_rationale: str = ""
    warnings: list[str] = Field(default_factory=list)


class DeploymentConstraintResult(MetrivaDomainModel):
    """Itemized outcome of one hard constraint or soft preference."""

    constraint_name: str
    is_hard: bool = True
    required_threshold: str
    measured_value: float | str | None = None
    status: ConstraintStatus
    explanation: str


class DeploymentDimensionScore(MetrivaDomainModel):
    """Normalized 0-100 score and effective weight for one operational readiness dimension."""

    dimension: str
    available: bool
    score: float | None = Field(default=None, ge=0.0, le=100.0)
    configured_weight: float = Field(ge=0.0)
    effective_weight: float = Field(ge=0.0)
    weighted_contribution: float | None = Field(default=None, ge=0.0, le=100.0)
    evidence: list[str] = Field(default_factory=list)
    explanation: str
    unavailable_reason: str | None = None

    @field_validator("score", "configured_weight", "effective_weight", "weighted_contribution")
    @classmethod
    def _check_floats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "deployment_dimension_score")


class DeploymentBottleneckFinding(MetrivaDomainModel):
    """Evidence-backed operational bottleneck or deployment blocker."""

    finding_id: str
    category: str
    severity: SeverityLevel
    title: str
    description: str
    evidence: list[str] = Field(default_factory=list)
    related_constraint: str | None = None


class DeploymentRecommendation(MetrivaDomainModel):
    """Prioritized operational improvement action grounded in deployment telemetry."""

    recommendation_id: str
    priority: SeverityLevel
    title: str
    reason: str
    evidence: list[str] = Field(default_factory=list)
    suggested_action: str
    expected_benefit: str
    related_constraint_or_finding: str


class DeploymentAssessmentResult(MetrivaDomainModel):
    """Complete JSON-safe result contract emitted by DeploymentReadinessEngine."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    model_name: str
    framework: str
    artifact: ArtifactAnalysisReport
    latency: LatencyAssessmentReport
    throughput: ThroughputAssessmentReport
    batch_sweep: BatchSweepReport
    resources: ResourceProfileReport
    concurrency: ConcurrencyTestReport
    environment: EnvironmentCompatibilityReport
    constraints: DeploymentConstraints
    constraint_results: list[DeploymentConstraintResult] = Field(default_factory=list)
    soft_preference_results: list[DeploymentConstraintResult] = Field(default_factory=list)
    dimension_scores: dict[str, DeploymentDimensionScore] = Field(default_factory=dict)
    dimension_weights: DeploymentWeights
    effective_weights: dict[str, float] = Field(default_factory=dict)
    readiness_score: float | None = Field(default=None, ge=0.0, le=100.0)
    score_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    evaluated_dimension_count: int = Field(default=0, ge=0)
    total_dimension_count: int = Field(default=7, ge=1)
    readiness_status: ReadinessStatus
    diagnosis_rationale: str
    bottleneck_findings: list[DeploymentBottleneckFinding] = Field(default_factory=list)
    recommendations: list[DeploymentRecommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    unsupported_capabilities: dict[str, str] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    assessed_at: datetime

    @field_validator("readiness_score", "score_coverage", "duration_seconds")
    @classmethod
    def _check_scalars(cls, value: float | None) -> float | None:
        return _opt_finite(value, "deployment_result_scalar")

    @field_validator("assessed_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "assessed_at")

    def summary(self) -> str:
        """Return a readable multi-line operational readiness summary."""
        score_str = (
            f"{self.readiness_score:.1f}/100"
            if self.readiness_score is not None
            else "INCONCLUSIVE"
        )
        lines = [
            f"DeploymentAssessmentResult | model={self.model_name} ({self.framework}) | "
            f"status={self.readiness_status.value.upper()} | score={score_str} "
            f"(coverage={self.score_coverage * 100:.0f}%)",
            f"  Diagnosis: {self.diagnosis_rationale}",
        ]
        if self.latency.single_sample is not None:
            ss = self.latency.single_sample
            lines.append(
                f"  Single Latency: mean={ss.mean_ms:.3f}ms | p95={ss.p95_ms}ms"
            )
        if self.latency.batch is not None:
            bs = self.latency.batch
            lines.append(
                f"  Batch Latency (n={bs.sample_count}): mean={bs.mean_ms:.3f}ms | "
                f"throughput={bs.throughput_samples_per_sec:.1f} samples/s"
            )
        lines.append(
            f"  Environment: {self.environment.compatibility_status.value} | "
            f"Bottlenecks={len(self.bottleneck_findings)} | "
            f"Recommendations={len(self.recommendations)}"
        )
        return "\n".join(lines)

    def show(
        self,
        *,
        output_path: str | Path | None = None,
        overwrite: bool = False,
        open_browser: bool | None = None,
        config: ReportConfig | None = None,
    ) -> ReportDashboard:
        """Render an interactive Phase 12 dashboard for this deployment assessment."""
        from metriva.reporting import ReportingEngine

        return ReportingEngine().show(
            self,
            output_path=output_path,
            overwrite=overwrite,
            open_browser=open_browser,
            config=config,
        )

    def export(
        self,
        output_path: str | Path,
        *,
        format: ReportExportFormat | str = "html",
        overwrite: bool = False,
        title: str | None = None,
        structured_json: bool = False,
        csv_table: str | None = None,
        config: ReportConfig | None = None,
    ) -> Path:
        """Export this deployment assessment report to HTML, PDF, JSON, CSV, or human text."""
        from metriva.reporting import ReportingEngine

        _rendered, saved = ReportingEngine().export(
            self,
            output_path=output_path,
            format=format,
            overwrite=overwrite,
            title=title,
            structured_json=structured_json,
            csv_table=csv_table,
            config=config,
        )
        assert saved is not None
        return saved


__all__ = [
    "ArtifactAnalysisReport",
    "BatchSweepEntry",
    "BatchSweepReport",
    "CPUUtilizationReport",
    "ConcurrencyTestReport",
    "DeploymentAssessmentResult",
    "DeploymentBottleneckFinding",
    "DeploymentConstraintResult",
    "DeploymentDimensionScore",
    "DeploymentRecommendation",
    "EnvironmentCompatibilityReport",
    "GPUProfileReport",
    "LatencyAssessmentReport",
    "MemoryProfileReport",
    "ResourceProfileReport",
    "ThroughputAssessmentReport",
]
