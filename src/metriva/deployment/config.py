"""Configuration contracts, constraints, weights, and enums for Deployment Readiness."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, field_validator, model_validator

from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float


def _opt_pos_float(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    val = validate_finite_float(value, name)
    if val < 0.0:
        raise ValueError(f"Field '{name}' must be >= 0 (got {val}).")
    return val


class ReadinessStatus(str, Enum):
    """Canonical production deployment diagnosis outcomes."""

    READY = "ready"
    READY_WITH_WARNINGS = "ready_with_warnings"
    NOT_READY = "not_ready"
    INCONCLUSIVE = "inconclusive"


class ConstraintStatus(str, Enum):
    """Evaluation status of a single deployment constraint or soft preference."""

    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


class CompatibilityStatus(str, Enum):
    """Offline environment and dependency compatibility classification."""

    COMPATIBLE = "compatible"
    POTENTIALLY_COMPATIBLE = "potentially_compatible"
    INCOMPATIBLE = "incompatible"
    UNKNOWN = "unknown"


class DeploymentConstraints(MetrivaDomainModel):
    """Hard operational deployment gates (violations cause NOT_READY)."""

    max_single_latency_ms: float | None = Field(default=None, gt=0.0)
    max_p95_latency_ms: float | None = Field(default=None, gt=0.0)
    max_p99_latency_ms: float | None = Field(default=None, gt=0.0)
    max_batch_latency_ms: float | None = Field(default=None, gt=0.0)
    min_single_throughput_sps: float | None = Field(default=None, gt=0.0)
    min_batch_throughput_sps: float | None = Field(default=None, gt=0.0)
    max_model_size_mb: float | None = Field(default=None, gt=0.0)
    max_memory_mb: float | None = Field(default=None, gt=0.0)
    max_cpu_utilization_pct: float | None = Field(default=None, gt=0.0, le=100.0)
    max_error_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    def has_any(self) -> bool:
        """Return True if at least one hard deployment constraint is configured."""
        return any(
            getattr(self, field_name) is not None
            for field_name in type(self).model_fields
        )


class SoftDeploymentPreferences(MetrivaDomainModel):
    """Non-blocking operational targets (misses produce READY_WITH_WARNINGS)."""

    prefer_p95_under_ms: float | None = Field(default=None, gt=0.0)
    prefer_batch_throughput_over_sps: float | None = Field(default=None, gt=0.0)
    prefer_model_size_under_mb: float | None = Field(default=None, gt=0.0)
    prefer_memory_under_mb: float | None = Field(default=None, gt=0.0)
    prefer_concurrency_ready: bool = False


class DeploymentWeights(MetrivaDomainModel):
    """Configurable 7-dimension weights for the 0-100 Deployment Readiness Score."""

    latency: float = Field(default=0.20, ge=0.0)
    throughput: float = Field(default=0.15, ge=0.0)
    resource_efficiency: float = Field(default=0.15, ge=0.0)
    artifact_suitability: float = Field(default=0.10, ge=0.0)
    environment_compatibility: float = Field(default=0.15, ge=0.0)
    operational_reliability: float = Field(default=0.10, ge=0.0)
    constraint_compliance: float = Field(default=0.15, ge=0.0)

    @field_validator(
        "latency",
        "throughput",
        "resource_efficiency",
        "artifact_suitability",
        "environment_compatibility",
        "operational_reliability",
        "constraint_compliance",
    )
    @classmethod
    def _check_finite(cls, value: float) -> float:
        return validate_finite_float(value, "deployment_weight")

    @model_validator(mode="after")
    def _check_positive_sum(self) -> DeploymentWeights:
        total = sum(self.as_dict().values())
        if total <= 0.0:
            raise ValueError("Sum of DeploymentWeights must be > 0.")
        return self

    def as_dict(self) -> dict[str, float]:
        """Return raw configured weights keyed by dimension name."""
        return {
            "latency": self.latency,
            "throughput": self.throughput,
            "resource_efficiency": self.resource_efficiency,
            "artifact_suitability": self.artifact_suitability,
            "environment_compatibility": self.environment_compatibility,
            "operational_reliability": self.operational_reliability,
            "constraint_compliance": self.constraint_compliance,
        }

    def normalized(self) -> dict[str, float]:
        """Return weights normalized to sum to 1.0."""
        raw = self.as_dict()
        total = sum(raw.values())
        return {k: float(v / total) for k, v in raw.items()}


class DeploymentThresholds(MetrivaDomainModel):
    """Score cutoffs, coverage minimums, and reference operating targets."""

    ready_min: float = Field(default=75.0, gt=0.0, le=100.0)
    warn_min: float = Field(default=50.0, ge=0.0, le=100.0)
    min_dimensions_for_score: int = Field(default=2, ge=1, le=7)
    min_coverage_for_score: float = Field(default=0.25, gt=0.0, le=1.0)
    latency_target_ms: float = Field(default=100.0, gt=0.0)
    throughput_target_sps: float = Field(default=50.0, gt=0.0)
    memory_target_mb: float = Field(default=512.0, gt=0.0)
    artifact_size_target_mb: float = Field(default=100.0, gt=0.0)

    @model_validator(mode="after")
    def _check_cutoffs(self) -> DeploymentThresholds:
        if self.warn_min >= self.ready_min:
            raise ValueError("DeploymentThresholds must satisfy warn_min < ready_min.")
        return self


class ConcurrencyConfig(MetrivaDomainModel):
    """Bounded, strictly opt-in concurrency benchmarking settings."""

    enabled: bool = False
    num_workers: int = Field(default=4, ge=1, le=32)
    num_requests: int = Field(default=16, ge=1, le=500)
    allow_unsafe_concurrency: bool = False
    max_error_rate_warning: float = Field(default=0.05, ge=0.0, le=1.0)


class DeploymentConfig(MetrivaDomainModel):
    """Top-level configuration controlling Phase 13 deployment readiness assessment."""

    batch_sizes: list[int] = Field(default_factory=lambda: [1, 8, 16, 32, 64, 128, 256])
    warmup_iterations: int = Field(default=3, ge=0, le=50)
    measured_iterations: int = Field(default=10, ge=1, le=200)
    single_sample_iterations: int = Field(default=15, ge=1, le=200)
    max_samples: int = Field(default=512, ge=1, le=100_000)
    measure_cold_start: bool = True
    profile_cpu: bool = True
    profile_memory: bool = True
    profile_gpu: bool = False
    random_seed: int = Field(default=42, ge=0)
    concurrency: ConcurrencyConfig = Field(default_factory=ConcurrencyConfig)
    constraints: DeploymentConstraints = Field(default_factory=DeploymentConstraints)
    soft_preferences: SoftDeploymentPreferences = Field(default_factory=SoftDeploymentPreferences)
    weights: DeploymentWeights = Field(default_factory=DeploymentWeights)
    thresholds: DeploymentThresholds = Field(default_factory=DeploymentThresholds)

    @field_validator("batch_sizes")
    @classmethod
    def _check_batch_sizes(cls, value: list[int]) -> list[int]:
        cleaned: list[int] = []
        for size in value:
            if int(size) < 1:
                raise ValueError(f"Each batch size must be >= 1 (got {size}).")
            if int(size) not in cleaned:
                cleaned.append(int(size))
        return cleaned


__all__ = [
    "CompatibilityStatus",
    "ConcurrencyConfig",
    "ConstraintStatus",
    "DeploymentConfig",
    "DeploymentConstraints",
    "DeploymentThresholds",
    "DeploymentWeights",
    "ReadinessStatus",
    "SoftDeploymentPreferences",
]
