"""Structured JSON-safe contracts for model latency, throughput, and resource benchmarks."""

from __future__ import annotations

from typing import Any

from pydantic import Field, field_validator

from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float


def _opt_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, name)


class LatencyStats(MetrivaDomainModel):
    """High-resolution latency and throughput statistics for one workload shape."""

    sample_count: int = Field(ge=1)
    iterations: int = Field(ge=1)
    warmup_iterations: int = Field(ge=0)
    mean_ms: float = Field(ge=0.0)
    median_ms: float = Field(ge=0.0)
    std_ms: float = Field(ge=0.0)
    min_ms: float = Field(ge=0.0)
    max_ms: float = Field(ge=0.0)
    p50_ms: float | None = Field(default=None, ge=0.0)
    p90_ms: float | None = Field(default=None, ge=0.0)
    p95_ms: float | None = Field(default=None, ge=0.0)
    p99_ms: float | None = Field(default=None, ge=0.0)
    cold_start_ms: float | None = Field(default=None, ge=0.0)
    elapsed_total_ms: float | None = Field(default=None, ge=0.0)
    predictions_per_sec: float | None = Field(default=None, ge=0.0)
    throughput_samples_per_sec: float = Field(ge=0.0)

    @field_validator(
        "mean_ms",
        "median_ms",
        "std_ms",
        "min_ms",
        "max_ms",
        "throughput_samples_per_sec",
    )
    @classmethod
    def _check_required_finite(cls, value: float) -> float:
        return validate_finite_float(value, "latency_stat")

    @field_validator(
        "p50_ms",
        "p90_ms",
        "p95_ms",
        "p99_ms",
        "cold_start_ms",
        "elapsed_total_ms",
        "predictions_per_sec",
    )
    @classmethod
    def _check_opt_finite(cls, value: float | None) -> float | None:
        return _opt_finite(value, "latency_percentile")


class EnvironmentSnapshot(MetrivaDomainModel):
    """Hardware and software environment captured alongside benchmark runs."""

    python_version: str
    platform: str
    machine: str
    processor: str
    cpu_count: int | None = Field(default=None, ge=1)


class ResourceUtilization(MetrivaDomainModel):
    """Measured process memory, GPU, artifact size, and optional load/training timing."""

    process_rss_mb: float | None = Field(default=None, ge=0.0)
    rss_delta_mb: float | None = Field(default=None, ge=0.0)
    tracemalloc_peak_kb: float | None = Field(default=None, ge=0.0)
    memory_measurement_method: str = "unavailable"
    gpu_available: bool = False
    gpu_measured: bool = False
    gpu_device_name: str | None = None
    gpu_memory_allocated_mb: float | None = Field(default=None, ge=0.0)
    artifact_size_bytes: int | None = Field(default=None, ge=0)
    artifact_size_mb: float | None = Field(default=None, ge=0.0)
    artifact_size_source: str | None = None
    training_time_seconds: float | None = Field(default=None, ge=0.0)
    model_load_time_ms: float | None = Field(default=None, ge=0.0)
    limitations: list[str] = Field(default_factory=list)

    @field_validator(
        "process_rss_mb",
        "rss_delta_mb",
        "tracemalloc_peak_kb",
        "gpu_memory_allocated_mb",
        "artifact_size_mb",
        "training_time_seconds",
        "model_load_time_ms",
    )
    @classmethod
    def _check_floats(cls, value: float | None) -> float | None:
        return _opt_finite(value, "resource_metric")


class ModelBenchmarkResult(MetrivaDomainModel):
    """Complete computational benchmark output for a single candidate model."""

    executed: bool = True
    model_name: str
    framework: str
    benchmark_condition_id: str
    batch_size: int = Field(ge=0)
    dataset_sample_count: int = Field(ge=0)
    single_sample_latency: LatencyStats | None = None
    batch_latency: LatencyStats | None = None
    batch_throughput_samples_per_sec: float | None = Field(default=None, ge=0.0)
    single_throughput_samples_per_sec: float | None = Field(default=None, ge=0.0)
    resources: ResourceUtilization
    environment: EnvironmentSnapshot
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None

    @field_validator("batch_throughput_samples_per_sec", "single_throughput_samples_per_sec")
    @classmethod
    def _check_throughput(cls, value: float | None) -> float | None:
        return _opt_finite(value, "throughput")


__all__ = [
    "EnvironmentSnapshot",
    "LatencyStats",
    "ModelBenchmarkResult",
    "ResourceUtilization",
]
