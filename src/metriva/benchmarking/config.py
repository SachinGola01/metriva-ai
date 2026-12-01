"""Configuration contracts for computational performance benchmarking."""

from __future__ import annotations

from pydantic import Field

from metriva.core.models import MetrivaDomainModel


class BenchmarkConfig(MetrivaDomainModel):
    """Configuration controlling warm-up, repetitions, timing, and resource measurement."""

    enabled: bool = True
    warmup_iterations: int = Field(default=3, ge=0, le=50)
    measured_iterations: int = Field(default=10, ge=1, le=200)
    single_sample_iterations: int = Field(default=15, ge=1, le=200)
    batch_size: int | None = Field(default=None, ge=1)
    max_samples: int = Field(default=512, ge=1, le=100_000)
    include_single_sample: bool = True
    include_batch: bool = True
    measure_memory: bool = True
    measure_gpu: bool = False
    measure_artifact_size: bool = True
    random_seed: int = Field(default=42, ge=0)


__all__ = ["BenchmarkConfig"]
