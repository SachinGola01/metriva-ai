"""Cold/warm latency assessment reusing MetrivaAI BenchmarkEngine & profiler."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from metriva.adapters.base import BaseModelAdapter
from metriva.benchmarking.config import BenchmarkConfig
from metriva.benchmarking.engine import BenchmarkEngine
from metriva.benchmarking.profiler import (
    capture_environment_snapshot,
    clone_input_slice,
    infer_input_row_count,
)
from metriva.benchmarking.results import ModelBenchmarkResult, ResourceUtilization
from metriva.deployment.config import DeploymentConfig
from metriva.deployment.results import LatencyAssessmentReport


def _measure_cold_start_ms(adapter: BaseModelAdapter, X: Any) -> tuple[float | None, str | None]:
    """Time a single pre-warmup inference call without mutating caller input."""
    try:
        single_slice = clone_input_slice(X, 0, 1)
        start = time.perf_counter()
        adapter.predict(single_slice)
        elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return elapsed_ms, None
    except Exception as exc:
        return None, str(exc)


def assess_latency(
    adapter: BaseModelAdapter,
    X: Any,
    *,
    config: DeploymentConfig,
    benchmark_result: ModelBenchmarkResult | None = None,
    artifact_path: Path | None = None,
    model_name: str | None = None,
    model_load_time_ms: float | None = None,
    training_time_seconds: float | None = None,
) -> tuple[LatencyAssessmentReport, ModelBenchmarkResult]:
    """Assess single/batch latency, reusing a precomputed benchmark when supplied."""
    cold_start_ms: float | None = None
    cold_error: str | None = None

    if benchmark_result is not None:
        bench = benchmark_result
        if bench.single_sample_latency is not None:
            cold_start_ms = bench.single_sample_latency.cold_start_ms
    else:
        if config.measure_cold_start:
            cold_start_ms, cold_error = _measure_cold_start_ms(adapter, X)

        row_count = infer_input_row_count(X)
        multi_batches = [
            b for b in config.batch_sizes if b > 1 and (row_count <= 0 or b <= row_count)
        ]
        if multi_batches:
            default_batch = min(multi_batches[0], 32)
        else:
            default_batch = min(32, row_count) if row_count > 0 else 32

        bench_config = BenchmarkConfig(
            batch_size=default_batch,
            warmup_iterations=config.warmup_iterations,
            measured_iterations=config.measured_iterations,
            single_sample_iterations=config.single_sample_iterations,
            measure_memory=config.profile_memory,
            measure_gpu=config.profile_gpu,
            random_seed=config.random_seed,
        )
        engine = BenchmarkEngine()
        try:
            bench = engine.benchmark(
                adapter,
                X,
                model_name=model_name,
                config=bench_config,
                artifact_path=artifact_path,
                training_time_seconds=training_time_seconds,
                model_load_time_ms=model_load_time_ms,
            )
        except Exception as batch_exc:
            # If batch execution failed, fall back to single-sample-only before declaring failed.
            try:
                single_only_cfg = bench_config.model_copy(update={"include_batch": False})
                bench = engine.benchmark(
                    adapter,
                    X,
                    model_name=model_name,
                    config=single_only_cfg,
                    artifact_path=artifact_path,
                    training_time_seconds=training_time_seconds,
                    model_load_time_ms=model_load_time_ms,
                )
                bench = bench.model_copy(
                    update={
                        "warnings": [
                            *bench.warnings,
                            f"Primary batch benchmark failed: {batch_exc}",
                        ]
                    }
                )
            except Exception as exc:
                meta = adapter.inspect_metadata()
                bench = ModelBenchmarkResult(
                    executed=False,
                    model_name=model_name or meta.model_name,
                    framework=meta.framework.value,
                    benchmark_condition_id="failed",
                    batch_size=0,
                    dataset_sample_count=row_count,
                    resources=ResourceUtilization(
                        training_time_seconds=training_time_seconds,
                        model_load_time_ms=model_load_time_ms,
                    ),
                    environment=capture_environment_snapshot(),
                    error=str(exc),
                )

    single = bench.single_sample_latency
    batch = bench.batch_latency
    if cold_start_ms is None and single is not None:
        cold_start_ms = single.cold_start_ms

    limitations = list(bench.limitations)
    if single is not None and single.p99_ms is None:
        limitations.append(
            f"Single-sample P99 latency omitted because measured iterations "
            f"({single.iterations}) < 20."
        )
    if cold_error is not None and bench.error is None:
        limitations.append(f"Cold-start probe failed: {cold_error}")

    failed = (not bench.executed) or (bench.error is not None) or (
        single is None and batch is None
    )
    failure_reason = bench.error or cold_error
    if failed and failure_reason is None:
        failure_reason = "Inference latency could not be measured."

    report = LatencyAssessmentReport(
        executed=bench.executed and not failed,
        single_sample=single,
        batch=batch,
        cold_start_ms=cold_start_ms,
        warm_single_mean_ms=single.mean_ms if single is not None else None,
        model_load_time_ms=(
            bench.resources.model_load_time_ms
            if bench.resources.model_load_time_ms is not None
            else model_load_time_ms
        ),
        failed=failed,
        failure_reason=failure_reason if failed else None,
        limitations=limitations,
    )
    return report, bench


__all__ = ["assess_latency"]
