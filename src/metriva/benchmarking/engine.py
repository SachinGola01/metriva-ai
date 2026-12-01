"""Core BenchmarkEngine orchestrating model latency, throughput, and resource profiling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from metriva.adapters.base import BaseModelAdapter
from metriva.benchmarking.config import BenchmarkConfig
from metriva.benchmarking.exceptions import BenchmarkError
from metriva.benchmarking.profiler import (
    build_benchmark_condition_id,
    capture_environment_snapshot,
    clone_input_slice,
    infer_input_row_count,
    measure_resources,
    run_with_tracemalloc,
    time_predict_iterations,
)
from metriva.benchmarking.results import LatencyStats, ModelBenchmarkResult


class BenchmarkEngine:
    """Measure practical prediction latency, throughput, memory, and artifact size."""

    def benchmark(
        self,
        adapter: BaseModelAdapter,
        X: Any,
        *,
        model_name: str | None = None,
        config: BenchmarkConfig | None = None,
        artifact_path: Path | None = None,
        training_time_seconds: float | None = None,
        model_load_time_ms: float | None = None,
    ) -> ModelBenchmarkResult:
        """Benchmark one validated adapter cleanly without mutating model or dataset."""
        cfg = config or BenchmarkConfig()
        adapter.validate_model()
        meta = adapter.inspect_metadata()
        resolved_name = model_name or meta.model_name
        env = capture_environment_snapshot()

        total_rows = infer_input_row_count(X)
        if total_rows <= 0:
            raise BenchmarkError(
                f"Benchmarking requires non-empty input rows (got {total_rows}).",
                context={"model_name": resolved_name, "row_count": total_rows},
            )

        effective_samples = min(total_rows, cfg.max_samples)
        effective_batch = (
            min(cfg.batch_size, effective_samples)
            if cfg.batch_size is not None
            else effective_samples
        )
        condition_id = build_benchmark_condition_id(
            dataset_sample_count=effective_samples,
            batch_size=effective_batch,
            config=cfg,
        )

        if not cfg.enabled:
            resources = measure_resources(
                adapter,
                config=cfg.model_copy(update={"measure_memory": False, "measure_gpu": False}),
                artifact_path=artifact_path,
                training_time_seconds=training_time_seconds,
                model_load_time_ms=model_load_time_ms,
            )
            return ModelBenchmarkResult(
                executed=False,
                model_name=resolved_name,
                framework=adapter.framework.value,
                benchmark_condition_id=condition_id,
                batch_size=effective_batch,
                dataset_sample_count=effective_samples,
                resources=resources,
                environment=env,
                limitations=["Benchmarking disabled by BenchmarkConfig.enabled=False."],
            )

        single_slice = clone_input_slice(X, 0, 1) if cfg.include_single_sample else None
        batch_slice = clone_input_slice(X, 0, effective_batch) if cfg.include_batch else None

        single_stats_box: list[LatencyStats | None] = [None]
        batch_stats_box: list[LatencyStats | None] = [None]
        limitations: list[str] = []

        def _execute_workloads() -> None:
            if cfg.include_single_sample and single_slice is not None:
                s_stats, s_limits = time_predict_iterations(
                    adapter.predict,
                    single_slice,
                    sample_count=1,
                    warmup_iterations=cfg.warmup_iterations,
                    measured_iterations=cfg.single_sample_iterations,
                )
                single_stats_box[0] = s_stats
                limitations.extend(f"Single-sample: {item}" for item in s_limits)

            if cfg.include_batch and batch_slice is not None:
                b_stats, b_limits = time_predict_iterations(
                    adapter.predict,
                    batch_slice,
                    sample_count=effective_batch,
                    warmup_iterations=cfg.warmup_iterations,
                    measured_iterations=cfg.measured_iterations,
                )
                batch_stats_box[0] = b_stats
                limitations.extend(f"Batch: {item}" for item in b_limits)

        try:
            baseline_rss, peak_kb = run_with_tracemalloc(
                _execute_workloads,
                enabled=cfg.measure_memory,
            )
        except Exception as exc:
            raise BenchmarkError(
                f"Benchmarking failed for model '{resolved_name}': {exc}",
                context={"model_name": resolved_name, "framework": adapter.framework.value},
                cause=exc,
            ) from exc

        resources = measure_resources(
            adapter,
            config=cfg,
            artifact_path=artifact_path,
            baseline_rss_mb=baseline_rss,
            tracemalloc_peak_kb=peak_kb,
            training_time_seconds=training_time_seconds,
            model_load_time_ms=model_load_time_ms,
        )
        for item in resources.limitations:
            if item not in limitations:
                limitations.append(item)

        single_stats = single_stats_box[0]
        batch_stats = batch_stats_box[0]

        return ModelBenchmarkResult(
            executed=True,
            model_name=resolved_name,
            framework=adapter.framework.value,
            benchmark_condition_id=condition_id,
            batch_size=effective_batch,
            dataset_sample_count=effective_samples,
            single_sample_latency=single_stats,
            batch_latency=batch_stats,
            batch_throughput_samples_per_sec=(
                batch_stats.throughput_samples_per_sec if batch_stats is not None else None
            ),
            single_throughput_samples_per_sec=(
                single_stats.throughput_samples_per_sec if single_stats is not None else None
            ),
            resources=resources,
            environment=env,
            limitations=limitations,
            execution_metadata={
                "warmup_iterations": cfg.warmup_iterations,
                "measured_iterations": cfg.measured_iterations,
                "single_sample_iterations": cfg.single_sample_iterations,
                "batch_size": effective_batch,
                "max_samples": cfg.max_samples,
                "monotone_clock": "time.perf_counter",
            },
        )


__all__ = ["BenchmarkEngine"]
