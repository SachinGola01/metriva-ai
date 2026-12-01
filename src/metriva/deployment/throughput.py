"""Inference throughput reporting and multi-batch scaling sweep."""

from __future__ import annotations

from typing import Any

from metriva.adapters.base import BaseModelAdapter
from metriva.benchmarking.profiler import (
    clone_input_slice,
    infer_input_row_count,
    time_predict_iterations,
)
from metriva.benchmarking.results import LatencyStats, ModelBenchmarkResult
from metriva.deployment.config import DeploymentConfig
from metriva.deployment.results import (
    BatchSweepEntry,
    BatchSweepReport,
    ThroughputAssessmentReport,
)


def build_throughput_report(
    bench: ModelBenchmarkResult,
    *,
    sweep: BatchSweepReport | None = None,
) -> ThroughputAssessmentReport:
    """Derive measured single/batch samples-per-sec and predictions-per-sec."""
    single = bench.single_sample_latency
    batch = bench.batch_latency
    failed_runs: list[str] = []
    if bench.error:
        failed_runs.append(bench.error)
    if sweep is not None:
        for batch_size, err in sorted(sweep.failed_batch_sizes.items()):
            failed_runs.append(f"batch_size={batch_size}: {err}")

    single_sps = (
        single.throughput_samples_per_sec
        if single is not None
        else bench.single_throughput_samples_per_sec
    )
    single_pps = single.predictions_per_sec if single is not None else None
    batch_sps = (
        batch.throughput_samples_per_sec
        if batch is not None
        else bench.batch_throughput_samples_per_sec
    )
    batch_pps = batch.predictions_per_sec if batch is not None else None

    return ThroughputAssessmentReport(
        single_samples_per_sec=single_sps,
        single_predictions_per_sec=single_pps,
        batch_samples_per_sec=batch_sps,
        batch_predictions_per_sec=batch_pps,
        single_sample_count=single.sample_count if single is not None else None,
        batch_sample_count=batch.sample_count if batch is not None else None,
        single_elapsed_ms=single.elapsed_total_ms if single is not None else None,
        batch_elapsed_ms=batch.elapsed_total_ms if batch is not None else None,
        failed_runs=failed_runs,
    )


def _stats_to_entry(
    requested_size: int,
    stats: LatencyStats,
) -> BatchSweepEntry:
    return BatchSweepEntry(
        requested_batch_size=requested_size,
        effective_batch_size=stats.sample_count,
        succeeded=True,
        mean_latency_ms=stats.mean_ms,
        p95_latency_ms=stats.p95_ms,
        samples_per_sec=stats.throughput_samples_per_sec,
        predictions_per_sec=stats.predictions_per_sec,
        elapsed_ms=stats.elapsed_total_ms,
    )


def _compute_recommended_range(
    succeeded: list[BatchSweepEntry],
    peak_sps: float,
) -> tuple[int, int] | None:
    """Identify the practical batch-size span retaining >=85% of peak throughput."""
    if not succeeded or peak_sps <= 0.0:
        return None
    near_peak = [
        entry.effective_batch_size
        for entry in succeeded
        if (entry.samples_per_sec or 0.0) >= 0.85 * peak_sps
    ]
    if not near_peak:
        return None
    return (min(near_peak), max(near_peak))


def run_batch_sweep(
    adapter: BaseModelAdapter,
    X: Any,
    *,
    config: DeploymentConfig,
    single_stats: LatencyStats | None = None,
    batch_stats: LatencyStats | None = None,
) -> BatchSweepReport:
    """Benchmark candidate batch sizes cleanly without duplicating identical primary passes."""
    total_rows = infer_input_row_count(X)
    if total_rows <= 0:
        return BatchSweepReport(
            notes=["Batch sweep skipped because input sample count could not be determined."],
        )

    caps = adapter.get_capabilities()
    batch_supported = caps.batch_inference is not False

    entries: list[BatchSweepEntry] = []
    tested_sizes: list[int] = []
    failed_map: dict[int, str] = {}
    notes: list[str] = []
    seen_effective: dict[int, BatchSweepEntry] = {}

    if not batch_supported:
        notes.append("Adapter reported batch_inference=False; skipping multi-row batch sizes.")

    sweep_warmup = min(config.warmup_iterations, 2)
    sweep_iters = max(1, min(config.measured_iterations, 5))

    for requested in config.batch_sizes:
        if requested > 1 and not batch_supported:
            continue
        effective = min(requested, total_rows)
        tested_sizes.append(requested)

        if effective == 1 and single_stats is not None:
            entry = _stats_to_entry(requested, single_stats)
            entries.append(entry)
            seen_effective.setdefault(effective, entry)
            continue

        if (
            batch_stats is not None
            and effective == batch_stats.sample_count
            and effective > 1
        ):
            entry = _stats_to_entry(requested, batch_stats)
            entries.append(entry)
            seen_effective.setdefault(effective, entry)
            continue

        if effective in seen_effective:
            cached = seen_effective[effective]
            entries.append(
                BatchSweepEntry(
                    requested_batch_size=requested,
                    effective_batch_size=effective,
                    succeeded=cached.succeeded,
                    mean_latency_ms=cached.mean_latency_ms,
                    p95_latency_ms=cached.p95_latency_ms,
                    samples_per_sec=cached.samples_per_sec,
                    predictions_per_sec=cached.predictions_per_sec,
                    elapsed_ms=cached.elapsed_ms,
                    error=cached.error,
                )
            )
            continue

        try:
            X_slice = clone_input_slice(X, 0, effective)
            stats, _sweep_notes = time_predict_iterations(
                adapter.predict,
                X_slice,
                sample_count=effective,
                warmup_iterations=sweep_warmup,
                measured_iterations=sweep_iters,
            )
            entry = _stats_to_entry(requested, stats)
        except Exception as exc:
            msg = str(exc)
            entry = BatchSweepEntry(
                requested_batch_size=requested,
                effective_batch_size=effective,
                succeeded=False,
                error=msg,
            )
            failed_map[requested] = msg

        entries.append(entry)
        seen_effective[effective] = entry

    succeeded = [entry for entry in entries if entry.succeeded]
    optimal_entry = (
        max(succeeded, key=lambda e: e.samples_per_sec or 0.0) if succeeded else None
    )
    lowest_lat_entry = (
        min(succeeded, key=lambda e: e.mean_latency_ms if e.mean_latency_ms is not None else 1e18)
        if succeeded
        else None
    )
    peak_sps = (optimal_entry.samples_per_sec or 0.0) if optimal_entry is not None else 0.0
    rec_range = _compute_recommended_range(succeeded, peak_sps)

    if total_rows < max(config.batch_sizes, default=1):
        notes.append(
            f"Dataset provided {total_rows} samples; larger requested batch sizes were capped."
        )

    return BatchSweepReport(
        tested_batch_sizes=tested_sizes,
        entries=entries,
        optimal_throughput_batch_size=(
            optimal_entry.effective_batch_size if optimal_entry is not None else None
        ),
        lowest_latency_batch_size=(
            lowest_lat_entry.effective_batch_size if lowest_lat_entry is not None else None
        ),
        recommended_batch_range=rec_range,
        failed_batch_sizes=failed_map,
        notes=notes,
    )


__all__ = ["build_throughput_report", "run_batch_sweep"]
