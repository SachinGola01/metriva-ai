"""Evaluation of hard DeploymentConstraints and SoftDeploymentPreferences."""

from __future__ import annotations

from metriva.deployment.config import (
    ConstraintStatus,
    DeploymentConstraints,
    SoftDeploymentPreferences,
)
from metriva.deployment.results import (
    ArtifactAnalysisReport,
    ConcurrencyTestReport,
    DeploymentConstraintResult,
    LatencyAssessmentReport,
    ResourceProfileReport,
    ThroughputAssessmentReport,
)


def _eval_max(
    name: str,
    threshold: float,
    measured: float | None,
    unit: str,
    *,
    is_hard: bool,
    missing_detail: str,
) -> DeploymentConstraintResult:
    if measured is None:
        return DeploymentConstraintResult(
            constraint_name=name,
            is_hard=is_hard,
            required_threshold=f"<= {threshold:.4g} {unit}".strip(),
            measured_value=None,
            status=ConstraintStatus.INCONCLUSIVE,
            explanation=missing_detail,
        )
    passed = measured <= threshold
    return DeploymentConstraintResult(
        constraint_name=name,
        is_hard=is_hard,
        required_threshold=f"<= {threshold:.4g} {unit}".strip(),
        measured_value=round(measured, 4),
        status=ConstraintStatus.PASS if passed else ConstraintStatus.FAIL,
        explanation=(
            f"Measured {measured:.3f} {unit} satisfies <= {threshold:.4g} {unit}."
            if passed
            else f"Measured {measured:.3f} {unit} exceeds <= {threshold:.4g} {unit}."
        ).strip(),
    )


def _eval_min(
    name: str,
    threshold: float,
    measured: float | None,
    unit: str,
    *,
    is_hard: bool,
    missing_detail: str,
) -> DeploymentConstraintResult:
    if measured is None:
        return DeploymentConstraintResult(
            constraint_name=name,
            is_hard=is_hard,
            required_threshold=f">= {threshold:.4g} {unit}".strip(),
            measured_value=None,
            status=ConstraintStatus.INCONCLUSIVE,
            explanation=missing_detail,
        )
    passed = measured >= threshold
    return DeploymentConstraintResult(
        constraint_name=name,
        is_hard=is_hard,
        required_threshold=f">= {threshold:.4g} {unit}".strip(),
        measured_value=round(measured, 4),
        status=ConstraintStatus.PASS if passed else ConstraintStatus.FAIL,
        explanation=(
            f"Measured {measured:.3f} {unit} satisfies >= {threshold:.4g} {unit}."
            if passed
            else f"Measured {measured:.3f} {unit} is below >= {threshold:.4g} {unit}."
        ).strip(),
    )


def evaluate_constraints(
    constraints: DeploymentConstraints,
    soft_preferences: SoftDeploymentPreferences,
    *,
    latency: LatencyAssessmentReport,
    throughput: ThroughputAssessmentReport,
    resources: ResourceProfileReport,
    artifact: ArtifactAnalysisReport,
    concurrency: ConcurrencyTestReport,
) -> tuple[list[DeploymentConstraintResult], list[DeploymentConstraintResult]]:
    """Evaluate all configured hard gates and soft targets with strict INCONCLUSIVE handling."""
    hard_results: list[DeploymentConstraintResult] = []
    single = latency.single_sample
    batch = latency.batch
    rss_mb = resources.memory.peak_rss_mb or resources.memory.rss_after_mb

    if constraints.max_single_latency_ms is not None:
        hard_results.append(
            _eval_max(
                "max_single_latency_ms",
                constraints.max_single_latency_ms,
                single.mean_ms if single is not None else None,
                "ms",
                is_hard=True,
                missing_detail="Single-sample mean latency was not measured.",
            )
        )
    if constraints.max_p95_latency_ms is not None:
        hard_results.append(
            _eval_max(
                "max_p95_latency_ms",
                constraints.max_p95_latency_ms,
                single.p95_ms if single is not None else None,
                "ms",
                is_hard=True,
                missing_detail="Single-sample P95 latency was not available.",
            )
        )
    if constraints.max_p99_latency_ms is not None:
        hard_results.append(
            _eval_max(
                "max_p99_latency_ms",
                constraints.max_p99_latency_ms,
                single.p99_ms if single is not None else None,
                "ms",
                is_hard=True,
                missing_detail=(
                    "Single-sample P99 latency was unavailable "
                    "(requires >= 20 measured iterations)."
                ),
            )
        )
    if constraints.max_batch_latency_ms is not None:
        hard_results.append(
            _eval_max(
                "max_batch_latency_ms",
                constraints.max_batch_latency_ms,
                batch.mean_ms if batch is not None else None,
                "ms",
                is_hard=True,
                missing_detail="Batch mean latency was not measured.",
            )
        )
    if constraints.min_single_throughput_sps is not None:
        hard_results.append(
            _eval_min(
                "min_single_throughput_sps",
                constraints.min_single_throughput_sps,
                throughput.single_samples_per_sec,
                "samples/s",
                is_hard=True,
                missing_detail="Single-sample throughput was not measured.",
            )
        )
    if constraints.min_batch_throughput_sps is not None:
        hard_results.append(
            _eval_min(
                "min_batch_throughput_sps",
                constraints.min_batch_throughput_sps,
                throughput.batch_samples_per_sec,
                "samples/s",
                is_hard=True,
                missing_detail="Batch throughput was not measured.",
            )
        )
    if constraints.max_model_size_mb is not None:
        hard_results.append(
            _eval_max(
                "max_model_size_mb",
                constraints.max_model_size_mb,
                artifact.size_mb,
                "MB",
                is_hard=True,
                missing_detail="On-disk artifact size could not be measured.",
            )
        )
    if constraints.max_memory_mb is not None:
        hard_results.append(
            _eval_max(
                "max_memory_mb",
                constraints.max_memory_mb,
                rss_mb,
                "MB",
                is_hard=True,
                missing_detail=(
                    "Process RSS memory could not be measured "
                    "(e.g., psutil unavailable or memory profiling disabled)."
                ),
            )
        )
    if constraints.max_cpu_utilization_pct is not None:
        hard_results.append(
            _eval_max(
                "max_cpu_utilization_pct",
                constraints.max_cpu_utilization_pct,
                resources.cpu.cpu_utilization_pct,
                "%",
                is_hard=True,
                missing_detail="Process CPU utilization percentage was not measurable.",
            )
        )
    if constraints.max_error_rate is not None:
        hard_results.append(
            _eval_max(
                "max_error_rate",
                constraints.max_error_rate,
                concurrency.error_rate if concurrency.executed else None,
                "ratio",
                is_hard=True,
                missing_detail=(
                    "Concurrent error rate was not measured "
                    "(enable ConcurrencyConfig to verify max_error_rate)."
                ),
            )
        )

    soft_results: list[DeploymentConstraintResult] = []
    if soft_preferences.prefer_p95_under_ms is not None:
        soft_results.append(
            _eval_max(
                "prefer_p95_under_ms",
                soft_preferences.prefer_p95_under_ms,
                single.p95_ms if single is not None else None,
                "ms",
                is_hard=False,
                missing_detail="Single-sample P95 latency unavailable for soft preference.",
            )
        )
    if soft_preferences.prefer_batch_throughput_over_sps is not None:
        soft_results.append(
            _eval_min(
                "prefer_batch_throughput_over_sps",
                soft_preferences.prefer_batch_throughput_over_sps,
                throughput.batch_samples_per_sec,
                "samples/s",
                is_hard=False,
                missing_detail="Batch throughput unavailable for soft preference.",
            )
        )
    if soft_preferences.prefer_model_size_under_mb is not None:
        soft_results.append(
            _eval_max(
                "prefer_model_size_under_mb",
                soft_preferences.prefer_model_size_under_mb,
                artifact.size_mb,
                "MB",
                is_hard=False,
                missing_detail="Artifact size unavailable for soft preference.",
            )
        )
    if soft_preferences.prefer_memory_under_mb is not None:
        soft_results.append(
            _eval_max(
                "prefer_memory_under_mb",
                soft_preferences.prefer_memory_under_mb,
                rss_mb,
                "MB",
                is_hard=False,
                missing_detail="Process RSS unavailable for soft preference.",
            )
        )
    if soft_preferences.prefer_concurrency_ready:
        if not concurrency.executed:
            soft_results.append(
                DeploymentConstraintResult(
                    constraint_name="prefer_concurrency_ready",
                    is_hard=False,
                    required_threshold="concurrency supported with 0 errors",
                    measured_value=concurrency.strategy,
                    status=ConstraintStatus.INCONCLUSIVE,
                    explanation="Concurrency benchmark was not executed.",
                )
            )
        else:
            ok = concurrency.supported and (concurrency.error_rate or 0.0) == 0.0
            soft_results.append(
                DeploymentConstraintResult(
                    constraint_name="prefer_concurrency_ready",
                    is_hard=False,
                    required_threshold="concurrency supported with 0 errors",
                    measured_value=f"error_rate={concurrency.error_rate}",
                    status=ConstraintStatus.PASS if ok else ConstraintStatus.FAIL,
                    explanation=(
                        "Bounded concurrency completed without errors."
                        if ok
                        else "Concurrent requests failed or adapter lacked verified support."
                    ),
                )
            )

    return hard_results, soft_results


__all__ = ["evaluate_constraints"]
