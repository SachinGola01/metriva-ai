"""7-dimension Deployment Readiness Score, status diagnosis, bottlenecks & advisor."""

from __future__ import annotations

from metriva.core.enums import SeverityLevel
from metriva.deployment.config import (
    CompatibilityStatus,
    ConstraintStatus,
    DeploymentConfig,
    ReadinessStatus,
)
from metriva.deployment.results import (
    ArtifactAnalysisReport,
    BatchSweepReport,
    ConcurrencyTestReport,
    DeploymentBottleneckFinding,
    DeploymentConstraintResult,
    DeploymentDimensionScore,
    DeploymentRecommendation,
    EnvironmentCompatibilityReport,
    LatencyAssessmentReport,
    ResourceProfileReport,
    ThroughputAssessmentReport,
)


def _clamp_100(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def _score_latency(
    latency: LatencyAssessmentReport,
    target_ms: float,
    configured_weight: float,
) -> DeploymentDimensionScore:
    single = latency.single_sample
    if latency.failed or single is None:
        return DeploymentDimensionScore(
            dimension="latency",
            available=False,
            score=None,
            configured_weight=configured_weight,
            effective_weight=0.0,
            explanation="Latency score unavailable because single-sample latency was not measured.",
            unavailable_reason=latency.failure_reason or "Single-sample latency unavailable.",
        )

    anchor = single.p95_ms if single.p95_ms is not None else single.mean_ms
    ratio = anchor / max(target_ms, 1e-6)
    score = _clamp_100(100.0 if ratio <= 0.25 else 100.0 - 25.0 * (ratio - 0.25))
    evidence = [f"mean={single.mean_ms:.3f}ms"]
    if single.p95_ms is not None:
        evidence.append(f"p95={single.p95_ms:.3f}ms")
    if latency.cold_start_ms is not None:
        evidence.append(f"cold_start={latency.cold_start_ms:.3f}ms")
    return DeploymentDimensionScore(
        dimension="latency",
        available=True,
        score=round(score, 2),
        configured_weight=configured_weight,
        effective_weight=0.0,
        evidence=evidence,
        explanation=(
            f"Scored {score:.1f}/100 using anchor latency {anchor:.3f}ms vs "
            f"{target_ms:.1f}ms reference."
        ),
    )


def _score_throughput(
    throughput: ThroughputAssessmentReport,
    target_sps: float,
    configured_weight: float,
) -> DeploymentDimensionScore:
    measured_sps = (
        throughput.batch_samples_per_sec
        if throughput.batch_samples_per_sec is not None
        else throughput.single_samples_per_sec
    )
    if measured_sps is None:
        return DeploymentDimensionScore(
            dimension="throughput",
            available=False,
            score=None,
            configured_weight=configured_weight,
            effective_weight=0.0,
            explanation="Throughput score unavailable because throughput was not measured.",
            unavailable_reason="No single or batch throughput metrics available.",
        )

    ratio = min(1.0, measured_sps / max(target_sps, 1e-6))
    score = _clamp_100(40.0 + 60.0 * ratio if measured_sps > 0 else 0.0)
    evidence: list[str] = []
    if throughput.single_samples_per_sec is not None:
        evidence.append(f"single={throughput.single_samples_per_sec:.1f} samples/s")
    if throughput.batch_samples_per_sec is not None:
        evidence.append(f"batch={throughput.batch_samples_per_sec:.1f} samples/s")
    return DeploymentDimensionScore(
        dimension="throughput",
        available=True,
        score=round(score, 2),
        configured_weight=configured_weight,
        effective_weight=0.0,
        evidence=evidence,
        explanation=(
            f"Scored {score:.1f}/100 from {measured_sps:.1f} samples/s "
            f"(target >= {target_sps:.1f} samples/s)."
        ),
    )


def _score_resources(
    resources: ResourceProfileReport,
    memory_target_mb: float,
    configured_weight: float,
) -> DeploymentDimensionScore:
    rss = resources.memory.peak_rss_mb or resources.memory.rss_after_mb
    cpu_pct = resources.cpu.cpu_utilization_pct
    if rss is None and cpu_pct is None and resources.memory.tracemalloc_peak_kb is None:
        return DeploymentDimensionScore(
            dimension="resource_efficiency",
            available=False,
            score=None,
            configured_weight=configured_weight,
            effective_weight=0.0,
            explanation="Resource score unavailable because memory/CPU telemetry was unavailable.",
            unavailable_reason="Neither process RSS, tracemalloc, nor CPU utilization measured.",
        )

    parts: list[float] = []
    evidence: list[str] = []
    if rss is not None:
        ratio = rss / max(memory_target_mb, 1e-6)
        mem_score = _clamp_100(100.0 if ratio <= 0.5 else 100.0 - 30.0 * (ratio - 0.5))
        parts.append(mem_score)
        evidence.append(f"peak_rss={rss:.1f}MB")
    elif resources.memory.tracemalloc_peak_kb is not None:
        tm_mb = resources.memory.tracemalloc_peak_kb / 1024.0
        tm_score = _clamp_100(100.0 - 20.0 * (tm_mb / max(memory_target_mb * 0.25, 1e-6)))
        parts.append(tm_score)
        evidence.append(f"tracemalloc_peak={resources.memory.tracemalloc_peak_kb:.1f}KB")

    if cpu_pct is not None:
        cpu_score = _clamp_100(100.0 - 0.4 * max(0.0, cpu_pct - 25.0))
        parts.append(cpu_score)
        evidence.append(f"cpu={cpu_pct:.1f}%")

    score = float(sum(parts) / len(parts))
    return DeploymentDimensionScore(
        dimension="resource_efficiency",
        available=True,
        score=round(score, 2),
        configured_weight=configured_weight,
        effective_weight=0.0,
        evidence=evidence,
        explanation=f"Scored {score:.1f}/100 across available memory and CPU telemetry.",
    )


def _score_artifact(
    artifact: ArtifactAnalysisReport,
    size_target_mb: float,
    configured_weight: float,
) -> DeploymentDimensionScore:
    if not artifact.available or artifact.size_mb is None:
        return DeploymentDimensionScore(
            dimension="artifact_suitability",
            available=False,
            score=None,
            configured_weight=configured_weight,
            effective_weight=0.0,
            explanation=(
                "Artifact suitability omitted because no on-disk artifact path was supplied."
            ),
            unavailable_reason=artifact.missing_reason or "In-memory model without artifact file.",
        )

    ratio = artifact.size_mb / max(size_target_mb, 1e-6)
    score = _clamp_100(100.0 if ratio <= 0.5 else 100.0 - 25.0 * (ratio - 0.5))
    if artifact.requires_trust_opt_in is True:
        score = max(0.0, score - 15.0)
    evidence = [f"format={artifact.detected_format}", f"size={artifact.size_mb:.3f}MB"]
    return DeploymentDimensionScore(
        dimension="artifact_suitability",
        available=True,
        score=round(score, 2),
        configured_weight=configured_weight,
        effective_weight=0.0,
        evidence=evidence,
        explanation=(
            f"Scored {score:.1f}/100 for {artifact.size_mb:.3f}MB "
            f"'{artifact.detected_format}' artifact."
        ),
    )


def _score_environment(
    env: EnvironmentCompatibilityReport,
    configured_weight: float,
) -> DeploymentDimensionScore:
    if env.compatibility_status == CompatibilityStatus.UNKNOWN:
        return DeploymentDimensionScore(
            dimension="environment_compatibility",
            available=False,
            score=None,
            configured_weight=configured_weight,
            effective_weight=0.0,
            explanation="Environment compatibility status is UNKNOWN.",
            unavailable_reason=env.compatibility_rationale,
        )

    mapping = {
        CompatibilityStatus.COMPATIBLE: 100.0,
        CompatibilityStatus.POTENTIALLY_COMPATIBLE: 75.0,
        CompatibilityStatus.INCOMPATIBLE: 0.0,
    }
    score = mapping[env.compatibility_status]
    return DeploymentDimensionScore(
        dimension="environment_compatibility",
        available=True,
        score=score,
        configured_weight=configured_weight,
        effective_weight=0.0,
        evidence=[f"status={env.compatibility_status.value}", f"framework={env.framework}"],
        explanation=env.compatibility_rationale,
    )


def _score_reliability(
    latency: LatencyAssessmentReport,
    sweep: BatchSweepReport,
    concurrency: ConcurrencyTestReport,
    configured_weight: float,
) -> DeploymentDimensionScore:
    if latency.failed and not concurrency.executed:
        return DeploymentDimensionScore(
            dimension="operational_reliability",
            available=True,
            score=0.0,
            configured_weight=configured_weight,
            effective_weight=0.0,
            evidence=[f"failure={latency.failure_reason or 'inference_error'}"],
            explanation="Operational reliability scored 0/100 because primary inference failed.",
        )

    score = 100.0
    evidence: list[str] = ["primary_inference=ok"]
    if sweep.tested_batch_sizes:
        fail_ratio = len(sweep.failed_batch_sizes) / len(sweep.tested_batch_sizes)
        if fail_ratio > 0.0:
            score -= 40.0 * fail_ratio
            evidence.append(f"batch_failures={len(sweep.failed_batch_sizes)}/{len(sweep.tested_batch_sizes)}")
    if concurrency.executed and concurrency.error_rate is not None:
        if concurrency.error_rate > 0.0:
            score -= 70.0 * concurrency.error_rate
        evidence.append(f"concurrency_error_rate={concurrency.error_rate:.3f}")
    elif concurrency.requested and not concurrency.executed:
        score -= 10.0
        evidence.append("concurrency_refused_unsafe")

    score = _clamp_100(score)
    return DeploymentDimensionScore(
        dimension="operational_reliability",
        available=True,
        score=round(score, 2),
        configured_weight=configured_weight,
        effective_weight=0.0,
        evidence=evidence,
        explanation=f"Scored {score:.1f}/100 from inference stability and error counts.",
    )


def _score_constraints(
    constraint_results: list[DeploymentConstraintResult],
    configured_weight: float,
) -> DeploymentDimensionScore:
    if not constraint_results:
        return DeploymentDimensionScore(
            dimension="constraint_compliance",
            available=False,
            score=None,
            configured_weight=configured_weight,
            effective_weight=0.0,
            explanation=(
                "Constraint compliance omitted because no hard constraints were configured."
            ),
            unavailable_reason="No hard deployment constraints specified.",
        )

    conclusive = [c for c in constraint_results if c.status != ConstraintStatus.INCONCLUSIVE]
    if not conclusive:
        return DeploymentDimensionScore(
            dimension="constraint_compliance",
            available=False,
            score=None,
            configured_weight=configured_weight,
            effective_weight=0.0,
            explanation="All configured hard constraints were INCONCLUSIVE (unmeasured).",
            unavailable_reason="Insufficient telemetry to evaluate configured constraints.",
        )

    passed = sum(1 for c in conclusive if c.status == ConstraintStatus.PASS)
    score = _clamp_100(100.0 * (passed / len(conclusive)))
    inconclusive_count = len(constraint_results) - len(conclusive)
    if inconclusive_count > 0:
        score = max(0.0, score - 10.0 * inconclusive_count)

    return DeploymentDimensionScore(
        dimension="constraint_compliance",
        available=True,
        score=round(score, 2),
        configured_weight=configured_weight,
        effective_weight=0.0,
        evidence=[
            f"passed={passed}/{len(conclusive)}",
            f"inconclusive={inconclusive_count}",
        ],
        explanation=(
            f"Scored {score:.1f}/100 across {len(conclusive)} measured hard constraints "
            f"({inconclusive_count} inconclusive)."
        ),
    )


def compute_readiness_synthesis(
    *,
    config: DeploymentConfig,
    latency: LatencyAssessmentReport,
    throughput: ThroughputAssessmentReport,
    batch_sweep: BatchSweepReport,
    resources: ResourceProfileReport,
    artifact: ArtifactAnalysisReport,
    environment: EnvironmentCompatibilityReport,
    concurrency: ConcurrencyTestReport,
    constraint_results: list[DeploymentConstraintResult],
    soft_preference_results: list[DeploymentConstraintResult],
) -> tuple[
    dict[str, DeploymentDimensionScore],
    dict[str, float],
    float | None,
    float,
    int,
    ReadinessStatus,
    str,
    list[DeploymentBottleneckFinding],
    list[DeploymentRecommendation],
    list[str],
]:
    """Compute 7-dimension readiness score, diagnosis, bottlenecks, and recommendations."""
    raw_weights = config.weights.normalized()
    dims = [
        _score_latency(latency, config.thresholds.latency_target_ms, raw_weights["latency"]),
        _score_throughput(
            throughput, config.thresholds.throughput_target_sps, raw_weights["throughput"]
        ),
        _score_resources(
            resources, config.thresholds.memory_target_mb, raw_weights["resource_efficiency"]
        ),
        _score_artifact(
            artifact,
            config.thresholds.artifact_size_target_mb,
            raw_weights["artifact_suitability"],
        ),
        _score_environment(environment, raw_weights["environment_compatibility"]),
        _score_reliability(
            latency, batch_sweep, concurrency, raw_weights["operational_reliability"]
        ),
        _score_constraints(constraint_results, raw_weights["constraint_compliance"]),
    ]

    available_dims = [d for d in dims if d.available and d.score is not None]
    coverage = float(sum(d.configured_weight for d in available_dims))
    effective_weights: dict[str, float] = {}
    dim_map: dict[str, DeploymentDimensionScore] = {}

    for d in dims:
        if d.available and d.score is not None and coverage > 0.0:
            eff_w = float(d.configured_weight / coverage)
            contrib = float(d.score * eff_w)
            updated = d.model_copy(
                update={
                    "effective_weight": round(eff_w, 6),
                    "weighted_contribution": round(contrib, 4),
                }
            )
            effective_weights[d.dimension] = round(eff_w, 6)
        else:
            updated = d
            effective_weights[d.dimension] = 0.0
        dim_map[d.dimension] = updated

    evaluated_count = len(available_dims)
    readiness_score: float | None = None
    if (
        evaluated_count >= config.thresholds.min_dimensions_for_score
        and coverage >= config.thresholds.min_coverage_for_score
    ):
        readiness_score = round(
            sum((dim_map[d.dimension].weighted_contribution or 0.0) for d in available_dims),
            2,
        )

    bottlenecks: list[DeploymentBottleneckFinding] = []
    recommendations: list[DeploymentRecommendation] = []
    warnings: list[str] = list(environment.warnings) + list(concurrency.warnings)

    if latency.failed:
        bottlenecks.append(
            DeploymentBottleneckFinding(
                finding_id="bn_inference_failure",
                category="reliability",
                severity=SeverityLevel.CRITICAL,
                title="Primary inference execution failed",
                description=latency.failure_reason or "Inference failed during latency probing.",
                evidence=[latency.failure_reason or "inference_error"],
            )
        )
        recommendations.append(
            DeploymentRecommendation(
                recommendation_id="rec_fix_inference_failure",
                priority=SeverityLevel.CRITICAL,
                title="Resolve inference execution failure before deployment",
                reason="Model prediction failed under standard input slicing.",
                evidence=[latency.failure_reason or "inference_error"],
                suggested_action=(
                    "Inspect adapter input schema, dtype alignment, and runtime errors."
                ),
                expected_benefit="Restores valid model predictions required for serving.",
                related_constraint_or_finding="bn_inference_failure",
            )
        )

    if (
        latency.cold_start_ms is not None
        and latency.warm_single_mean_ms is not None
        and latency.warm_single_mean_ms > 0.0
        and latency.cold_start_ms > max(20.0, 3.0 * latency.warm_single_mean_ms)
    ):
        bottlenecks.append(
            DeploymentBottleneckFinding(
                finding_id="bn_cold_start_spike",
                category="latency",
                severity=SeverityLevel.MEDIUM,
                title="Noticeable cold-start latency overhead",
                description=(
                    f"Initial call took {latency.cold_start_ms:.2f}ms vs warm mean "
                    f"{latency.warm_single_mean_ms:.2f}ms."
                ),
                evidence=[
                    f"cold_start_ms={latency.cold_start_ms:.2f}",
                    f"warm_mean_ms={latency.warm_single_mean_ms:.2f}",
                ],
            )
        )
        recommendations.append(
            DeploymentRecommendation(
                recommendation_id="rec_warmup_on_boot",
                priority=SeverityLevel.MEDIUM,
                title="Add service startup warm-up inference call",
                reason=(
                    f"First request ({latency.cold_start_ms:.2f}ms) was significantly slower "
                    "than warm steady state."
                ),
                evidence=[f"cold_start_ms={latency.cold_start_ms:.2f}"],
                suggested_action=(
                    "Execute 2-3 dummy warm-up predictions during readiness probe "
                    "before serving traffic."
                ),
                expected_benefit=(
                    "Eliminates cold-start tail latency spikes for initial live requests."
                ),
                related_constraint_or_finding="bn_cold_start_spike",
            )
        )

    single = latency.single_sample
    if (
        single is not None
        and single.p95_ms is not None
        and single.median_ms > 0.0
        and single.p95_ms > max(5.0, 2.5 * single.median_ms)
    ):
        bottlenecks.append(
            DeploymentBottleneckFinding(
                finding_id="bn_tail_latency_variance",
                category="latency",
                severity=SeverityLevel.MEDIUM,
                title="High tail latency relative to median",
                description=(
                    f"Single-sample P95 ({single.p95_ms:.2f}ms) > 2.5x median "
                    f"({single.median_ms:.2f}ms)."
                ),
                evidence=[f"p95_ms={single.p95_ms:.2f}", f"median_ms={single.median_ms:.2f}"],
            )
        )

    if batch_sweep.failed_batch_sizes:
        failed_list = ", ".join(str(k) for k in sorted(batch_sweep.failed_batch_sizes))
        bottlenecks.append(
            DeploymentBottleneckFinding(
                finding_id="bn_batch_sweep_failures",
                category="throughput",
                severity=SeverityLevel.HIGH,
                title="Batch inference failed at one or more batch sizes",
                description=f"Batch sweep failed for batch size(s): {failed_list}.",
                evidence=[f"failed_batch_sizes=[{failed_list}]"],
            )
        )
        recommendations.append(
            DeploymentRecommendation(
                recommendation_id="rec_cap_batch_size",
                priority=SeverityLevel.HIGH,
                title="Enforce maximum serving batch size ceiling",
                reason=f"Batch sizes [{failed_list}] raised errors during sweep.",
                evidence=[f"recommended_range={batch_sweep.recommended_batch_range}"],
                suggested_action=(
                    "Configure request batcher max_batch_size inside verified safe range."
                ),
                expected_benefit="Prevents runtime OOM/shape failures under peak load.",
                related_constraint_or_finding="bn_batch_sweep_failures",
            )
        )
    elif (
        batch_sweep.recommended_batch_range is not None
        and batch_sweep.optimal_throughput_batch_size is not None
    ):
        lo, hi = batch_sweep.recommended_batch_range
        recommendations.append(
            DeploymentRecommendation(
                recommendation_id="rec_tune_batch_size",
                priority=SeverityLevel.LOW,
                title=f"Target micro-batch range {lo}-{hi} for throughput efficiency",
                reason=(
                    f"Batch size {batch_sweep.optimal_throughput_batch_size} "
                    "achieved peak throughput."
                ),
                evidence=[
                    f"optimal_batch_size={batch_sweep.optimal_throughput_batch_size}",
                    f"recommended_range=({lo}, {hi})",
                ],
                suggested_action=f"Use dynamic micro-batching targeting batch sizes {lo}-{hi}.",
                expected_benefit="Maximizes throughput per worker without excessive queuing delay.",
                related_constraint_or_finding="batch_sweep",
            )
        )

    if resources.gpu.gpu_available and not resources.gpu.gpu_used_by_model:
        bottlenecks.append(
            DeploymentBottleneckFinding(
                finding_id="bn_unused_gpu",
                category="resources",
                severity=SeverityLevel.LOW,
                title="Available GPU is not utilized by model",
                description=(
                    f"GPU '{resources.gpu.device_name}' is available, "
                    "while inference ran on CPU."
                ),
                evidence=[f"device={resources.gpu.device_name}"],
            )
        )

    if artifact.requires_trust_opt_in is True:
        recommendations.append(
            DeploymentRecommendation(
                recommendation_id="rec_safer_artifact_format",
                priority=SeverityLevel.MEDIUM,
                title="Prefer declarative serialization (e.g., ONNX / SafeTensors) over pickle",
                reason=f"Artifact '{artifact.detected_format}' relies on pickle deserialization.",
                evidence=[f"detected_format={artifact.detected_format}"],
                suggested_action=(
                    "Export to ONNX or enforce cryptographic checksum verification "
                    "prior to loading."
                ),
                expected_benefit=(
                    "Eliminates arbitrary code execution risks on model deserialization."
                ),
                related_constraint_or_finding="artifact_security",
            )
        )

    if concurrency.executed and (concurrency.error_rate or 0.0) > 0.0:
        bottlenecks.append(
            DeploymentBottleneckFinding(
                finding_id="bn_concurrency_errors",
                category="concurrency",
                severity=SeverityLevel.HIGH,
                title="Concurrent prediction failures detected",
                description=f"Concurrent load produced error rate {concurrency.error_rate:.3f}.",
                evidence=[
                    f"error_rate={concurrency.error_rate:.3f}",
                    f"workers={concurrency.num_workers}",
                ],
            )
        )
        recommendations.append(
            DeploymentRecommendation(
                recommendation_id="rec_process_workers",
                priority=SeverityLevel.HIGH,
                title="Serve with isolated worker processes rather than shared threads",
                reason="Concurrent threaded predictions experienced non-zero error rate.",
                evidence=[
                    f"failed_requests={concurrency.failed_requests}/{concurrency.total_requests}"
                ],
                suggested_action=(
                    "Deploy multiple single-threaded worker processes (workers=1 per process) "
                    "behind load balancer."
                ),
                expected_benefit=(
                    "Prevents thread-safety contention and prediction failures "
                    "under concurrent load."
                ),
                related_constraint_or_finding="bn_concurrency_errors",
            )
        )

    failed_hard = [c for c in constraint_results if c.status == ConstraintStatus.FAIL]
    inconclusive_hard = [c for c in constraint_results if c.status == ConstraintStatus.INCONCLUSIVE]
    failed_soft = [c for c in soft_preference_results if c.status == ConstraintStatus.FAIL]

    for c in failed_hard:
        bottlenecks.append(
            DeploymentBottleneckFinding(
                finding_id=f"bn_constraint_{c.constraint_name}",
                category="constraint",
                severity=SeverityLevel.CRITICAL,
                title=f"Hard deployment constraint violated: {c.constraint_name}",
                description=c.explanation,
                evidence=[f"required={c.required_threshold}", f"measured={c.measured_value}"],
                related_constraint=c.constraint_name,
            )
        )
        recommendations.append(
            DeploymentRecommendation(
                recommendation_id=f"rec_constraint_{c.constraint_name}",
                priority=SeverityLevel.CRITICAL,
                title=f"Meet hard constraint '{c.constraint_name}' before production rollout",
                reason=c.explanation,
                evidence=[f"required={c.required_threshold}", f"measured={c.measured_value}"],
                suggested_action=(
                    f"Optimize model/runtime or scale hardware until {c.constraint_name} "
                    f"meets {c.required_threshold}."
                ),
                expected_benefit=f"Unblocks production gate {c.constraint_name}.",
                related_constraint_or_finding=c.constraint_name,
            )
        )

    # Conservative diagnosis classification
    if (
        latency.failed
        or environment.compatibility_status == CompatibilityStatus.INCOMPATIBLE
        or bool(failed_hard)
        or (readiness_score is not None and readiness_score < config.thresholds.warn_min)
    ):
        status = ReadinessStatus.NOT_READY
        reasons: list[str] = []
        if latency.failed:
            reasons.append("primary inference failed")
        if environment.compatibility_status == CompatibilityStatus.INCOMPATIBLE:
            reasons.append("missing required runtime dependencies")
        if failed_hard:
            names = ", ".join(c.constraint_name for c in failed_hard)
            reasons.append(f"hard constraint violation(s): {names}")
        if readiness_score is not None and readiness_score < config.thresholds.warn_min:
            reasons.append(
                f"readiness score {readiness_score:.1f} < {config.thresholds.warn_min:.1f}"
            )
        rationale = "NOT_READY: " + "; ".join(reasons) + "."
    elif readiness_score is None or bool(inconclusive_hard):
        status = ReadinessStatus.INCONCLUSIVE
        if readiness_score is None:
            rationale = (
                f"INCONCLUSIVE: Insufficient telemetry coverage "
                f"({evaluated_count}/7 dimensions, {coverage * 100:.0f}% weight coverage)."
            )
        else:
            names = ", ".join(c.constraint_name for c in inconclusive_hard)
            rationale = (
                f"INCONCLUSIVE: Configured hard constraint(s) [{names}] could not be measured."
            )
    elif (
        readiness_score < config.thresholds.ready_min
        or bool(failed_soft)
        or environment.compatibility_status == CompatibilityStatus.POTENTIALLY_COMPATIBLE
        or any(b.severity in (SeverityLevel.HIGH, SeverityLevel.MEDIUM) for b in bottlenecks)
        or bool(warnings)
    ):
        status = ReadinessStatus.READY_WITH_WARNINGS
        warn_reasons: list[str] = []
        if readiness_score < config.thresholds.ready_min:
            warn_reasons.append(
                f"score {readiness_score:.1f} < {config.thresholds.ready_min:.1f}"
            )
        if failed_soft:
            warn_reasons.append(
                "missed soft target(s): " + ", ".join(c.constraint_name for c in failed_soft)
            )
        if environment.compatibility_status == CompatibilityStatus.POTENTIALLY_COMPATIBLE:
            warn_reasons.append("environment warnings present")
        if bottlenecks:
            warn_reasons.append(f"{len(bottlenecks)} operational bottleneck(s)")
        rationale = "READY_WITH_WARNINGS: " + (
            "; ".join(warn_reasons) if warn_reasons else "minor operational caveats noted"
        ) + "."
    else:
        status = ReadinessStatus.READY
        rationale = (
            f"READY: All measured constraints passed and readiness score "
            f"({readiness_score:.1f}/100) meets target threshold "
            f"({config.thresholds.ready_min:.1f})."
        )

    return (
        dim_map,
        effective_weights,
        readiness_score,
        round(coverage, 4),
        evaluated_count,
        status,
        rationale,
        bottlenecks,
        recommendations,
        warnings,
    )


__all__ = ["compute_readiness_synthesis"]
