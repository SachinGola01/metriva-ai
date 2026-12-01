"""Multi-dimensional 0-100 Model Health Score Engine with honest coverage tracking."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from metriva.ai.advisor import ImprovementAdvisorEngine
from metriva.ai.config import AdvisorConfig, HealthScoreConfig, HealthStatus, HealthThresholds
from metriva.ai.inputs import AuditBundle, normalize_audit_bundle
from metriva.ai.results import AdvisorResult, HealthDimensionScore, ModelHealthResult
from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import AuditStatus, SeverityLevel, TaskType
from metriva.generalization.config import GeneralizationDiagnosis

_DIMENSION_KEYS: tuple[str, ...] = (
    "prediction_quality",
    "generalization",
    "data_quality",
    "robustness",
    "reliability",
    "deployment_performance",
)


def _clamp100(val: float) -> float:
    return float(min(100.0, max(0.0, val)))


def classify_health_status(score: float | None, thresholds: HealthThresholds) -> HealthStatus:
    """Map a 0-100 score onto canonical HealthStatus categories."""
    if score is None:
        return HealthStatus.INCONCLUSIVE
    if score >= thresholds.excellent_min:
        return HealthStatus.EXCELLENT
    if score >= thresholds.good_min:
        return HealthStatus.GOOD
    if score >= thresholds.moderate_min:
        return HealthStatus.MODERATE
    if score >= thresholds.poor_min:
        return HealthStatus.POOR
    return HealthStatus.CRITICAL


def _score_prediction_quality(
    bundle: AuditBundle,
    cfg: HealthScoreConfig,
    cfg_weight: float,
) -> HealthDimensionScore:
    ev = bundle.evaluation
    uv = bundle.universal
    if ev is None:
        if uv is not None and uv.object_detection is not None:
            od = uv.object_detection
            sc = round(_clamp100(((od.map + od.f1) / 2.0) * 100.0), 2)
            return HealthDimensionScore(
                dimension="prediction_quality",
                available=True,
                score=sc,
                status=classify_health_status(sc, cfg.thresholds),
                configured_weight=cfg_weight,
                effective_weight=cfg_weight,
                weighted_contribution=None,
                evidence=[f"mAP={od.map:.4f}", f"f1={od.f1:.4f}"],
                explanation=f"Detection quality scored {sc:.1f}/100 from mAP and F1.",
                normalization_method="Mean of detection mAP and F1 scaled to [0, 100].",
            )
        if uv is not None and uv.anomaly_evaluation is not None:
            an = uv.anomaly_evaluation
            sc = round(_clamp100(((an.f1 + (1.0 - an.false_positive_rate)) / 2.0) * 100.0), 2)
            return HealthDimensionScore(
                dimension="prediction_quality",
                available=True,
                score=sc,
                status=classify_health_status(sc, cfg.thresholds),
                configured_weight=cfg_weight,
                effective_weight=cfg_weight,
                weighted_contribution=None,
                evidence=[f"f1={an.f1:.4f}", f"fpr={an.false_positive_rate:.4f}"],
                explanation=f"Anomaly quality scored {sc:.1f}/100 from F1 and (1 - FPR).",
                normalization_method="Mean of F1 and (1 - FPR) scaled to [0, 100].",
            )
        return HealthDimensionScore(
            dimension="prediction_quality",
            available=False,
            score=None,
            status=HealthStatus.INCONCLUSIVE,
            configured_weight=cfg_weight,
            effective_weight=0.0,
            weighted_contribution=None,
            explanation="Prediction quality unavailable because EvaluationResult was not supplied.",
            normalization_method="not_evaluated",
            unavailable_reason="No evaluation result.",
        )

    metrics = ev.metrics
    components: list[float] = []
    used_names: list[str] = []

    if ev.task_type in (
        TaskType.BINARY_CLASSIFICATION,
        TaskType.MULTICLASS_CLASSIFICATION,
        TaskType.IMAGE_CLASSIFICATION,
        TaskType.TEXT_CLASSIFICATION,
        TaskType.SENTIMENT_ANALYSIS,
    ):
        cand_keys = (
            ("accuracy", "balanced_accuracy", "f1", "roc_auc")
            if ev.task_type == TaskType.BINARY_CLASSIFICATION
            else ("accuracy", "balanced_accuracy", "f1_macro", "f1", "roc_auc", "roc_auc_ovr")
        )
        for mid in cand_keys:
            val = metrics.get(mid)
            if val is not None:
                components.append(_clamp100(val * 100.0))
                used_names.append(f"{mid}={val:.4f}")
        if not components and (mcc := metrics.get("mcc")) is not None:
            components.append(_clamp100((mcc + 1.0) * 50.0))
            used_names.append(f"mcc={mcc:.4f}")
        norm_desc = "Mean of bounded classification metrics scaled to [0, 100]."
    elif ev.task_type == TaskType.MULTILABEL_CLASSIFICATION:
        for mid in ("exact_match", "f1_macro", "f1_micro", "roc_auc"):
            val = metrics.get(mid)
            if val is not None:
                components.append(_clamp100(val * 100.0))
                used_names.append(f"{mid}={val:.4f}")
        if (hl := metrics.get("hamming_loss")) is not None:
            components.append(_clamp100((1.0 - hl) * 100.0))
            used_names.append(f"1-hamming_loss={1.0 - hl:.4f}")
        norm_desc = "Mean of bounded multilabel metrics and (1 - hamming_loss) scaled to [0, 100]."
    elif ev.task_type in (TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING):
        for mid in ("r2", "explained_variance"):
            val = metrics.get(mid)
            if val is not None:
                components.append(_clamp100(val * 100.0))
                used_names.append(f"{mid}={val:.4f}")
        if (mape := metrics.get("mape")) is not None and components:
            components.append(_clamp100((1.0 - min(1.0, max(0.0, mape))) * 100.0))
            used_names.append(f"mape={mape:.4f}")
        norm_desc = (
            "Scale-free regression/forecast fit from clamped R² / explained_variance "
            "(and bounded 1-MAPE) on [0, 100]."
        )
    elif ev.task_type in CLASSIFICATION_TASKS:
        norm_desc = "Classification metrics scaled to [0, 100]."
    else:
        if (sil := metrics.get("silhouette")) is not None:
            components.append(_clamp100((sil + 1.0) * 50.0))
            used_names.append(f"silhouette={sil:.4f}")
        if (db := metrics.get("davies_bouldin")) is not None:
            components.append(_clamp100(100.0 / (1.0 + max(0.0, db))))
            used_names.append(f"davies_bouldin={db:.4f}")
        norm_desc = "Normalized clustering metrics ((silhouette+1)*50 and 100/(1+davies_bouldin))."

    if not components:
        return HealthDimensionScore(
            dimension="prediction_quality",
            available=False,
            score=None,
            status=HealthStatus.INCONCLUSIVE,
            configured_weight=cfg_weight,
            effective_weight=0.0,
            weighted_contribution=None,
            explanation=(
                "Evaluated metrics lack normalized bounded/scale-free scores "
                "(e.g., R² missing for regression)."
            ),
            normalization_method="unbounded_metrics_unavailable",
            unavailable_reason="No scale-normalized prediction metric available.",
        )

    score = round(float(sum(components) / len(components)), 2)
    status = classify_health_status(score, cfg.thresholds)
    return HealthDimensionScore(
        dimension="prediction_quality",
        available=True,
        score=score,
        status=status,
        configured_weight=cfg_weight,
        effective_weight=cfg_weight,
        weighted_contribution=None,
        evidence=used_names,
        explanation=f"Prediction quality scored {score:.1f}/100 across {', '.join(used_names)}.",
        normalization_method=norm_desc,
    )


def _score_generalization(
    bundle: AuditBundle,
    cfg: HealthScoreConfig,
    cfg_weight: float,
) -> HealthDimensionScore:
    gen = bundle.generalization
    if gen is None or gen.diagnosis == GeneralizationDiagnosis.INCONCLUSIVE:
        reason = (
            "GeneralizationResult is inconclusive (missing training/validation splits)."
            if gen is not None
            else "No GeneralizationResult supplied (requires train and test splits)."
        )
        return HealthDimensionScore(
            dimension="generalization",
            available=False,
            score=None,
            status=HealthStatus.INCONCLUSIVE,
            configured_weight=cfg_weight,
            effective_weight=0.0,
            weighted_contribution=None,
            explanation=reason,
            normalization_method="not_evaluated",
            unavailable_reason=reason,
        )

    base_map = {
        GeneralizationDiagnosis.GOOD_GENERALIZATION: 95.0,
        GeneralizationDiagnosis.HIGH_VARIANCE: 68.0,
        GeneralizationDiagnosis.UNDERFITTING: 58.0,
        GeneralizationDiagnosis.OVERFITTING: 66.0,
    }
    sev_penalty = {
        SeverityLevel.LOW: 0.0,
        SeverityLevel.MEDIUM: 8.0,
        SeverityLevel.HIGH: 18.0,
        SeverityLevel.CRITICAL: 30.0,
    }
    base = base_map.get(gen.diagnosis, 70.0)
    gap_obj = gen.generalization_gap
    gap_pen = 0.0
    if gap_obj is not None and gap_obj.generalization_gap is not None:
        gap_mag = max(0.0, float(gap_obj.generalization_gap))
        # Bounded metrics in [0,1] scale gap 0.15 -> ~15 points; cap smoothly at 30.
        rel_mag = (
            abs(float(gap_obj.relative_gap)) * 35.0
            if gap_obj.relative_gap is not None
            else gap_mag * 80.0
        )
        gap_pen = min(30.0, rel_mag)

    raw_score = base - sev_penalty.get(gen.severity, 5.0) - gap_pen
    if (
        gen.learning_curve is not None
        and gen.learning_curve.executed
        and gen.learning_curve.validation_score_std is not None
    ):
        raw_score -= min(12.0, float(gen.learning_curve.validation_score_std) * 100.0)

    score = round(_clamp100(raw_score), 2)
    status = classify_health_status(score, cfg.thresholds)
    gap_val = gap_obj.generalization_gap if gap_obj else None
    ev_list = [
        f"diagnosis={gen.diagnosis.value} ({gen.severity.value})",
        f"train={gen.training_score}, val={gen.validation_score}, gap={gap_val}",
    ]
    return HealthDimensionScore(
        dimension="generalization",
        available=True,
        score=score,
        status=status,
        configured_weight=cfg_weight,
        effective_weight=cfg_weight,
        weighted_contribution=None,
        evidence=ev_list,
        explanation=(
            f"Generalization scored {score:.1f}/100 based on diagnosis "
            f"'{gen.diagnosis.value}' and generalization gap={gap_val}."
        ),
        normalization_method=(
            "Diagnosis base score minus severity, relative gap, "
            "and CV-std penalties clamped to [0, 100]."
        ),
    )


def _score_data_quality(
    bundle: AuditBundle,
    cfg: HealthScoreConfig,
    cfg_weight: float,
) -> HealthDimensionScore:
    dq = bundle.data_quality
    if dq is None:
        uv = bundle.universal
        if uv is not None and uv.image_quality is not None and uv.image_quality.total_samples > 0:
            iq = uv.image_quality
            valid_ratio = iq.valid_image_count / iq.total_samples
            sc = round(_clamp100(valid_ratio * 100.0 - iq.invalid_bbox_count * 5.0), 2)
            return HealthDimensionScore(
                dimension="data_quality",
                available=True,
                score=sc,
                status=classify_health_status(sc, cfg.thresholds),
                configured_weight=cfg_weight,
                effective_weight=cfg_weight,
                weighted_contribution=None,
                evidence=[f"valid_images={iq.valid_image_count}/{iq.total_samples}"],
                explanation=f"Vision data quality scored {sc:.1f}/100.",
                normalization_method="Valid image ratio minus annotation invalidity penalties.",
            )
        if uv is not None and uv.text_quality is not None and uv.text_quality.total_samples > 0:
            tq = uv.text_quality
            defect = tq.empty_text_count + tq.missing_text_count + tq.invalid_encoding_count
            clean_ratio = max(0.0, (tq.total_samples - defect) / tq.total_samples)
            leak_pen = 20.0 if tq.train_test_overlap_count > 0 else 0.0
            sc = round(_clamp100(clean_ratio * 100.0 - leak_pen), 2)
            return HealthDimensionScore(
                dimension="data_quality",
                available=True,
                score=sc,
                status=classify_health_status(sc, cfg.thresholds),
                configured_weight=cfg_weight,
                effective_weight=cfg_weight,
                weighted_contribution=None,
                evidence=[
                    f"clean_ratio={clean_ratio:.3f}",
                    f"overlap={tq.train_test_overlap_count}",
                ],
                explanation=f"NLP text quality scored {sc:.1f}/100.",
                normalization_method="Clean text ratio minus train/test overlap penalty.",
            )
        if (
            uv is not None
            and uv.time_series_quality is not None
            and uv.time_series_quality.observation_count > 0
        ):
            tsq = uv.time_series_quality
            pen = (
                tsq.out_of_order_count * 10.0
                + tsq.gap_count * 5.0
                + (25.0 if tsq.future_leakage_suspected else 0.0)
            )
            sc = round(_clamp100(100.0 - pen), 2)
            return HealthDimensionScore(
                dimension="data_quality",
                available=True,
                score=sc,
                status=classify_health_status(sc, cfg.thresholds),
                configured_weight=cfg_weight,
                effective_weight=cfg_weight,
                weighted_contribution=None,
                evidence=[
                    f"out_of_order={tsq.out_of_order_count}",
                    f"future_leakage={tsq.future_leakage_suspected}",
                ],
                explanation=f"Time-series temporal quality scored {sc:.1f}/100.",
                normalization_method=(
                    "Temporal integrity score minus ordering/gap/leakage penalties."
                ),
            )
        return HealthDimensionScore(
            dimension="data_quality",
            available=False,
            score=None,
            status=HealthStatus.INCONCLUSIVE,
            configured_weight=cfg_weight,
            effective_weight=0.0,
            weighted_contribution=None,
            explanation="Data quality unavailable because DataQualityResult was not supplied.",
            normalization_method="not_evaluated",
            unavailable_reason="No data quality result.",
        )

    base = float(dq.score.overall_score)
    confirmed_leak = sum(1 for f in dq.leakage.findings if f.confirmed)
    suspected_leak = len(dq.leakage.findings) - confirmed_leak
    leak_penalty = min(35.0, confirmed_leak * 15.0 + suspected_leak * 7.5)
    score = round(_clamp100(base - leak_penalty), 2)
    status = classify_health_status(score, cfg.thresholds)
    ev_list = [
        f"data_quality_score={base:.1f}/100",
        f"missing_pct={dq.missing_values.overall_missing_pct:.4f}",
        f"leakage_findings={len(dq.leakage.findings)} ({confirmed_leak} confirmed)",
    ]
    return HealthDimensionScore(
        dimension="data_quality",
        available=True,
        score=score,
        status=status,
        configured_weight=cfg_weight,
        effective_weight=cfg_weight,
        weighted_contribution=None,
        evidence=ev_list,
        explanation=(
            f"Data quality scored {score:.1f}/100 from DataQualityEngine "
            f"({base:.1f}) minus leakage risk penalty ({leak_penalty:.1f})."
        ),
        normalization_method=(
            "DataQualityResult.score.overall_score minus bounded "
            "confirmed/suspected leakage penalty."
        ),
    )


def _score_robustness(
    bundle: AuditBundle,
    cfg: HealthScoreConfig,
    cfg_weight: float,
) -> HealthDimensionScore:
    rob = bundle.robustness
    pert = bundle.perturbation
    if rob is not None:
        score = round(_clamp100(float(rob.score.overall_score)), 2)
        applied = sum(1 for sc in rob.scenarios if sc.applied)
        ev_list = [
            f"robustness_score={score:.1f}/100",
            f"scenarios_applied={applied}/{len(rob.scenarios)}",
        ]
        norm_desc = "Direct RobustnessResult.score.overall_score (0-100)."
    elif pert is not None and pert.prediction_stability_score is not None:
        score = round(_clamp100(float(pert.prediction_stability_score)), 2)
        ev_list = [
            f"prediction_stability_score={score:.1f}/100",
            f"mean_label_flip_rate={pert.mean_label_flip_rate}",
        ]
        norm_desc = "PerturbationAnalysisReport.prediction_stability_score (0-100)."
    elif bundle.universal is not None and any(
        s.executed for s in bundle.universal.robustness_scenarios
    ):
        exec_sc = [s for s in bundle.universal.robustness_scenarios if s.executed]
        cons_vals = [
            float(s.prediction_consistency) * 100.0
            if s.prediction_consistency is not None
            else _clamp100(100.0 * (1.0 - min(1.0, float(s.relative_degradation or 0.0))))
            for s in exec_sc
        ]
        score = round(_clamp100(float(sum(cons_vals) / len(cons_vals))), 2)
        ev_list = [f"domain_scenarios={len(exec_sc)}", f"mean_resilience={score:.1f}/100"]
        norm_desc = "Mean prediction consistency / bounded stability across domain scenarios."
    else:
        return HealthDimensionScore(
            dimension="robustness",
            available=False,
            score=None,
            status=HealthStatus.INCONCLUSIVE,
            configured_weight=cfg_weight,
            effective_weight=0.0,
            weighted_contribution=None,
            explanation=(
                "Robustness unavailable because no RobustnessResult or "
                "PerturbationAnalysisReport was supplied."
            ),
            normalization_method="not_evaluated",
            unavailable_reason="No robustness/perturbation result.",
        )

    status = classify_health_status(score, cfg.thresholds)
    return HealthDimensionScore(
        dimension="robustness",
        available=True,
        score=score,
        status=status,
        configured_weight=cfg_weight,
        effective_weight=cfg_weight,
        weighted_contribution=None,
        evidence=ev_list,
        explanation=f"Robustness scored {score:.1f}/100 across tested perturbations.",
        normalization_method=norm_desc,
    )


def _score_reliability(
    bundle: AuditBundle,
    cfg: HealthScoreConfig,
    cfg_weight: float,
) -> HealthDimensionScore:
    """Score model/evaluation trustworthiness separately from prediction accuracy."""
    signals_present = any(
        (
            bundle.data_quality is not None,
            bundle.drift is not None,
            bundle.perturbation is not None,
            bundle.robustness is not None,
            bundle.audit_status is not None,
            bool(bundle.failed_checks),
        )
    )
    if not signals_present:
        return HealthDimensionScore(
            dimension="reliability",
            available=False,
            score=None,
            status=HealthStatus.INCONCLUSIVE,
            configured_weight=cfg_weight,
            effective_weight=0.0,
            weighted_contribution=None,
            explanation=(
                "Reliability unavailable: no leakage, drift, stability, "
                "or audit-status checks supplied."
            ),
            normalization_method="not_evaluated",
            unavailable_reason="No reliability signals supplied.",
        )

    score = 100.0
    ev_list: list[str] = []

    if bundle.audit_status == AuditStatus.FAILED:
        score -= 35.0
        ev_list.append("audit_status=failed (-35)")
    if bundle.failed_checks:
        pen = min(40.0, len(bundle.failed_checks) * 20.0)
        score -= pen
        ev_list.append(f"failed_checks={len(bundle.failed_checks)} (-{pen:.0f})")

    if bundle.data_quality is not None:
        leak_findings = bundle.data_quality.leakage.findings
        confirmed = sum(1 for f in leak_findings if f.confirmed)
        suspected = len(leak_findings) - confirmed
        if confirmed > 0 or suspected > 0:
            leak_pen = min(45.0, confirmed * 30.0 + suspected * 15.0)
            score -= leak_pen
            ev_list.append(
                f"leakage_findings={len(leak_findings)} ({confirmed} confirmed, -{leak_pen:.0f})"
            )
        miss = bundle.data_quality.missing_values.overall_missing_pct
        if miss >= 0.25:
            score -= 20.0
            ev_list.append(f"critical_missingness={miss:.2f} (-20)")
        elif miss >= 0.10:
            score -= 10.0
            ev_list.append(f"elevated_missingness={miss:.2f} (-10)")

    if bundle.drift is not None:
        d = bundle.drift
        if d.concept_drift.concept_drift_suspected:
            score -= 25.0
            ev_list.append("concept_drift_suspected=True (-25)")
        elif d.score.drift_severity_score > 0.0:
            drift_pen = min(30.0, d.score.drift_severity_score * 0.35)
            score -= drift_pen
            ev_list.append(f"drift_severity={d.score.drift_severity_score:.1f} (-{drift_pen:.1f})")

    stab = (
        bundle.perturbation.prediction_stability_score
        if bundle.perturbation is not None
        else None
    )
    if stab is not None:
        if stab < 90.0:
            stab_pen = min(30.0, (100.0 - float(stab)) * 0.35)
            score -= stab_pen
            ev_list.append(f"prediction_stability={stab:.1f}/100 (-{stab_pen:.1f})")
        else:
            ev_list.append(f"prediction_stability={stab:.1f}/100")

    if not ev_list:
        ev_list.append("No leakage, failed audit checks, severe drift, or instability observed.")

    final_score = round(_clamp100(score), 2)
    status = classify_health_status(final_score, cfg.thresholds)
    return HealthDimensionScore(
        dimension="reliability",
        available=True,
        score=final_score,
        status=status,
        configured_weight=cfg_weight,
        effective_weight=cfg_weight,
        weighted_contribution=None,
        evidence=ev_list,
        explanation=(
            f"Reliability scored {final_score:.1f}/100 from operational trust checks "
            "(leakage integrity, failed checks, drift, prediction stability, missingness)."
        ),
        normalization_method=(
            "100 minus explicit deductions for leakage, failed checks, drift, "
            "instability, and severe missingness."
        ),
    )


def _score_target_ratio(observed: float, target: float) -> float:
    """Map lower-is-better metric vs target budget smoothly onto [0, 100]."""
    if observed <= 0.25 * target:
        return 100.0
    if observed <= target:
        # Linear drop from 100 (at 0.25*target) to 75 (at target)
        frac = (observed - 0.25 * target) / (0.75 * target)
        return float(100.0 - 25.0 * frac)
    return float(max(0.0, 75.0 * (target / observed)))


def _score_deployment_performance(
    bundle: AuditBundle,
    cfg: HealthScoreConfig,
    cfg_weight: float,
) -> HealthDimensionScore:
    bench = bundle.benchmark
    if bench is None or not bench.executed:
        return HealthDimensionScore(
            dimension="deployment_performance",
            available=False,
            score=None,
            status=HealthStatus.INCONCLUSIVE,
            configured_weight=cfg_weight,
            effective_weight=0.0,
            weighted_contribution=None,
            explanation=(
                "Deployment performance unavailable because ModelBenchmarkResult "
                "was not executed/supplied."
            ),
            normalization_method="not_evaluated",
            unavailable_reason="No benchmark result.",
        )

    sub_scores: list[float] = []
    ev_list: list[str] = []

    lat = (
        bench.batch_latency.mean_ms
        if bench.batch_latency is not None
        else (bench.single_sample_latency.mean_ms if bench.single_sample_latency else None)
    )
    if lat is not None:
        s_lat = _score_target_ratio(float(lat), cfg.deployment_latency_target_ms)
        sub_scores.append(s_lat)
        ev_list.append(
            f"mean_latency_ms={lat:.2f}ms (target={cfg.deployment_latency_target_ms:.0f}ms)"
        )

    size_mb = bench.resources.artifact_size_mb
    if size_mb is not None:
        s_size = _score_target_ratio(float(size_mb), cfg.deployment_size_target_mb)
        sub_scores.append(s_size)
        ev_list.append(
            f"artifact_size_mb={size_mb:.3f}MB (target={cfg.deployment_size_target_mb:.0f}MB)"
        )

    mem_mb = (
        bench.resources.process_rss_mb
        if bench.resources.process_rss_mb is not None
        else (
            float(bench.resources.tracemalloc_peak_kb / 1024.0)
            if bench.resources.tracemalloc_peak_kb is not None
            else None
        )
    )
    if mem_mb is not None:
        s_mem = _score_target_ratio(float(mem_mb), cfg.deployment_memory_target_mb)
        sub_scores.append(s_mem)
        ev_list.append(f"memory_mb={mem_mb:.2f}MB (target={cfg.deployment_memory_target_mb:.0f}MB)")

    if not sub_scores:
        return HealthDimensionScore(
            dimension="deployment_performance",
            available=False,
            score=None,
            status=HealthStatus.INCONCLUSIVE,
            configured_weight=cfg_weight,
            effective_weight=0.0,
            weighted_contribution=None,
            explanation="Benchmark executed without latency or resource telemetry.",
            normalization_method="not_evaluated",
            unavailable_reason="No benchmark sub-metrics.",
        )

    score = round(_clamp100(float(sum(sub_scores) / len(sub_scores))), 2)
    status = classify_health_status(score, cfg.thresholds)
    return HealthDimensionScore(
        dimension="deployment_performance",
        available=True,
        score=score,
        status=status,
        configured_weight=cfg_weight,
        effective_weight=cfg_weight,
        weighted_contribution=None,
        evidence=ev_list,
        explanation=f"Deployment performance scored {score:.1f}/100 from {', '.join(ev_list)}.",
        normalization_method=(
            "Mean target-budget efficiency scores for latency, artifact size, "
            "and memory on [0, 100]."
        ),
    )


class ModelHealthEngine:
    """Shared 0-100 multi-dimensional Model Health Score Engine across SDK, CLI, and Web."""

    def __init__(self, advisor_engine: ImprovementAdvisorEngine | None = None) -> None:
        self.advisor_engine = advisor_engine or ImprovementAdvisorEngine()

    def calculate(
        self,
        *,
        report: Any = None,
        evaluation: Any = None,
        data_quality: Any = None,
        generalization: Any = None,
        robustness: Any = None,
        perturbation: Any = None,
        drift: Any = None,
        explainability: Any = None,
        benchmark: Any = None,
        comparison: Any = None,
        universal: Any = None,
        advanced_testing: Any = None,
        advisor_result: AdvisorResult | None = None,
        config: HealthScoreConfig | None = None,
    ) -> ModelHealthResult:
        """Compute normalized 0-100 Model Health Score with transparent coverage reporting."""
        start_perf = time.perf_counter()
        calculated_at = datetime.now(timezone.utc)
        cfg = config or HealthScoreConfig()

        bundle: AuditBundle = normalize_audit_bundle(
            report=report,
            evaluation=evaluation,
            data_quality=data_quality,
            generalization=generalization,
            robustness=robustness,
            perturbation=perturbation,
            drift=drift,
            explainability=explainability,
            benchmark=benchmark,
            comparison=comparison,
            universal=universal,
            advanced_testing=advanced_testing,
        )

        # Reuse precomputed AdvisorResult cleanly if supplied; else synthesize without re-auditing.
        advised: AdvisorResult = advisor_result or self.advisor_engine.advise(
            report=report,
            evaluation=bundle.evaluation,
            data_quality=bundle.data_quality,
            generalization=bundle.generalization,
            robustness=bundle.robustness,
            perturbation=bundle.perturbation,
            drift=bundle.drift,
            explainability=bundle.explainability,
            benchmark=bundle.benchmark,
            comparison=bundle.comparison,
            universal=bundle.universal,
            advanced_testing=bundle.advanced_testing,
            config=AdvisorConfig(max_recommendations=10),
        )

        norm_weights = cfg.weights.normalized()
        scorers = {
            "prediction_quality": _score_prediction_quality(
                bundle, cfg, norm_weights["prediction_quality"]
            ),
            "generalization": _score_generalization(bundle, cfg, norm_weights["generalization"]),
            "data_quality": _score_data_quality(bundle, cfg, norm_weights["data_quality"]),
            "robustness": _score_robustness(bundle, cfg, norm_weights["robustness"]),
            "reliability": _score_reliability(bundle, cfg, norm_weights["reliability"]),
            "deployment_performance": _score_deployment_performance(
                bundle, cfg, norm_weights["deployment_performance"]
            ),
        }

        available_keys = [
            k
            for k in _DIMENSION_KEYS
            if scorers[k].available and scorers[k].score is not None
        ]
        evaluated_count = len(available_keys)
        coverage = float(sum(norm_weights[k] for k in available_keys))

        missing_dims: dict[str, str] = {
            k: scorers[k].unavailable_reason or "Not evaluated."
            for k in _DIMENSION_KEYS
            if k not in available_keys
        }

        effective_weights: dict[str, float] = {k: 0.0 for k in _DIMENSION_KEYS}
        final_dims: dict[str, HealthDimensionScore] = {}
        weighted_total = 0.0
        overall_score: float | None = None

        for k in _DIMENSION_KEYS:
            dim = scorers[k]
            if k in available_keys and coverage > 0.0 and dim.score is not None:
                eff_w = float(norm_weights[k] / coverage)
                contrib = float(dim.score * eff_w)
                weighted_total += contrib
                effective_weights[k] = eff_w
                final_dims[k] = dim.model_copy(
                    update={
                        "effective_weight": eff_w,
                        "weighted_contribution": round(contrib, 4),
                    }
                )
            else:
                final_dims[k] = dim

        warnings: list[str] = []
        sufficient_evidence = (
            evaluated_count >= cfg.thresholds.min_dimensions_for_score
            and coverage >= cfg.thresholds.min_coverage_for_score
        )

        if not sufficient_evidence:
            overall_score = None
            overall_status = HealthStatus.INCONCLUSIVE
            warnings.append(
                f"Insufficient evidence for overall health score: evaluated "
                f"{evaluated_count}/{len(_DIMENSION_KEYS)} dimensions "
                f"({coverage * 100.0:.0f}% weight coverage; requires >= "
                f"{cfg.thresholds.min_dimensions_for_score} dimensions and "
                f"{cfg.thresholds.min_coverage_for_score * 100.0:.0f}% coverage)."
            )
            explanation = (
                "Health score is INCONCLUSIVE because too few audit dimensions were measured; "
                "partial dimensions were not padded into a synthetic score."
            )
        else:
            overall_score = round(_clamp100(weighted_total), 2)
            overall_status = classify_health_status(overall_score, cfg.thresholds)
            if missing_dims:
                warnings.append(
                    f"Partial health coverage ({evaluated_count}/{len(_DIMENSION_KEYS)} "
                    f"dimensions, {coverage * 100.0:.0f}% weight coverage). Missing: "
                    f"{', '.join(missing_dims.keys())}. Weights re-normalized strictly across "
                    "evaluated dimensions."
                )
            explanation = (
                f"Overall health is {overall_score:.1f}/100 ({overall_status.value.upper()}) "
                f"across {evaluated_count}/{len(_DIMENSION_KEYS)} evaluated dimensions "
                f"({coverage * 100.0:.0f}% weight coverage)."
            )

        main_concerns = [
            f"{issue.title}: {issue.observed_evidence[0].summary}"
            if issue.observed_evidence
            else issue.title
            for issue in advised.issues[:6]
        ]
        top_recs = [
            f"[{rec.priority.value.upper()}] {rec.title}"
            for rec in advised.recommendations[:5]
        ]
        all_evidence = [
            f"{k}: {final_dims[k].score:.1f}/100 (weight={final_dims[k].effective_weight:.2f})"
            for k in available_keys
            if final_dims[k].score is not None
        ]

        return ModelHealthResult(
            model_name=bundle.model_name,
            overall_score=overall_score,
            status=overall_status,
            dimension_scores=final_dims,
            dimension_weights=cfg.weights,
            effective_weights=effective_weights,
            evaluated_dimension_count=evaluated_count,
            total_dimension_count=len(_DIMENSION_KEYS),
            score_coverage=round(coverage, 4),
            missing_dimensions=missing_dims,
            main_concerns=main_concerns,
            top_recommendations=top_recs,
            evidence=all_evidence,
            explanation=explanation,
            methodology=(
                "Each available dimension is normalized to 0-100 cleanly without treating "
                "missing dimensions as zero; configured weights are re-normalized strictly over "
                "evaluated dimensions."
            ),
            warnings=warnings,
            duration_seconds=max(0.0, time.perf_counter() - start_perf),
            calculated_at=calculated_at,
        )


__all__ = ["ModelHealthEngine", "classify_health_status"]
