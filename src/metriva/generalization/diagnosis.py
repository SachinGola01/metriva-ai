"""Evidence-based diagnosis and root-cause synthesis for generalization behavior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import SeverityLevel, TaskType
from metriva.evaluation.metrics import OptimizationDirection
from metriva.generalization.analyzer import EvaluatedSplitPair
from metriva.generalization.config import (
    DEFAULT_METRIC_THRESHOLD_PROFILES,
    EvidenceStrength,
    GeneralizationConfig,
    GeneralizationDiagnosis,
    MetricGapThresholds,
)
from metriva.generalization.results import (
    LearningCurveReport,
    MetricGapSummary,
    ObservedEvidence,
    PossibleCause,
)


@dataclass(frozen=True)
class DiagnosisOutcome:
    """Internal diagnosis, severity, confidence, evidence, and possible-cause bundle."""

    diagnosis: GeneralizationDiagnosis
    confidence: EvidenceStrength
    severity: SeverityLevel
    rationale: str
    observed_evidence: list[ObservedEvidence]
    possible_causes: list[PossibleCause]
    warnings: list[str]


def _is_poor_score(
    score: float | None,
    direction: OptimizationDirection,
    thresholds: MetricGapThresholds,
) -> bool | None:
    if score is None:
        return None
    poor = thresholds.poor_performance_threshold
    if poor is None:
        return None
    if direction == OptimizationDirection.MINIMIZE:
        return score > poor
    return score < poor


def _is_strong_score(
    score: float | None,
    direction: OptimizationDirection,
    thresholds: MetricGapThresholds,
) -> bool | None:
    if score is None:
        return None
    strong = thresholds.strong_train_threshold
    if strong is None:
        return None
    if direction == OptimizationDirection.MINIMIZE:
        return score <= strong
    return score >= strong


def _regression_poor_via_r2(split_pair: EvaluatedSplitPair) -> tuple[bool | None, bool | None]:
    """Use companion R2 evaluation when primary metric is scale-dependent (rmse/mae/mse)."""
    if split_pair.task_type != TaskType.REGRESSION:
        return None, None
    tr_res = split_pair.train_result
    va_res = split_pair.validation_result
    if tr_res is None or va_res is None:
        return None, None
    tr_r2 = tr_res.metrics.get("r2")
    va_r2 = va_res.metrics.get("r2")
    r2_prof = DEFAULT_METRIC_THRESHOLD_PROFILES["r2"]
    poor_cut = r2_prof.poor_performance_threshold or 0.35
    strong_cut = r2_prof.strong_train_threshold or 0.72
    poor = (tr_r2 is not None and va_r2 is not None and tr_r2 < poor_cut and va_r2 < poor_cut)
    strong_tr = tr_r2 is not None and tr_r2 >= strong_cut
    return (poor if tr_r2 is not None and va_r2 is not None else None), (
        strong_tr if tr_r2 is not None else None
    )


def _is_high_variance(
    learning_curve: LearningCurveReport | None,
    thresholds: MetricGapThresholds,
    config: GeneralizationConfig,
) -> tuple[bool, float | None, float | None]:
    if learning_curve is None or not learning_curve.executed:
        return False, None, None
    std = learning_curve.validation_score_std
    mean_va = learning_curve.mean_validation_score
    if std is None:
        return False, None, None

    if thresholds.is_scale_dependent_error:
        scale_rel_std = float(std / max(abs(mean_va or 0.0), 1e-12)) if mean_va is not None else 0.0
        return scale_rel_std >= config.high_variance_relative_std_threshold, std, scale_rel_std

    bound_rel_std: float | None = (
        float(std / max(abs(mean_va or 0.0), 1e-12)) if mean_va is not None else None
    )
    return std >= config.high_variance_std_threshold, std, bound_rel_std


def synthesize_diagnosis(
    *,
    split_pair: EvaluatedSplitPair,
    primary_gap: MetricGapSummary,
    additional_gaps: dict[str, MetricGapSummary],
    thresholds: MetricGapThresholds,
    learning_curve: LearningCurveReport | None,
    config: GeneralizationConfig,
) -> DiagnosisOutcome:
    """Classify generalization state purely from measured evidence and configured thresholds."""
    evidence: list[ObservedEvidence] = []
    causes: list[PossibleCause] = []
    warnings: list[str] = []

    tr_n = split_pair.train_sample_count
    va_n = split_pair.validation_sample_count
    evidence.append(
        ObservedEvidence(
            evidence_id="split_sample_counts",
            category="sample_size",
            summary=f"Evaluated {tr_n} training samples and {va_n} validation/test samples.",
            metrics={"train_samples": tr_n, "validation_samples": va_n},
        )
    )

    if split_pair.overlap_count > 0 and split_pair.overlap_ratio is not None:
        evidence.append(
            ObservedEvidence(
                evidence_id="train_test_feature_overlap",
                category="data_leakage_signal",
                summary=(
                    f"{split_pair.overlap_count} validation sample(s) "
                    f"({split_pair.overlap_ratio:.1%}) exactly match training feature rows."
                ),
                metrics={
                    "overlap_count": split_pair.overlap_count,
                    "overlap_ratio": split_pair.overlap_ratio,
                },
            )
        )

    # Check inconclusive conditions first — never fabricate missing scores.
    missing_reasons: list[str] = []
    if split_pair.train_result is None or primary_gap.train_score is None:
        missing_reasons.append("training score unavailable")
    if split_pair.validation_result is None or primary_gap.validation_score is None:
        missing_reasons.append("validation/test score unavailable")
    if tr_n > 0 and tr_n < config.min_samples_for_diagnosis:
        missing_reasons.append(
            f"training sample count ({tr_n}) < min_samples_for_diagnosis "
            f"({config.min_samples_for_diagnosis})"
        )
    if va_n > 0 and va_n < config.min_samples_for_diagnosis:
        missing_reasons.append(
            f"validation sample count ({va_n}) < min_samples_for_diagnosis "
            f"({config.min_samples_for_diagnosis})"
        )

    if missing_reasons:
        rationale = (
            "Diagnosis is inconclusive because reliable generalization measurement requires both "
            "splits with sufficient samples: " + "; ".join(missing_reasons) + "."
        )
        causes.append(
            PossibleCause(
                cause_id="insufficient_evaluation_evidence",
                title="Incomplete or undersized split inputs",
                explanation=(
                    "At least one evaluation split was missing or below minimum sample size."
                ),
                evidence_strength=EvidenceStrength.HIGH,
                supporting_evidence=["split_sample_counts"],
                is_directly_measured=True,
            )
        )
        return DiagnosisOutcome(
            diagnosis=GeneralizationDiagnosis.INCONCLUSIVE,
            confidence=EvidenceStrength.LOW,
            severity=SeverityLevel.MEDIUM,
            rationale=rationale,
            observed_evidence=evidence,
            possible_causes=causes,
            warnings=warnings,
        )

    # Measured primary & companion performance
    tr_score = float(primary_gap.train_score)  # type: ignore[arg-type]
    va_score = float(primary_gap.validation_score)  # type: ignore[arg-type]
    evidence.append(
        ObservedEvidence(
            evidence_id="primary_metric_gap",
            category="performance_gap",
            summary=primary_gap.explanation,
            metrics={
                "metric_id": primary_gap.metric_id,
                "train_score": tr_score,
                "validation_score": va_score,
                "generalization_gap": primary_gap.generalization_gap,
                "relative_gap": primary_gap.relative_gap,
                "significant_gap": primary_gap.significant_gap,
            },
        )
    )

    companion_sig = [mid for mid, g in additional_gaps.items() if g.significant_gap]
    if companion_sig:
        evidence.append(
            ObservedEvidence(
                evidence_id="companion_metric_gaps",
                category="performance_gap",
                summary=f"Significant gaps also observed on: {', '.join(companion_sig)}.",
                metrics={
                    mid: {
                        "train": additional_gaps[mid].train_score,
                        "validation": additional_gaps[mid].validation_score,
                        "gap": additional_gaps[mid].generalization_gap,
                    }
                    for mid in companion_sig
                },
            )
        )

    high_var, val_std, val_rel_std = _is_high_variance(learning_curve, thresholds, config)
    if learning_curve is not None and learning_curve.executed:
        lc_metrics: dict[str, Any] = {
            "point_count": len(learning_curve.points),
            "train_trend": learning_curve.train_trend,
            "validation_trend": learning_curve.validation_trend,
            "gap_trend": learning_curve.gap_trend,
            "validation_score_std": val_std,
            "validation_relative_std": val_rel_std,
        }
        evidence.append(
            ObservedEvidence(
                evidence_id="learning_curve_dynamics",
                category="learning_curve",
                summary=(
                    f"Learning curve ({len(learning_curve.points)} subsets): "
                    f"train_trend={learning_curve.train_trend}, "
                    f"validation_trend={learning_curve.validation_trend}, "
                    f"gap_trend={learning_curve.gap_trend}, "
                    f"validation_std={val_std:.4f}."
                    if val_std is not None
                    else "Learning curve executed across training subsets."
                ),
                metrics=lc_metrics,
            )
        )

    poor_tr = _is_poor_score(tr_score, primary_gap.optimization_direction, thresholds)
    poor_va = _is_poor_score(va_score, primary_gap.optimization_direction, thresholds)
    strong_tr = _is_strong_score(tr_score, primary_gap.optimization_direction, thresholds)

    r2_poor, r2_strong_tr = _regression_poor_via_r2(split_pair)
    both_poor = bool(
        (poor_tr is True and poor_va is True)
        or (
            thresholds.is_scale_dependent_error
            and thresholds.poor_performance_threshold is None
            and r2_poor is True
        )
    )
    train_strong_or_acceptable = bool(
        strong_tr is True
        or (poor_tr is False)
        or (r2_strong_tr is True)
        or (thresholds.is_scale_dependent_error and r2_poor is False)
    )

    n_features = split_pair.feature_count
    small_train = tr_n < 100
    high_feature_ratio = (
        n_features is not None and tr_n > 0 and (float(n_features) / float(tr_n)) >= 0.25
    )
    if n_features is not None:
        evidence.append(
            ObservedEvidence(
                evidence_id="feature_to_sample_ratio",
                category="data_geometry",
                summary=(
                    f"Model consumes {n_features} features across {tr_n} training rows "
                    f"(ratio={n_features / tr_n:.2f})."
                ),
                metrics={"n_features": n_features, "train_samples": tr_n},
            )
        )

    # Classification into 4 conclusive diagnoses:
    # 1. Underfitting when both training and validation fail to learn target structure.
    if both_poor and not (train_strong_or_acceptable and primary_gap.significant_gap):
        conf = (
            EvidenceStrength.HIGH
            if (len(companion_sig) == 0 and tr_n >= 30 and va_n >= 20)
            else EvidenceStrength.MODERATE
        )
        tr_r2_val = (
            split_pair.train_result.metrics.get("r2")
            if split_pair.train_result is not None
            else None
        )
        sev = (
            SeverityLevel.HIGH
            if (primary_gap.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL})
            or (r2_poor and tr_r2_val is not None and tr_r2_val < 0.15)
            else SeverityLevel.MEDIUM
        )
        rationale = (
            f"Model shows underfitting on '{primary_gap.metric_id}': both training "
            f"({tr_score:.4f}) and validation ({va_score:.4f}) scores fall below acceptable fit "
            "thresholds, indicating high bias / insufficient pattern learning."
        )
        causes.extend(
            [
                PossibleCause(
                    cause_id="candidate_insufficient_capacity",
                    title="Model capacity may be too limited",
                    explanation=(
                        "Linear or overly constrained model families may not capture nonlinear "
                        "relationships in the data."
                    ),
                    evidence_strength=EvidenceStrength.HIGH,
                    supporting_evidence=["primary_metric_gap"],
                    is_directly_measured=False,
                ),
                PossibleCause(
                    cause_id="candidate_excessive_regularization",
                    title="Regularization or depth constraints may be excessive",
                    explanation=(
                        "Strong penalties (L1/L2, shallow max_depth, early stopping) can prevent "
                        "the estimator from fitting training patterns."
                    ),
                    evidence_strength=EvidenceStrength.MODERATE,
                    supporting_evidence=["primary_metric_gap"],
                    is_directly_measured=False,
                ),
                PossibleCause(
                    cause_id="candidate_weak_feature_signal",
                    title="Features may carry insufficient predictive signal",
                    explanation=(
                        "Missing domain transformations, unscaled inputs, or noisy features may "
                        "limit achievable training performance."
                    ),
                    evidence_strength=EvidenceStrength.MODERATE,
                    supporting_evidence=["primary_metric_gap"],
                    is_directly_measured=False,
                ),
            ]
        )
        if (
            learning_curve is not None
            and learning_curve.executed
            and learning_curve.train_trend in {"stable", "degrading"}
        ):
            causes.append(
                PossibleCause(
                    cause_id="flat_learning_curve_high_bias",
                    title="Learning curve plateaus at high training error/low score",
                    explanation=(
                        "Training score did not improve meaningfully across larger subsets, "
                        "consistent with structural high bias."
                    ),
                    evidence_strength=EvidenceStrength.HIGH,
                    supporting_evidence=["learning_curve_dynamics", "primary_metric_gap"],
                    is_directly_measured=True,
                )
            )
        return DiagnosisOutcome(
            diagnosis=GeneralizationDiagnosis.UNDERFITTING,
            confidence=conf,
            severity=sev,
            rationale=rationale,
            observed_evidence=evidence,
            possible_causes=causes,
            warnings=warnings,
        )

    # 2. Overfitting when training is substantially better than validation beyond threshold.
    if primary_gap.significant_gap and train_strong_or_acceptable:
        supporting_count = 1 + len(companion_sig) + (
            1 if learning_curve is not None and learning_curve.executed else 0
        )
        conf = EvidenceStrength.HIGH if supporting_count >= 2 else EvidenceStrength.MODERATE
        sev = (
            SeverityLevel.CRITICAL
            if primary_gap.severity == SeverityLevel.CRITICAL
            else SeverityLevel.HIGH
        )
        rationale = (
            f"Model shows overfitting on '{primary_gap.metric_id}': training performance "
            f"({tr_score:.4f}) meaningfully exceeds validation performance ({va_score:.4f}) "
            f"with a generalization gap of {primary_gap.generalization_gap:+.4f}."
        )
        causes.extend(
            [
                PossibleCause(
                    cause_id="candidate_excessive_complexity",
                    title="Model complexity may exceed dataset signal",
                    explanation=(
                        "Unconstrained tree depth, high-degree parameters, or low regularization "
                        "can memorize training noise instead of generalizable patterns."
                    ),
                    evidence_strength=EvidenceStrength.HIGH,
                    supporting_evidence=["primary_metric_gap"],
                    is_directly_measured=False,
                ),
                PossibleCause(
                    cause_id="candidate_insufficient_regularization",
                    title="Regularization or pruning may be insufficient",
                    explanation=(
                        "Tighter penalties, min_samples_leaf, or dropout may reduce variance."
                    ),
                    evidence_strength=EvidenceStrength.MODERATE,
                    supporting_evidence=["primary_metric_gap"],
                    is_directly_measured=False,
                ),
            ]
        )
        if small_train:
            causes.append(
                PossibleCause(
                    cause_id="measured_small_training_set",
                    title="Training dataset size is relatively small",
                    explanation=(
                        f"Only {tr_n} training samples were provided, increasing susceptibility to "
                        "memorization."
                    ),
                    evidence_strength=EvidenceStrength.HIGH,
                    supporting_evidence=["split_sample_counts", "primary_metric_gap"],
                    is_directly_measured=True,
                )
            )
        if high_feature_ratio:
            causes.append(
                PossibleCause(
                    cause_id="measured_high_feature_to_sample_ratio",
                    title="High feature-to-sample dimensionality ratio",
                    explanation=(
                        f"Dataset has {n_features} features for {tr_n} rows, which may encourage "
                        "spurious feature memorization."
                    ),
                    evidence_strength=EvidenceStrength.MODERATE,
                    supporting_evidence=["feature_to_sample_ratio"],
                    is_directly_measured=True,
                )
            )
        if split_pair.overlap_count > 0:
            causes.append(
                PossibleCause(
                    cause_id="measured_train_test_overlap",
                    title="Overlapping rows detected between train and validation splits",
                    explanation=(
                        "Duplicate rows across splits can distort validation estimates; inspect "
                        "data splitting with `audit_data_quality`."
                    ),
                    evidence_strength=EvidenceStrength.HIGH,
                    supporting_evidence=["train_test_feature_overlap"],
                    is_directly_measured=True,
                )
            )
        if high_var:
            warnings.append(
                "Substantial cross-subset/CV validation instability was also observed alongside "
                "overfitting."
            )
        return DiagnosisOutcome(
            diagnosis=GeneralizationDiagnosis.OVERFITTING,
            confidence=conf,
            severity=sev,
            rationale=rationale,
            observed_evidence=evidence,
            possible_causes=causes,
            warnings=warnings,
        )

    # 3. High variance when subset/CV validation fluctuates substantially without large static gap.
    if high_var:
        rationale = (
            f"Model exhibits high variance on '{primary_gap.metric_id}': validation performance "
            f"varied substantially across subsets/folds (std={val_std:.4f}) even though the static "
            f"split gap ({primary_gap.generalization_gap:+.4f}) remained below critical limits."
        )
        causes.extend(
            [
                PossibleCause(
                    cause_id="measured_validation_instability",
                    title="Measured instability across training subsets/validation folds",
                    explanation=(
                        f"Validation score standard deviation reached {val_std:.4f}, showing "
                        "sensitivity to sample composition."
                    ),
                    evidence_strength=EvidenceStrength.HIGH,
                    supporting_evidence=["learning_curve_dynamics"],
                    is_directly_measured=True,
                ),
                PossibleCause(
                    cause_id="candidate_sample_sensitivity",
                    title="Training sample size or split stratification may be insufficient",
                    explanation=(
                        "Estimator weights may shift significantly depending on subset draw."
                    ),
                    evidence_strength=EvidenceStrength.MODERATE,
                    supporting_evidence=["split_sample_counts", "learning_curve_dynamics"],
                    is_directly_measured=False,
                ),
            ]
        )
        return DiagnosisOutcome(
            diagnosis=GeneralizationDiagnosis.HIGH_VARIANCE,
            confidence=EvidenceStrength.MODERATE,
            severity=SeverityLevel.MEDIUM,
            rationale=rationale,
            observed_evidence=evidence,
            possible_causes=causes,
            warnings=warnings,
        )

    # 4. Good generalization when performance is strong/acceptable and gap + variance are bounded.
    # Lower confidence if task wasn't fully verifiable (e.g. non-sklearn without learning curves
    # or modest sample sizes).
    lc_executed = bool(learning_curve is not None and learning_curve.executed)
    has_strong_evidence = lc_executed and tr_n >= 40 and va_n >= 20
    conf = EvidenceStrength.HIGH if has_strong_evidence else EvidenceStrength.MODERATE
    rationale = (
        f"Model demonstrates good generalization on '{primary_gap.metric_id}': training "
        f"({tr_score:.4f}) and validation ({va_score:.4f}) scores are well aligned with a small "
        f"generalization gap ({primary_gap.generalization_gap:+.4f})."
    )
    if split_pair.task_type in CLASSIFICATION_TASKS and tr_n < 30:
        warnings.append(
            "Good generalization observed, though sample count is small; validate with larger "
            "held-out sets for higher statistical confidence."
        )
    if split_pair.overlap_count > 0:
        causes.append(
            PossibleCause(
                cause_id="measured_train_test_overlap",
                title="Exact feature-row overlap observed between train and validation sets",
                explanation=(
                    "Small gap may partially reflect duplicate rows shared across splits; verify "
                    "split isolation."
                ),
                evidence_strength=EvidenceStrength.HIGH,
                supporting_evidence=["train_test_feature_overlap"],
                is_directly_measured=True,
            )
        )
    else:
        causes.append(
            PossibleCause(
                cause_id="balanced_bias_variance",
                title="Measured bias-variance balance within configured tolerances",
                explanation=(
                    "Model capacity appears appropriately matched to the signal in both training "
                    "and validation splits."
                ),
                evidence_strength=conf,
                supporting_evidence=["primary_metric_gap"],
                is_directly_measured=True,
            )
        )

    return DiagnosisOutcome(
        diagnosis=GeneralizationDiagnosis.GOOD_GENERALIZATION,
        confidence=conf,
        severity=SeverityLevel.LOW,
        rationale=rationale,
        observed_evidence=evidence,
        possible_causes=causes,
        warnings=warnings,
    )


__all__ = ["DiagnosisOutcome", "synthesize_diagnosis"]
