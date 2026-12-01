"""Evidence-backed actionable recommendations for generalization diagnoses."""

from __future__ import annotations

from metriva.core.enums import RecommendationCategory, SeverityLevel
from metriva.generalization.analyzer import EvaluatedSplitPair
from metriva.generalization.config import GeneralizationDiagnosis
from metriva.generalization.diagnosis import DiagnosisOutcome
from metriva.generalization.results import (
    GeneralizationRecommendation,
    LearningCurveReport,
    MetricGapSummary,
)


def generate_recommendations(
    *,
    outcome: DiagnosisOutcome,
    split_pair: EvaluatedSplitPair,
    primary_gap: MetricGapSummary,
    learning_curve: LearningCurveReport | None,
) -> list[GeneralizationRecommendation]:
    """Build prioritized, evidence-grounded recommendations without altering model or data."""
    recs: list[GeneralizationRecommendation] = []
    gap_ev = (
        f"{primary_gap.metric_id}: train={primary_gap.train_score:.4f}, "
        f"val={primary_gap.validation_score:.4f}, gap={primary_gap.generalization_gap:+.4f}"
        if primary_gap.train_score is not None
        and primary_gap.validation_score is not None
        and primary_gap.generalization_gap is not None
        else f"{primary_gap.metric_id}: gap unavailable"
    )

    if split_pair.overlap_count > 0:
        recs.append(
            GeneralizationRecommendation(
                priority=SeverityLevel.CRITICAL,
                title="Eliminate train/validation data leakage",
                reason=(
                    f"Detected {split_pair.overlap_count} overlapping feature row(s) between "
                    "training and validation sets."
                ),
                supporting_evidence=[
                    f"overlap_count={split_pair.overlap_count}",
                    f"overlap_ratio={split_pair.overlap_ratio:.1%}"
                    if split_pair.overlap_ratio is not None
                    else "overlap_ratio=n/a",
                ],
                expected_benefit="Restores trustworthy held-out generalization measurement.",
                suggested_action=(
                    "Deduplicate datasets before splitting and audit leaks via "
                    "`metriva data audit --test-data ...`."
                ),
                category=RecommendationCategory.DATA_QUALITY,
            )
        )

    if outcome.diagnosis == GeneralizationDiagnosis.OVERFITTING:
        recs.extend(
            [
                GeneralizationRecommendation(
                    priority=SeverityLevel.HIGH,
                    title="Increase regularization or constrain model complexity",
                    reason="Large generalization gap indicates memorization of training variance.",
                    supporting_evidence=[gap_ev],
                    expected_benefit=(
                        "Reduces variance and narrows train-validation performance gap."
                    ),
                    suggested_action=(
                        "Increase L1/L2 penalties (smaller C or larger alpha), restrict tree "
                        "max_depth/min_samples_leaf, or enable early stopping/dropout."
                    ),
                ),
                GeneralizationRecommendation(
                    priority=SeverityLevel.HIGH,
                    title="Apply feature selection and review noisy predictors",
                    reason=(
                        "Redundant or noisy features encourage models to fit sample-specific noise."
                    ),
                    supporting_evidence=[gap_ev],
                    expected_benefit="Improves out-of-sample stability and reduces variance.",
                    suggested_action=(
                        "Run `metriva model explain` to identify low-signal features and prune "
                        "uninformative dimensions."
                    ),
                ),
                GeneralizationRecommendation(
                    priority=SeverityLevel.MEDIUM,
                    title="Collect more diverse training data & validate with k-fold CV",
                    reason=(
                        "Additional representative samples make memorization harder and stabilize "
                        "hyperparameter selection."
                    ),
                    supporting_evidence=[
                        f"train_samples={split_pair.train_sample_count}",
                        gap_ev,
                    ],
                    expected_benefit="Raises validation performance toward training fit.",
                    suggested_action=(
                        "Use stratified k-fold cross-validation for tuning and expand the "
                        "training corpus where feasible."
                    ),
                ),
            ]
        )
    elif outcome.diagnosis == GeneralizationDiagnosis.UNDERFITTING:
        recs.extend(
            [
                GeneralizationRecommendation(
                    priority=SeverityLevel.HIGH,
                    title="Increase model capacity or choose a more expressive family",
                    reason=(
                        "Both training and validation scores fall short of acceptable thresholds."
                    ),
                    supporting_evidence=[gap_ev],
                    expected_benefit="Allows the model to capture richer nonlinear structure.",
                    suggested_action=(
                        "Evaluate higher-capacity estimators (e.g., gradient boosting, random "
                        "forests, nonlinear kernels, or deeper networks)."
                    ),
                ),
                GeneralizationRecommendation(
                    priority=SeverityLevel.HIGH,
                    title="Reduce excessive regularization or training constraints",
                    reason="Heavy constraints can artificially suppress training accuracy/fit.",
                    supporting_evidence=[gap_ev],
                    expected_benefit="Improves signal extraction on the training distribution.",
                    suggested_action=(
                        "Relax L1/L2 regularization, increase max_depth/estimators, or allow more "
                        "training iterations/epochs."
                    ),
                ),
                GeneralizationRecommendation(
                    priority=SeverityLevel.MEDIUM,
                    title="Strengthen feature engineering and preprocessing",
                    reason="Weak training fit often indicates missing domain signals or scaling.",
                    supporting_evidence=[gap_ev],
                    expected_benefit="Provides clearer separable structure for the learner.",
                    suggested_action=(
                        "Add interaction terms, nonlinear transforms, or feature scaling, and "
                        "audit missing/constant features via `metriva data audit`."
                    ),
                    category=RecommendationCategory.DATA_QUALITY,
                ),
            ]
        )
    elif outcome.diagnosis == GeneralizationDiagnosis.HIGH_VARIANCE:
        std_ev = (
            f"validation_std={learning_curve.validation_score_std:.4f}"
            if learning_curve is not None and learning_curve.validation_score_std is not None
            else "validation_std=elevated"
        )
        recs.extend(
            [
                GeneralizationRecommendation(
                    priority=SeverityLevel.HIGH,
                    title="Adopt repeated or stratified cross-validation",
                    reason=(
                        "Validation performance varied notably across subsets and splits."
                    ),
                    supporting_evidence=[gap_ev, std_ev],
                    expected_benefit="Stabilizes model selection and confidence intervals.",
                    suggested_action=(
                        "Evaluate candidates using repeated stratified k-fold CV instead of a "
                        "single small split."
                    ),
                ),
                GeneralizationRecommendation(
                    priority=SeverityLevel.MEDIUM,
                    title="Increase training data or use ensemble averaging",
                    reason="Larger sample sizes and bagging reduce variance across data draws.",
                    supporting_evidence=[
                        f"train_samples={split_pair.train_sample_count}",
                        std_ev,
                    ],
                    expected_benefit="Reduces sensitivity to training subset composition.",
                    suggested_action=(
                        "Collect additional labeled samples or apply variance-reducing ensembles "
                        "(e.g., bagging / random forests)."
                    ),
                ),
            ]
        )
    elif outcome.diagnosis == GeneralizationDiagnosis.INCONCLUSIVE:
        recs.append(
            GeneralizationRecommendation(
                priority=SeverityLevel.MEDIUM,
                title="Provide both clean training and held-out validation datasets",
                reason="Reliable generalization diagnosis requires measured train and test splits.",
                supporting_evidence=[
                    f"train_samples={split_pair.train_sample_count}",
                    f"validation_samples={split_pair.validation_sample_count}",
                ],
                expected_benefit="Enables conclusive overfitting/underfitting classification.",
                suggested_action=(
                    "Supply both `--train-data` and `--test-data` with target labels and "
                    "sufficient sample counts."
                ),
            )
        )
    else:
        recs.append(
            GeneralizationRecommendation(
                priority=SeverityLevel.LOW,
                title="Continue monitoring generalization alongside data drift checks",
                reason="Current training and validation performance are well balanced.",
                supporting_evidence=[gap_ev],
                expected_benefit="Detects future concept or covariate drift before degradation.",
                suggested_action=(
                    "Pair periodic `metriva model generalization` checks with "
                    "`metriva model drift` in production pipelines."
                ),
            )
        )

    return recs


__all__ = ["generate_recommendations"]
