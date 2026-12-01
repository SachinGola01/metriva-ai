"""Direction-aware generalization gap computation and configurable threshold resolution."""

from __future__ import annotations

from metriva.core.enums import SeverityLevel, TaskType
from metriva.evaluation.metrics import OptimizationDirection
from metriva.generalization.config import (
    DEFAULT_METRIC_THRESHOLD_PROFILES,
    GeneralizationConfig,
    MetricGapThresholds,
)
from metriva.generalization.results import MetricGapSummary


def resolve_metric_thresholds(
    metric_id: str,
    task_type: TaskType,
    config: GeneralizationConfig,
    *,
    is_primary: bool,
) -> MetricGapThresholds:
    """Resolve effective thresholds for a metric without one blind global cutoff."""
    _ = task_type
    key = metric_id.strip().lower()
    base = DEFAULT_METRIC_THRESHOLD_PROFILES.get(
        key,
        MetricGapThresholds(
            acceptable_gap=0.05,
            significant_gap=0.10,
            acceptable_relative_gap=0.10,
            significant_relative_gap=0.20,
        ),
    )

    explicit = config.metric_thresholds.get(key)
    merged = base.model_copy()
    if explicit is not None:
        update_data = explicit.model_dump(exclude_unset=True)
        merged = merged.model_copy(update=update_data)

    if is_primary:
        updates: dict[str, object] = {}
        if config.gap_threshold is not None:
            updates["significant_gap"] = config.gap_threshold
            updates["acceptable_gap"] = min(
                merged.acceptable_gap or (config.gap_threshold * 0.5),
                config.gap_threshold * 0.5,
            )
        if config.relative_gap_threshold is not None:
            updates["significant_relative_gap"] = config.relative_gap_threshold
            updates["acceptable_relative_gap"] = min(
                merged.acceptable_relative_gap or (config.relative_gap_threshold * 0.5),
                config.relative_gap_threshold * 0.5,
            )
        if config.strong_train_score_threshold is not None:
            updates["strong_train_threshold"] = config.strong_train_score_threshold
        if config.poor_performance_threshold is not None:
            updates["poor_performance_threshold"] = config.poor_performance_threshold
        if updates:
            merged = merged.model_copy(update=updates)

    return merged


def compute_metric_gap(
    metric_id: str,
    train_score: float | None,
    validation_score: float | None,
    direction: OptimizationDirection,
    thresholds: MetricGapThresholds,
) -> MetricGapSummary:
    """Compute a directionally consistent MetricGapSummary for train vs validation scores."""
    thresh_dict: dict[str, float | None] = {
        "acceptable_gap": thresholds.acceptable_gap,
        "significant_gap": thresholds.significant_gap,
        "acceptable_relative_gap": thresholds.acceptable_relative_gap,
        "significant_relative_gap": thresholds.significant_relative_gap,
    }

    if train_score is None or validation_score is None:
        missing = "training" if train_score is None else "validation/test"
        return MetricGapSummary(
            metric_id=metric_id,
            optimization_direction=direction,
            train_score=train_score,
            validation_score=validation_score,
            explanation=(
                f"Generalization gap for '{metric_id}' is unavailable because the "
                f"{missing} metric value is missing."
            ),
            threshold_used=thresh_dict,
        )

    raw_diff = float(train_score - validation_score)
    if direction == OptimizationDirection.MINIMIZE:
        # Higher validation error than training error -> positive generalization_gap.
        dir_gap = float(validation_score - train_score)
    else:
        # Higher training score than validation score -> positive generalization_gap.
        dir_gap = float(train_score - validation_score)

    abs_gap = float(abs(dir_gap))
    denom = max(abs(float(train_score)), abs(float(validation_score)), 1e-12)
    if abs(train_score) < 1e-12 and abs(validation_score) < 1e-12:
        rel_gap: float | None = 0.0
    else:
        rel_gap = float(dir_gap / denom)

    # Significance only triggers when training outperformed validation (dir_gap > 0).
    sig_abs = thresholds.significant_gap
    sig_rel = thresholds.significant_relative_gap
    acc_abs = thresholds.acceptable_gap
    acc_rel = thresholds.acceptable_relative_gap

    hit_sig_abs = sig_abs is not None and dir_gap >= sig_abs
    hit_sig_rel = sig_rel is not None and rel_gap is not None and rel_gap >= sig_rel
    significant = False
    if dir_gap > 0.0:
        if thresholds.is_scale_dependent_error:
            significant = bool(hit_sig_rel or hit_sig_abs)
        else:
            significant = bool(hit_sig_abs or hit_sig_rel)

    severity = SeverityLevel.LOW
    if dir_gap > 0.0:
        if significant:
            very_large_abs = sig_abs is not None and dir_gap >= sig_abs * 2.0
            very_large_rel = sig_rel is not None and rel_gap is not None and rel_gap >= min(
                0.95, sig_rel * 2.0
            )
            severity = (
                SeverityLevel.CRITICAL if (very_large_abs or very_large_rel) else SeverityLevel.HIGH
            )
        elif (acc_abs is not None and dir_gap > acc_abs) or (
            acc_rel is not None and rel_gap is not None and rel_gap > acc_rel
        ):
            severity = SeverityLevel.MEDIUM

    if direction == OptimizationDirection.MINIMIZE:
        formula = (
            f"validation ({validation_score:.4f}) - train ({train_score:.4f}) = {dir_gap:+.4f}"
        )
        meaning = (
            "higher validation error than training error"
            if dir_gap > 0.0
            else "validation error is at or below training error"
        )
    else:
        formula = (
            f"train ({train_score:.4f}) - validation ({validation_score:.4f}) = {dir_gap:+.4f}"
        )
        meaning = (
            "higher training score than validation score"
            if dir_gap > 0.0
            else "validation score matches or exceeds training score"
        )

    rel_pct = f", relative={rel_gap:+.1%}" if rel_gap is not None else ""
    explanation = (
        f"{metric_id} [{direction.value}]: {formula}{rel_pct} ({meaning}; "
        f"significant_gap={significant})."
    )

    return MetricGapSummary(
        metric_id=metric_id,
        optimization_direction=direction,
        train_score=float(train_score),
        validation_score=float(validation_score),
        raw_difference=raw_diff,
        generalization_gap=dir_gap,
        absolute_gap=abs_gap,
        relative_gap=rel_gap,
        significant_gap=significant,
        severity=severity,
        explanation=explanation,
        threshold_used=thresh_dict,
    )


__all__ = ["compute_metric_gap", "resolve_metric_thresholds"]
