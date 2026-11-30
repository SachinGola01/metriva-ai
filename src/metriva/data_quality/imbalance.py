"""Class imbalance analysis with configurable severity thresholds."""

from __future__ import annotations

from collections import Counter

import numpy as np

from metriva.core.enums import RecommendationCategory, SeverityLevel, TaskType
from metriva.core.models import Recommendation
from metriva.data_quality._normalize import NormalizedDataset
from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.results import ClassImbalanceReport, ColumnDType, DataQualityFinding


def _looks_continuous_target(dataset: NormalizedDataset) -> bool:
    """Heuristically detect continuous regression targets when task_type is unset."""
    if dataset.target_values is None or dataset.target_missing_mask is None:
        return False
    if dataset.target_dtype != ColumnDType.NUMERICAL:
        return False
    valid = dataset.target_values[~dataset.target_missing_mask]
    if len(valid) == 0:
        return False
    if np.issubdtype(valid.dtype, np.floating):
        # Floating targets that are not integer-valued (e.g., 0.0 / 1.0) are continuous.
        if not np.all(np.isfinite(valid)):
            return True
        if not np.all(np.equal(np.mod(valid, 1.0), 0.0)):
            return True
    n_unique = len(np.unique(valid))
    return n_unique > 20 and (n_unique / len(valid)) > 0.20


def analyze_class_imbalance(
    dataset: NormalizedDataset,
    config: DataQualityConfig,
) -> tuple[ClassImbalanceReport, list[DataQualityFinding], list[Recommendation]]:
    """Analyze binary or multiclass target imbalance when applicable."""
    if dataset.target_values is None or dataset.target_missing_mask is None:
        return (
            ClassImbalanceReport(
                applicable=False,
                unavailable_reason="No target column or target array supplied.",
            ),
            [],
            [],
        )

    if config.task_type in (TaskType.REGRESSION, TaskType.CLUSTERING):
        return (
            ClassImbalanceReport(
                applicable=False,
                target_column=dataset.target_column,
                unavailable_reason=(
                    f"Class imbalance is not applicable for task type '{config.task_type.value}'."
                ),
            ),
            [],
            [],
        )

    if config.task_type is None and _looks_continuous_target(dataset):
        return (
            ClassImbalanceReport(
                applicable=False,
                target_column=dataset.target_column,
                unavailable_reason=(
                    "Target values appear continuous; provide task_type explicitly to run "
                    "classification imbalance checks."
                ),
            ),
            [],
            [],
        )

    valid_mask = ~dataset.target_missing_mask
    valid_vals = dataset.target_values[valid_mask]
    n_valid = len(valid_vals)
    if n_valid == 0:
        return (
            ClassImbalanceReport(
                applicable=False,
                target_column=dataset.target_column,
                unavailable_reason="Target contains only missing values.",
            ),
            [],
            [],
        )

    counts = Counter(str(val) for val in valid_vals)
    ordered = counts.most_common()
    class_counts = {label: int(cnt) for label, cnt in ordered}
    class_pcts = {label: float(cnt / n_valid) for label, cnt in ordered}

    majority_class, majority_count = ordered[0]
    minority_class, minority_count = ordered[-1]
    n_classes = len(ordered)

    if n_classes < 2:
        findings = [
            DataQualityFinding(
                category="class_imbalance",
                severity=SeverityLevel.CRITICAL,
                affected_columns=[dataset.target_column or "target"],
                title="Single class present in target",
                description=(
                    f"Target '{dataset.target_column or 'target'}' contains only 1 unique "
                    f"class ({majority_class!r})."
                ),
                evidence={"class_counts": class_counts},
            )
        ]
        return (
            ClassImbalanceReport(
                applicable=True,
                target_column=dataset.target_column,
                n_classes=1,
                class_counts=class_counts,
                class_percentages=class_pcts,
                majority_class=majority_class,
                minority_class=minority_class,
                majority_to_minority_ratio=1.0,
                minority_pct=1.0,
                severity=SeverityLevel.CRITICAL,
            ),
            findings,
            [],
        )

    ratio = float(majority_count / minority_count)
    minority_pct = float(minority_count / n_valid)
    thresholds = config.imbalance_thresholds

    severity: SeverityLevel | None = None
    if minority_pct <= thresholds.critical_minority_pct:
        severity = SeverityLevel.CRITICAL
    elif ratio >= thresholds.severe_ratio:
        severity = SeverityLevel.HIGH
    elif ratio >= thresholds.moderate_ratio:
        severity = SeverityLevel.MEDIUM
    elif ratio >= thresholds.mild_ratio:
        severity = SeverityLevel.LOW

    findings = []
    recommendations = []
    if severity is not None:
        target_name = dataset.target_column or "target"
        findings.append(
            DataQualityFinding(
                category="class_imbalance",
                severity=severity,
                affected_columns=[target_name],
                title="Target class imbalance detected",
                description=(
                    f"Majority class '{majority_class}' to minority class '{minority_class}' "
                    f"ratio is {ratio:.2f}:1 (minority share {minority_pct:.2%})."
                ),
                evidence={
                    "n_classes": n_classes,
                    "majority_to_minority_ratio": ratio,
                    "minority_pct": minority_pct,
                    "class_counts": class_counts,
                },
            )
        )
        recommendations.append(
            Recommendation(
                title="Use stratified splits and imbalance-aware metrics",
                description=(
                    f"Class imbalance ({ratio:.2f}:1) can distort accuracy and uncalibrated "
                    "thresholds."
                ),
                category=RecommendationCategory.MODEL_PERFORMANCE,
                severity=severity,
                evidence={
                    "majority_to_minority_ratio": ratio,
                    "minority_pct": minority_pct,
                },
                suggested_action=(
                    "Use stratified cross-validation, monitor PR-AUC / F1 / balanced accuracy, "
                    "and evaluate class_weight or threshold tuning inside training folds."
                ),
                confidence=0.85,
            )
        )

    report = ClassImbalanceReport(
        applicable=True,
        target_column=dataset.target_column,
        n_classes=n_classes,
        class_counts=class_counts,
        class_percentages=class_pcts,
        majority_class=majority_class,
        minority_class=minority_class,
        majority_to_minority_ratio=ratio,
        minority_pct=minority_pct,
        severity=severity,
    )
    return report, findings, recommendations


__all__ = ["analyze_class_imbalance"]
