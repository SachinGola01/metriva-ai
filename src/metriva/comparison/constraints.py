"""Hard business/deployment constraints and user-supplied cost-sensitive evaluation."""

from __future__ import annotations

from typing import Any

from metriva.comparison.config import BusinessConstraints
from metriva.comparison.results import (
    ConstraintCheckItem,
    ModelCandidateRecord,
    ModelConstraintEvaluation,
    ModelExecutionStatus,
)
from metriva.core.enums import SeverityLevel
from metriva.generalization.config import GeneralizationDiagnosis


def compute_expected_misclassification_cost(
    record: ModelCandidateRecord,
    constraints: BusinessConstraints,
    *,
    positive_label: Any = None,
) -> tuple[float | None, str | None]:
    """Compute expected cost per sample solely from explicit user-supplied costs."""
    if (
        constraints.cost_matrix is None
        and constraints.false_positive_cost is None
        and constraints.false_negative_cost is None
    ):
        return None, None

    if record.evaluation is None or record.evaluation.confusion_matrix is None:
        return None, (
            f"Cost-sensitive evaluation unavailable for '{record.model_name}': "
            "confusion matrix was not produced."
        )

    cm = record.evaluation.confusion_matrix
    matrix = cm.matrix
    labels = cm.labels
    total = sum(sum(int(v) for v in row) for row in matrix)
    if total <= 0:
        return None, f"Confusion matrix for '{record.model_name}' has 0 samples."

    if constraints.cost_matrix is not None:
        cmat = constraints.cost_matrix
        if len(cmat) != len(matrix) or any(len(r) != len(matrix[0]) for r in cmat):
            return None, (
                f"cost_matrix shape ({len(cmat)}x{len(cmat[0])}) does not match "
                f"confusion matrix ({len(matrix)}x{len(matrix[0])})."
            )
        weighted_sum = 0.0
        for i, row in enumerate(matrix):
            for j, count in enumerate(row):
                weighted_sum += float(count) * float(cmat[i][j])
        return float(weighted_sum / total), None

    # Explicit binary FP/FN costs
    if len(matrix) != 2 or len(matrix[0]) != 2:
        return None, (
            "false_positive_cost / false_negative_cost require a 2x2 binary confusion matrix; "
            "use cost_matrix for multiclass problems."
        )

    pos_idx = 1
    if positive_label is not None and positive_label in labels:
        pos_idx = labels.index(positive_label)
    neg_idx = 1 - pos_idx
    fp_count = float(matrix[neg_idx][pos_idx])
    fn_count = float(matrix[pos_idx][neg_idx])
    fp_cost = float(constraints.false_positive_cost or 0.0)
    fn_cost = float(constraints.false_negative_cost or 0.0)
    return float((fp_count * fp_cost + fn_count * fn_cost) / total), None


def _check_min(
    checks: list[ConstraintCheckItem],
    violations: list[str],
    name: str,
    observed: float | None,
    threshold: float,
    missing_reason: str,
) -> None:
    if observed is None:
        msg = f"Constraint '{name} >= {threshold}' failed: {missing_reason}"
        checks.append(
            ConstraintCheckItem(
                constraint_name=name,
                passed=False,
                required_threshold=f">= {threshold}",
                observed_value=None,
                violation_reason=msg,
            )
        )
        violations.append(msg)
        return

    passed = observed >= threshold
    viol: str | None = (
        None
        if passed
        else f"Constraint '{name} >= {threshold}' violated (observed {observed:.4f})."
    )
    checks.append(
        ConstraintCheckItem(
            constraint_name=name,
            passed=passed,
            required_threshold=f">= {threshold}",
            observed_value=round(observed, 6),
            violation_reason=viol,
        )
    )
    if viol is not None:
        violations.append(viol)


def _check_max(
    checks: list[ConstraintCheckItem],
    violations: list[str],
    name: str,
    observed: float | None,
    threshold: float,
    missing_reason: str,
) -> None:
    if observed is None:
        msg = f"Constraint '{name} <= {threshold}' failed: {missing_reason}"
        checks.append(
            ConstraintCheckItem(
                constraint_name=name,
                passed=False,
                required_threshold=f"<= {threshold}",
                observed_value=None,
                violation_reason=msg,
            )
        )
        violations.append(msg)
        return

    passed = observed <= threshold
    viol: str | None = (
        None
        if passed
        else f"Constraint '{name} <= {threshold}' violated (observed {observed:.4f})."
    )
    checks.append(
        ConstraintCheckItem(
            constraint_name=name,
            passed=passed,
            required_threshold=f"<= {threshold}",
            observed_value=round(observed, 6),
            violation_reason=viol,
        )
    )
    if viol is not None:
        violations.append(viol)


def _extract_latency_ms(
    record: ModelCandidateRecord,
    stat: str,
) -> float | None:
    bench = record.benchmark
    if bench is None or not bench.executed:
        return None
    if stat == "single_mean_ms":
        return bench.single_sample_latency.mean_ms if bench.single_sample_latency else None
    if stat == "single_p95_ms":
        return bench.single_sample_latency.p95_ms if bench.single_sample_latency else None
    if stat == "batch_mean_ms":
        return bench.batch_latency.mean_ms if bench.batch_latency else None
    if stat == "batch_p95_ms":
        return bench.batch_latency.p95_ms if bench.batch_latency else None
    return None


def _extract_memory_mb(record: ModelCandidateRecord) -> float | None:
    bench = record.benchmark
    if bench is None or not bench.executed:
        return None
    res = bench.resources
    if res.process_rss_mb is not None:
        return float(res.process_rss_mb)
    if res.tracemalloc_peak_kb is not None:
        return float(res.tracemalloc_peak_kb / 1024.0)
    return None


def evaluate_business_constraints(
    record: ModelCandidateRecord,
    constraints: BusinessConstraints,
) -> ModelConstraintEvaluation:
    """Evaluate every configured hard constraint against one candidate model."""
    checks: list[ConstraintCheckItem] = []
    violations: list[str] = []

    if record.status != ModelExecutionStatus.SUCCEEDED or record.evaluation is None:
        reason = record.failure_reason or f"Model status is '{record.status.value}'."
        checks.append(
            ConstraintCheckItem(
                constraint_name="model_execution",
                passed=False,
                required_threshold="succeeded",
                observed_value=record.status.value,
                violation_reason=reason,
            )
        )
        violations.append(reason)
        return ModelConstraintEvaluation(
            model_name=record.model_name,
            eligible=False,
            checks=checks,
            violations=violations,
        )

    metrics = record.evaluation.metrics

    min_thresholds: dict[str, float] = dict(constraints.min_metric_thresholds)
    for metric_id, val in (
        ("accuracy", constraints.min_accuracy),
        ("precision", constraints.min_precision),
        ("recall", constraints.min_recall),
        ("f1", constraints.min_f1),
        ("roc_auc", constraints.min_roc_auc),
    ):
        if val is not None:
            min_thresholds[metric_id] = max(min_thresholds.get(metric_id, val), val)

    for metric_id, threshold in min_thresholds.items():
        _check_min(
            checks,
            violations,
            f"min_{metric_id}",
            metrics.get(metric_id),
            threshold,
            f"metric '{metric_id}' unavailable or undefined.",
        )

    max_thresholds: dict[str, float] = dict(constraints.max_metric_thresholds)
    for metric_id, val in (
        ("mae", constraints.max_mae),
        ("rmse", constraints.max_rmse),
        ("mse", constraints.max_mse),
    ):
        if val is not None:
            existing = max_thresholds.get(metric_id)
            max_thresholds[metric_id] = min(existing, val) if existing is not None else val

    for metric_id, threshold in max_thresholds.items():
        _check_max(
            checks,
            violations,
            f"max_{metric_id}",
            metrics.get(metric_id),
            threshold,
            f"metric '{metric_id}' unavailable or undefined.",
        )

    if constraints.max_latency_ms is not None:
        obs_lat = _extract_latency_ms(record, constraints.latency_constraint_stat)
        _check_max(
            checks,
            violations,
            f"max_latency_ms({constraints.latency_constraint_stat})",
            obs_lat,
            constraints.max_latency_ms,
            "latency benchmark unavailable.",
        )

    if constraints.max_model_size_mb is not None:
        size_mb = (
            record.benchmark.resources.artifact_size_mb
            if record.benchmark is not None
            else None
        )
        _check_max(
            checks,
            violations,
            "max_model_size_mb",
            size_mb,
            constraints.max_model_size_mb,
            "artifact size on disk not measured for in-memory model.",
        )

    if constraints.max_memory_mb is not None:
        mem_mb = _extract_memory_mb(record)
        _check_max(
            checks,
            violations,
            "max_memory_mb",
            mem_mb,
            constraints.max_memory_mb,
            "memory usage measurement unavailable.",
        )

    if constraints.min_robustness_score is not None:
        rob_score = (
            float(record.robustness.score.overall_score)
            if record.robustness is not None
            else None
        )
        _check_min(
            checks,
            violations,
            "min_robustness_score",
            rob_score,
            constraints.min_robustness_score,
            "robustness test unavailable.",
        )

    if constraints.max_generalization_gap is not None:
        gap_val = (
            record.generalization.generalization_gap.generalization_gap
            if record.generalization is not None
            and record.generalization.generalization_gap is not None
            else None
        )
        _check_max(
            checks,
            violations,
            "max_generalization_gap",
            abs(gap_val) if gap_val is not None else None,
            constraints.max_generalization_gap,
            "generalization analysis unavailable (requires training data).",
        )

    if constraints.disallow_severe_overfitting:
        gen = record.generalization
        if gen is None:
            msg = (
                "Constraint 'disallow_severe_overfitting' failed: "
                "generalization analysis unavailable."
            )
            checks.append(
                ConstraintCheckItem(
                    constraint_name="disallow_severe_overfitting",
                    passed=False,
                    required_threshold="not severe overfitting",
                    observed_value=None,
                    violation_reason=msg,
                )
            )
            violations.append(msg)
        else:
            is_severe = gen.diagnosis == GeneralizationDiagnosis.OVERFITTING and gen.severity in (
                SeverityLevel.HIGH,
                SeverityLevel.CRITICAL,
            )
            viol_msg: str | None = (
                f"Model diagnosed with {gen.severity.value} overfitting."
                if is_severe
                else None
            )
            checks.append(
                ConstraintCheckItem(
                    constraint_name="disallow_severe_overfitting",
                    passed=not is_severe,
                    required_threshold="not severe overfitting",
                    observed_value=f"{gen.diagnosis.value} ({gen.severity.value})",
                    violation_reason=viol_msg,
                )
            )
            if viol_msg is not None:
                violations.append(viol_msg)

    return ModelConstraintEvaluation(
        model_name=record.model_name,
        eligible=len(violations) == 0,
        checks=checks,
        violations=violations,
    )


__all__ = [
    "compute_expected_misclassification_cost",
    "evaluate_business_constraints",
]
