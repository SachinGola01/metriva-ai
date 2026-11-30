"""Transparent, configurable DataQualityScore calculation."""

from __future__ import annotations

from metriva.core.enums import SeverityLevel
from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.results import (
    ClassImbalanceReport,
    ColumnDType,
    DataQualityScore,
    DatasetProfile,
    DuplicateReport,
    LeakageReport,
    MissingValueReport,
    OutlierReport,
    ScoreComponent,
)

_IMBALANCE_SEVERITY_SCORE: dict[SeverityLevel, float] = {
    SeverityLevel.LOW: 85.0,
    SeverityLevel.MEDIUM: 65.0,
    SeverityLevel.HIGH: 40.0,
    SeverityLevel.CRITICAL: 15.0,
}


def compute_data_quality_score(
    *,
    profile: DatasetProfile,
    missing_values: MissingValueReport,
    duplicates: DuplicateReport,
    outliers: OutlierReport,
    class_imbalance: ClassImbalanceReport,
    leakage: LeakageReport,
    config: DataQualityConfig,
) -> DataQualityScore:
    """Compute a 0-100 DataQualityScore without penalizing unavailable checks."""
    weights = config.score_weights
    raw_entries: list[tuple[str, bool, float | None, float, str | None, str]] = []

    has_cells = profile.row_count > 0 and profile.column_count > 0

    # 1. Missing values
    if has_cells:
        miss_score = 100.0 * (1.0 - min(1.0, missing_values.overall_missing_pct * 2.0))
        miss_score -= 15.0 * len(missing_values.empty_columns)
        miss_score -= 8.0 * len(missing_values.excessive_missing_columns)
        miss_score = max(0.0, min(100.0, miss_score))
        raw_entries.append(
            (
                "missing_values",
                True,
                miss_score,
                weights.missing_values,
                None,
                f"Overall missingness {missing_values.overall_missing_pct:.2%}; "
                f"{len(missing_values.empty_columns)} empty, "
                f"{len(missing_values.excessive_missing_columns)} excessive-missing column(s).",
            )
        )
    else:
        raw_entries.append(
            (
                "missing_values",
                False,
                None,
                weights.missing_values,
                "Dataset has 0 rows or 0 columns.",
                "Skipped for empty dataset.",
            )
        )

    # 2. Duplicates
    if profile.row_count > 0 and profile.column_count > 0:
        dup_score = 100.0 * (1.0 - min(1.0, duplicates.duplicate_row_pct * 2.0))
        dup_score -= 5.0 * len(duplicates.duplicate_column_groups)
        dup_score = max(0.0, min(100.0, dup_score))
        raw_entries.append(
            (
                "duplicates",
                True,
                dup_score,
                weights.duplicates,
                None,
                f"Duplicate rows {duplicates.duplicate_row_pct:.2%}; "
                f"{len(duplicates.duplicate_column_groups)} duplicate column group(s).",
            )
        )
    else:
        raw_entries.append(
            (
                "duplicates",
                False,
                None,
                weights.duplicates,
                "Dataset has 0 rows or 0 columns.",
                "Skipped for empty dataset.",
            )
        )

    # 3. Outliers
    inspected_numeric = len(outliers.columns) - len(outliers.skipped_columns)
    if inspected_numeric > 0:
        out_penalty = min(1.0, outliers.overall_outlier_pct * 2.5)
        out_score = max(0.0, min(100.0, 100.0 * (1.0 - out_penalty)))
        raw_entries.append(
            (
                "outliers",
                True,
                out_score,
                weights.outliers,
                None,
                f"Outlier rate {outliers.overall_outlier_pct:.2%} across {inspected_numeric} "
                f"numerical column(s) ({outliers.method.value}).",
            )
        )
    else:
        raw_entries.append(
            (
                "outliers",
                False,
                None,
                weights.outliers,
                "No eligible non-constant numerical columns for outlier detection.",
                "Not penalized because outlier check did not apply.",
            )
        )

    # 4. Constant and near-constant features
    if has_cells:
        n_const = len(profile.constant_columns)
        n_near = len(profile.near_constant_columns)
        const_ratio = min(1.0, (n_const + 0.5 * n_near) / max(1, profile.column_count))
        const_score = max(0.0, min(100.0, 100.0 * (1.0 - const_ratio)))
        raw_entries.append(
            (
                "constant_features",
                True,
                const_score,
                weights.constant_features,
                None,
                f"{n_const} constant and {n_near} near-constant column(s) out of "
                f"{profile.column_count}.",
            )
        )
    else:
        raw_entries.append(
            (
                "constant_features",
                False,
                None,
                weights.constant_features,
                "Dataset has 0 rows or 0 columns.",
                "Skipped for empty dataset.",
            )
        )

    # 5. Class imbalance
    if class_imbalance.applicable:
        imb_score = (
            100.0
            if class_imbalance.severity is None
            else _IMBALANCE_SEVERITY_SCORE[class_imbalance.severity]
        )
        raw_entries.append(
            (
                "class_imbalance",
                True,
                imb_score,
                weights.class_imbalance,
                None,
                (
                    "Target classes are balanced."
                    if class_imbalance.severity is None
                    else f"Target imbalance severity: {class_imbalance.severity.value}."
                ),
            )
        )
    else:
        raw_entries.append(
            (
                "class_imbalance",
                False,
                None,
                weights.class_imbalance,
                class_imbalance.unavailable_reason or "Class imbalance check not applicable.",
                "Not penalized when target is absent or non-classification.",
            )
        )

    # 6. Schema & data types
    if not has_cells:
        schema_score = 0.0
        schema_expl = "Empty dataset (0 rows or 0 feature columns)."
    else:
        other_cols = sum(1 for c in profile.columns if c.inferred_dtype == ColumnDType.OTHER)
        schema_score = 100.0 - 15.0 * other_cols - 8.0 * len(profile.high_cardinality_columns)
        schema_score = max(0.0, min(100.0, schema_score))
        schema_expl = (
            f"{other_cols} uncategorized/empty dtype column(s); "
            f"{len(profile.high_cardinality_columns)} high-cardinality categorical column(s)."
        )
    raw_entries.append(
        ("schema_types", True, schema_score, weights.schema_types, None, schema_expl)
    )

    # 7. Potential leakage
    if leakage.checks_executed:
        leak_score = 100.0
        for finding in leakage.findings:
            if finding.severity == SeverityLevel.CRITICAL:
                leak_score -= 45.0 if finding.confirmed else 35.0
            elif finding.severity == SeverityLevel.HIGH:
                leak_score -= 25.0
            elif finding.severity == SeverityLevel.MEDIUM:
                leak_score -= 12.0
            else:
                leak_score -= 5.0
        leak_score = max(0.0, min(100.0, leak_score))
        raw_entries.append(
            (
                "leakage",
                True,
                leak_score,
                weights.leakage,
                None,
                f"{len(leakage.findings)} potential or confirmed leakage finding(s) across "
                f"{len(leakage.checks_executed)} executed check(s).",
            )
        )
    else:
        raw_entries.append(
            (
                "leakage",
                False,
                None,
                weights.leakage,
                "No leakage checks could execute on empty input.",
                "Not penalized when leakage checks did not run.",
            )
        )

    available_weight_sum = sum(
        cfg_w for _, avail, _, cfg_w, _, _ in raw_entries if avail and cfg_w > 0.0
    )

    components: dict[str, ScoreComponent] = {}
    overall = 0.0
    avail_count = 0
    unavail_count = 0

    for name, avail, raw_score, cfg_w, reason, expl in raw_entries:
        if avail and raw_score is not None:
            eff_w = (cfg_w / available_weight_sum) if available_weight_sum > 0.0 else 0.0
            overall += eff_w * raw_score
            avail_count += 1
        else:
            eff_w = 0.0
            unavail_count += 1

        components[name] = ScoreComponent(
            name=name,
            available=avail,
            raw_score=raw_score,
            weight_configured=cfg_w,
            effective_weight=eff_w,
            unavailable_reason=reason,
            explanation=expl,
        )

    overall = max(0.0, min(100.0, overall))
    explanation = (
        f"Weighted average across {avail_count} available quality component(s) "
        f"({unavail_count} unavailable check(s) excluded without penalty). "
        "Note: DataQualityScore is a configurable heuristic audit summary, not a universal "
        "scientific measure of dataset fitness."
    )
    return DataQualityScore(
        overall_score=overall,
        components=components,
        methodology_explanation=explanation,
        available_component_count=avail_count,
        unavailable_component_count=unavail_count,
    )


__all__ = ["compute_data_quality_score"]
