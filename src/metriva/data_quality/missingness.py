"""Missing value detection and treatment recommendations (read-only)."""

from __future__ import annotations

import numpy as np

from metriva.core.enums import RecommendationCategory, SeverityLevel
from metriva.core.models import Recommendation
from metriva.data_quality._normalize import NormalizedDataset
from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.results import (
    ColumnMissingness,
    DataQualityFinding,
    MissingValueReport,
)


def analyze_missing_values(
    dataset: NormalizedDataset,
    config: DataQualityConfig,
) -> tuple[MissingValueReport, list[DataQualityFinding], list[Recommendation]]:
    """Analyze NaN, None, and empty/whitespace strings without modifying inputs."""
    row_count = dataset.row_count
    col_count = dataset.column_count
    total_cells = row_count * col_count

    column_reports: list[ColumnMissingness] = []
    excessive_cols: list[str] = []
    empty_cols: list[str] = []
    findings: list[DataQualityFinding] = []
    recommendations: list[Recommendation] = []

    row_has_missing = np.zeros(row_count, dtype=bool)
    total_missing_cells = 0

    for col in dataset.columns:
        nan_none_count = int(np.sum(col.nan_or_none_mask))
        empty_str_count = int(np.sum(col.empty_string_mask & ~col.nan_or_none_mask))
        col_missing = int(np.sum(col.missing_mask))
        total_missing_cells += col_missing
        row_has_missing |= col.missing_mask

        missing_pct = float(col_missing / row_count) if row_count > 0 else 0.0
        exceeds_excessive = row_count > 0 and missing_pct >= config.excessive_missing_threshold
        exceeds_critical = row_count > 0 and missing_pct >= config.critical_missing_threshold
        is_all_missing = row_count > 0 and col_missing == row_count

        if is_all_missing:
            empty_cols.append(col.name)
        elif exceeds_excessive:
            excessive_cols.append(col.name)

        column_reports.append(
            ColumnMissingness(
                column=col.name,
                nan_or_none_count=nan_none_count,
                empty_string_count=empty_str_count,
                total_missing_count=col_missing,
                missing_pct=missing_pct,
                exceeds_excessive_threshold=exceeds_excessive,
                exceeds_critical_threshold=exceeds_critical,
            )
        )

    rows_with_missing_count = int(np.sum(row_has_missing))
    rows_with_missing_pct = float(rows_with_missing_count / row_count) if row_count > 0 else 0.0
    overall_missing_pct = float(total_missing_cells / total_cells) if total_cells > 0 else 0.0

    if empty_cols:
        findings.append(
            DataQualityFinding(
                category="missing_values",
                severity=SeverityLevel.CRITICAL,
                affected_columns=empty_cols,
                title="Completely empty (100% missing) columns detected",
                description=(
                    f"{len(empty_cols)} column(s) contain only missing values and carry no signal."
                ),
                evidence={"empty_columns": empty_cols},
            )
        )
        recommendations.append(
            Recommendation(
                title="Drop completely empty columns",
                description=f"Columns {empty_cols} are 100% missing.",
                category=RecommendationCategory.DATA_QUALITY,
                severity=SeverityLevel.CRITICAL,
                evidence={"empty_columns": empty_cols},
                suggested_action=(
                    "Verify upstream extraction logic and consider excluding 100% missing "
                    "columns from feature preprocessing."
                ),
                confidence=0.95,
            )
        )

    if excessive_cols:
        max_pct = max(c.missing_pct for c in column_reports if c.column in excessive_cols)
        sev = (
            SeverityLevel.CRITICAL
            if max_pct >= config.critical_missing_threshold
            else SeverityLevel.HIGH
        )
        findings.append(
            DataQualityFinding(
                category="missing_values",
                severity=sev,
                affected_columns=excessive_cols,
                title="Columns with excessive missingness detected",
                description=(
                    f"{len(excessive_cols)} column(s) meet or exceed the missingness threshold "
                    f"({config.excessive_missing_threshold:.0%})."
                ),
                evidence={
                    "excessive_columns": excessive_cols,
                    "max_missing_pct": max_pct,
                },
            )
        )
        recommendations.append(
            Recommendation(
                title="Evaluate imputation or missingness indicators for high-missing features",
                description=(
                    f"Columns {excessive_cols} have missingness >= "
                    f"{config.excessive_missing_threshold:.0%}."
                ),
                category=RecommendationCategory.DATA_QUALITY,
                severity=sev,
                evidence={"excessive_columns": excessive_cols, "max_missing_pct": max_pct},
                suggested_action=(
                    "Assess whether missingness is informative (add binary missingness indicator "
                    "flags) or random (fit imputers strictly on training folds)."
                ),
                confidence=0.80,
            )
        )
    elif total_missing_cells > 0:
        findings.append(
            DataQualityFinding(
                category="missing_values",
                severity=SeverityLevel.LOW,
                affected_columns=[c.column for c in column_reports if c.total_missing_count > 0],
                title="Moderate missing values detected",
                description=(
                    f"Detected {total_missing_cells} missing cell(s) across "
                    f"{rows_with_missing_count} row(s)."
                ),
                evidence={
                    "total_missing_cells": total_missing_cells,
                    "overall_missing_pct": overall_missing_pct,
                },
            )
        )
        recommendations.append(
            Recommendation(
                title="Apply fold-isolated imputation for missing values",
                description="Dataset contains partial missing values.",
                category=RecommendationCategory.DATA_QUALITY,
                severity=SeverityLevel.LOW,
                evidence={"overall_missing_pct": overall_missing_pct},
                suggested_action=(
                    "Fit median/most-frequent or model-based imputation inside training "
                    "cross-validation pipelines to avoid train/test leakage."
                ),
                confidence=0.85,
            )
        )

    report = MissingValueReport(
        total_cells=total_cells,
        total_missing_cells=total_missing_cells,
        overall_missing_pct=overall_missing_pct,
        rows_with_missing_count=rows_with_missing_count,
        rows_with_missing_pct=rows_with_missing_pct,
        excessive_missing_columns=excessive_cols,
        empty_columns=empty_cols,
        columns=column_reports,
    )

    inf_cols: list[str] = []
    sentinel_cols: list[str] = []
    for col in dataset.columns:
        valid_mask = ~col.missing_mask
        if not np.any(valid_mask):
            continue
        has_inf = False
        has_sentinel = False
        for val in col.values[valid_mask]:
            if isinstance(val, (float, int, np.number)) and not isinstance(val, bool):
                try:
                    if np.isinf(float(val)):
                        has_inf = True
                except (TypeError, ValueError):
                    pass
            elif isinstance(val, str):
                low = val.strip().lower()
                if low in {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
                    has_inf = True
                elif low in {"na", "n/a", "null", "none", "nan", "?"}:
                    has_sentinel = True
        if has_inf:
            inf_cols.append(col.name)
        if has_sentinel:
            sentinel_cols.append(col.name)

    if inf_cols:
        findings.append(
            DataQualityFinding(
                category="missing_values",
                severity=SeverityLevel.HIGH,
                affected_columns=inf_cols,
                title="Infinite (+inf/-inf) values detected",
                description=f"Infinite numeric values detected in columns: {inf_cols}.",
                evidence={"infinite_columns": inf_cols},
            )
        )
        recommendations.append(
            Recommendation(
                title="Replace infinite values before model evaluation",
                description=f"Columns {inf_cols} contain +/-inf values.",
                category=RecommendationCategory.DATA_QUALITY,
                severity=SeverityLevel.HIGH,
                evidence={"infinite_columns": inf_cols},
                suggested_action="Convert +inf/-inf values to missing (NaN) and impute safely.",
                confidence=0.92,
            )
        )

    if sentinel_cols:
        findings.append(
            DataQualityFinding(
                category="missing_values",
                severity=SeverityLevel.MEDIUM,
                affected_columns=sentinel_cols,
                title="String sentinel missing tokens detected",
                description=(
                    f"String tokens representing missing data (e.g., N/A, null, ?) found in: "
                    f"{sentinel_cols}."
                ),
                evidence={"sentinel_columns": sentinel_cols},
            )
        )

    return report, findings, recommendations


__all__ = ["analyze_missing_values"]
