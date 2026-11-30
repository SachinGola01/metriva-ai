"""Configurable numerical outlier detection (IQR, Z-score, Modified Z-score)."""

from __future__ import annotations

import numpy as np

from metriva.core.enums import RecommendationCategory, SeverityLevel
from metriva.core.models import Recommendation
from metriva.data_quality._normalize import NormalizedDataset
from metriva.data_quality.config import DataQualityConfig, OutlierMethod
from metriva.data_quality.results import (
    ColumnDType,
    ColumnOutlierResult,
    DataQualityFinding,
    OutlierReport,
)


def _method_threshold(config: DataQualityConfig) -> float:
    if config.outlier_method == OutlierMethod.IQR:
        return config.iqr_multiplier
    if config.outlier_method == OutlierMethod.Z_SCORE:
        return config.z_score_threshold
    return config.modified_z_score_threshold


def detect_outliers(
    dataset: NormalizedDataset,
    config: DataQualityConfig,
) -> tuple[OutlierReport, list[DataQualityFinding], list[Recommendation]]:
    """Detect statistical outliers without modifying or dropping data rows."""
    method = config.outlier_method
    threshold = _method_threshold(config)
    col_results: list[ColumnOutlierResult] = []
    affected_cols: list[str] = []
    skipped_cols: dict[str, str] = {}
    findings: list[DataQualityFinding] = []
    recommendations: list[Recommendation] = []

    total_outliers = 0
    total_inspected_cells = 0

    for col in dataset.columns:
        if col.inferred_dtype != ColumnDType.NUMERICAL:
            continue

        valid_mask = ~col.missing_mask
        if not np.any(valid_mask):
            reason = "Column contains only missing values."
            skipped_cols[col.name] = reason
            col_results.append(
                ColumnOutlierResult(
                    column=col.name,
                    threshold_used=threshold,
                    skipped_reason=reason,
                )
            )
            continue

        vals = np.asarray(col.values[valid_mask], dtype=float)
        finite_vals = vals[np.isfinite(vals)]
        n_valid = len(finite_vals)
        if n_valid < 4:
            reason = f"Insufficient non-missing numeric observations ({n_valid} < 4)."
            skipped_cols[col.name] = reason
            col_results.append(
                ColumnOutlierResult(
                    column=col.name,
                    threshold_used=threshold,
                    skipped_reason=reason,
                )
            )
            continue

        lower_bound: float | None = None
        upper_bound: float | None = None
        skip_reason: str | None = None
        outlier_count = 0

        if method == OutlierMethod.IQR:
            q1 = float(np.quantile(finite_vals, 0.25))
            q3 = float(np.quantile(finite_vals, 0.75))
            iqr = q3 - q1
            if iqr == 0.0:
                skip_reason = "Zero IQR (constant or highly concentrated distribution)."
            else:
                lower_bound = q1 - threshold * iqr
                upper_bound = q3 + threshold * iqr
                outlier_count = int(
                    np.sum((finite_vals < lower_bound) | (finite_vals > upper_bound))
                )
        elif method == OutlierMethod.Z_SCORE:
            mean = float(np.mean(finite_vals))
            std = float(np.std(finite_vals))
            if std == 0.0:
                skip_reason = "Zero standard deviation (constant column)."
            else:
                z_scores = np.abs((finite_vals - mean) / std)
                lower_bound = mean - threshold * std
                upper_bound = mean + threshold * std
                outlier_count = int(np.sum(z_scores > threshold))
        else:
            median = float(np.median(finite_vals))
            abs_dev = np.abs(finite_vals - median)
            mad = float(np.median(abs_dev))
            if mad == 0.0:
                skip_reason = "Zero MAD (median absolute deviation)."
            else:
                modified_z = 0.6745 * abs_dev / mad
                scale = mad / 0.6745
                lower_bound = median - threshold * scale
                upper_bound = median + threshold * scale
                outlier_count = int(np.sum(modified_z > threshold))

        if skip_reason is not None:
            skipped_cols[col.name] = skip_reason
            col_results.append(
                ColumnOutlierResult(
                    column=col.name,
                    threshold_used=threshold,
                    skipped_reason=skip_reason,
                )
            )
            continue

        total_inspected_cells += n_valid
        total_outliers += outlier_count
        outlier_pct = float(outlier_count / n_valid)
        if outlier_count > 0:
            affected_cols.append(col.name)

        col_results.append(
            ColumnOutlierResult(
                column=col.name,
                outlier_count=outlier_count,
                outlier_pct=outlier_pct,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                threshold_used=threshold,
            )
        )

    overall_pct = (
        float(total_outliers / total_inspected_cells) if total_inspected_cells > 0 else 0.0
    )

    if affected_cols:
        max_col_pct = max(c.outlier_pct for c in col_results if c.column in affected_cols)
        sev = (
            SeverityLevel.HIGH
            if max_col_pct >= 0.10
            else SeverityLevel.MEDIUM
            if max_col_pct >= 0.03
            else SeverityLevel.LOW
        )
        findings.append(
            DataQualityFinding(
                category="outliers",
                severity=sev,
                affected_columns=affected_cols,
                title=f"Numerical outliers detected via {method.value}",
                description=(
                    f"Detected {total_outliers} outlier value(s) across "
                    f"{len(affected_cols)} column(s)."
                ),
                evidence={
                    "method": method.value,
                    "threshold": threshold,
                    "affected_columns": affected_cols,
                    "max_outlier_pct": max_col_pct,
                },
            )
        )
        recommendations.append(
            Recommendation(
                title="Inspect statistical outliers before clipping or transforming",
                description=(
                    f"Outliers detected in {affected_cols} using {method.value} "
                    f"(threshold={threshold})."
                ),
                category=RecommendationCategory.DATA_QUALITY,
                severity=sev,
                evidence={"affected_columns": affected_cols, "method": method.value},
                suggested_action=(
                    "Verify whether extreme values reflect data-entry errors or genuine rare "
                    "events; consider robust scalers (e.g., RobustScaler) rather than "
                    "blind removal."
                ),
                confidence=0.75,
            )
        )

    report = OutlierReport(
        method=method,
        threshold=threshold,
        affected_columns=affected_cols,
        total_outlier_count=total_outliers,
        overall_outlier_pct=overall_pct,
        columns=col_results,
        skipped_columns=skipped_cols,
    )
    return report, findings, recommendations


__all__ = ["detect_outliers"]
