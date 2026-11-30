"""Statistical feature, correlation, redundancy, and identifier analysis."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.core.enums import SeverityLevel
from metriva.data_quality._normalize import NormalizedColumn, NormalizedDataset
from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.results import (
    ColumnDType,
    CorrelatedFeaturePair,
    DataQualityFinding,
    DatasetProfile,
    DuplicateReport,
    FeatureAnalysisReport,
    FeatureTargetAssociation,
)

_ID_NAME_REGEX = re.compile(
    r"(?i)^(?:id|uuid|guid|row_?id|record_?id|user_?id|customer_?id|account_?id|"
    r"order_?id|session_?id|transaction_?id|index|idx|ssn)$|_(?:id|uuid|guid|key)$"
)


def _safe_pearson_abs(x: npt.NDArray[Any], y: npt.NDArray[Any]) -> float | None:
    """Compute absolute Pearson correlation safely for finite non-constant pairs."""
    if len(x) < 3 or len(y) < 3:
        return None
    x_f = np.asarray(x, dtype=float)
    y_f = np.asarray(y, dtype=float)
    mask = np.isfinite(x_f) & np.isfinite(y_f)
    if int(np.sum(mask)) < 3:
        return None
    xv = x_f[mask]
    yv = y_f[mask]
    x_std = float(np.std(xv))
    y_std = float(np.std(yv))
    if x_std == 0.0 or y_std == 0.0:
        return None
    corr = float(np.corrcoef(xv, yv)[0, 1])
    if not np.isfinite(corr):
        return None
    return min(1.0, abs(corr))


def _correlation_ratio(
    categories: npt.NDArray[Any], numeric_values: npt.NDArray[Any]
) -> float | None:
    """Compute correlation ratio (eta) in [0, 1] between discrete groups and numeric values."""
    y = np.asarray(numeric_values, dtype=float)
    finite = np.isfinite(y)
    if int(np.sum(finite)) < 3:
        return None
    cats = [str(c) for c in categories[finite]]
    vals = y[finite]
    total_mean = float(np.mean(vals))
    denom = float(np.sum((vals - total_mean) ** 2))
    if denom == 0.0:
        return None

    groups: dict[str, list[float]] = {}
    for cat, val in zip(cats, vals, strict=True):
        groups.setdefault(cat, []).append(float(val))
    if len(groups) < 2:
        return 0.0

    between = sum(len(g) * (float(np.mean(g)) - total_mean) ** 2 for g in groups.values())
    eta_sq = max(0.0, min(1.0, between / denom))
    return float(np.sqrt(eta_sq))


def _cramers_v_corrected(x: npt.NDArray[Any], y: npt.NDArray[Any]) -> float | None:
    """Compute bias-corrected Cramér's V association in [0, 1] for discrete variables."""
    n = len(x)
    if n < 3:
        return None
    x_labels = [str(v) for v in x]
    y_labels = [str(v) for v in y]
    x_unique = sorted(set(x_labels))
    y_unique = sorted(set(y_labels))
    if len(x_unique) < 2 or len(y_unique) < 2:
        return 0.0

    x_idx = {val: idx for idx, val in enumerate(x_unique)}
    y_idx = {val: idx for idx, val in enumerate(y_unique)}
    table = np.zeros((len(x_unique), len(y_unique)), dtype=float)
    for xv, yv in zip(x_labels, y_labels, strict=True):
        table[x_idx[xv], y_idx[yv]] += 1.0

    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / float(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = float(np.nansum(np.where(expected > 0, ((table - expected) ** 2) / expected, 0.0)))

    phi2 = chi2 / float(n)
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(1.0, float(n - 1)))
    rcorr = r - ((r - 1) ** 2) / max(1.0, float(n - 1))
    kcorr = k - ((k - 1) ** 2) / max(1.0, float(n - 1))
    denom = min(kcorr - 1.0, rcorr - 1.0)
    if denom <= 0.0:
        return 0.0
    return float(min(1.0, np.sqrt(phi2corr / denom)))


def _is_suspicious_identifier(col: NormalizedColumn, config: DataQualityConfig) -> bool:
    """Check whether a column looks like a row/entity identifier."""
    valid_mask = ~col.missing_mask
    n_valid = int(np.sum(valid_mask))
    if n_valid < config.identifier_min_rows:
        return False

    name_matches = bool(_ID_NAME_REGEX.search(col.name.strip()))
    valid_vals = col.values[valid_mask]
    n_unique = len(Counter(str(v) for v in valid_vals))
    uniqueness = n_unique / n_valid

    # Continuous non-integer floating-point measurements can naturally be unique; require ID name
    # unless values are strings or integer-like.
    is_float_continuous = (
        col.inferred_dtype == ColumnDType.NUMERICAL
        and np.issubdtype(valid_vals.dtype, np.floating)
        and not np.all(np.equal(np.mod(valid_vals[np.isfinite(valid_vals)], 1.0), 0.0))
    )
    if name_matches and uniqueness >= 0.80:
        return True
    return bool(
        not is_float_continuous and uniqueness >= config.identifier_uniqueness_threshold
    )


def analyze_features(
    dataset: NormalizedDataset,
    profile: DatasetProfile,
    duplicates: DuplicateReport,
    config: DataQualityConfig,
) -> tuple[FeatureAnalysisReport, list[DataQualityFinding]]:
    """Analyze feature correlations, associations, redundancy, and identifiers."""
    findings: list[DataQualityFinding] = []
    notes: list[str] = [
        "Statistical correlation or association does not prove causation or data leakage."
    ]

    num_target_corrs: list[FeatureTargetAssociation] = []
    cat_target_assocs: list[FeatureTargetAssociation] = []

    if dataset.target_values is not None and dataset.target_missing_mask is not None:
        target_valid = ~dataset.target_missing_mask
        target_is_numeric = dataset.target_dtype in (ColumnDType.NUMERICAL, ColumnDType.BOOLEAN)
        target_numeric_arr: npt.NDArray[Any] | None = None
        if target_is_numeric:
            try:
                target_numeric_arr = np.asarray(dataset.target_values, dtype=float)
            except (TypeError, ValueError):
                target_is_numeric = False

        for col in dataset.columns:
            both_valid = target_valid & (~col.missing_mask)
            if int(np.sum(both_valid)) < 3:
                continue

            if col.inferred_dtype in (ColumnDType.NUMERICAL, ColumnDType.BOOLEAN):
                if target_is_numeric and target_numeric_arr is not None:
                    score = _safe_pearson_abs(
                        col.values[both_valid], target_numeric_arr[both_valid]
                    )
                    if score is not None:
                        num_target_corrs.append(
                            FeatureTargetAssociation(
                                feature=col.name,
                                method="pearson_abs",
                                score=score,
                            )
                        )
                else:
                    score = _correlation_ratio(
                        dataset.target_values[both_valid], col.values[both_valid]
                    )
                    if score is not None:
                        num_target_corrs.append(
                            FeatureTargetAssociation(
                                feature=col.name,
                                method="correlation_ratio_eta",
                                score=score,
                            )
                        )
            elif col.inferred_dtype == ColumnDType.CATEGORICAL:
                if target_is_numeric and target_numeric_arr is not None:
                    # Use Cramér's V when target is discrete (e.g. binary 0/1), else eta.
                    unique_t = len(np.unique(target_numeric_arr[both_valid]))
                    if unique_t <= 15 and np.all(
                        np.equal(np.mod(target_numeric_arr[both_valid], 1.0), 0.0)
                    ):
                        score = _cramers_v_corrected(
                            col.values[both_valid], dataset.target_values[both_valid]
                        )
                        method = "cramers_v"
                    else:
                        score = _correlation_ratio(
                            col.values[both_valid], target_numeric_arr[both_valid]
                        )
                        method = "correlation_ratio_eta"
                else:
                    score = _cramers_v_corrected(
                        col.values[both_valid], dataset.target_values[both_valid]
                    )
                    method = "cramers_v"
                if score is not None:
                    cat_target_assocs.append(
                        FeatureTargetAssociation(
                            feature=col.name,
                            method=method,
                            score=score,
                        )
                    )

    num_target_corrs.sort(key=lambda item: item.score, reverse=True)
    cat_target_assocs.sort(key=lambda item: item.score, reverse=True)

    # Pairwise numerical correlations
    numeric_cols = [
        col
        for col in dataset.columns
        if col.inferred_dtype == ColumnDType.NUMERICAL
        and col.name not in profile.constant_columns
        and col.name not in profile.empty_columns
    ]
    high_pairs: list[CorrelatedFeaturePair] = []
    redundant_set: set[str] = set(profile.constant_columns) | set(profile.near_constant_columns)
    for group in duplicates.duplicate_column_groups:
        redundant_set.update(group[1:])

    for idx_a in range(len(numeric_cols)):
        col_a = numeric_cols[idx_a]
        for idx_b in range(idx_a + 1, len(numeric_cols)):
            col_b = numeric_cols[idx_b]
            both_valid = (~col_a.missing_mask) & (~col_b.missing_mask)
            if int(np.sum(both_valid)) < 3:
                continue
            r_abs = _safe_pearson_abs(col_a.values[both_valid], col_b.values[both_valid])
            if r_abs is None:
                continue
            if r_abs >= config.high_correlation_threshold:
                high_pairs.append(
                    CorrelatedFeaturePair(
                        feature_a=col_a.name,
                        feature_b=col_b.name,
                        correlation=r_abs,
                    )
                )
            if r_abs >= config.redundant_correlation_threshold:
                redundant_set.add(col_b.name)

    const_near_const = list(
        dict.fromkeys([*profile.constant_columns, *profile.near_constant_columns])
    )
    suspicious_ids = [
        col.name for col in dataset.columns if _is_suspicious_identifier(col, config)
    ]

    if const_near_const:
        findings.append(
            DataQualityFinding(
                category="constant_features",
                severity=SeverityLevel.MEDIUM,
                affected_columns=const_near_const,
                title="Constant or near-constant features detected",
                description=(
                    f"{len(const_near_const)} feature(s) exhibit zero or near-zero variance."
                ),
                evidence={
                    "constant_columns": profile.constant_columns,
                    "near_constant_columns": profile.near_constant_columns,
                },
            )
        )

    if high_pairs:
        affected = sorted({p.feature_a for p in high_pairs} | {p.feature_b for p in high_pairs})
        findings.append(
            DataQualityFinding(
                category="collinearity",
                severity=SeverityLevel.LOW,
                affected_columns=affected,
                title="Highly correlated numerical feature pairs detected",
                description=(
                    f"Detected {len(high_pairs)} feature pair(s) with |r| >= "
                    f"{config.high_correlation_threshold:.2f}."
                ),
                evidence={
                    "pairs": [p.model_dump() for p in high_pairs[:10]],
                },
            )
        )

    report = FeatureAnalysisReport(
        numerical_target_correlations=num_target_corrs,
        categorical_target_associations=cat_target_assocs,
        highly_correlated_pairs=high_pairs,
        potentially_redundant_features=sorted(redundant_set),
        constant_and_near_constant_features=const_near_const,
        suspicious_identifiers=suspicious_ids,
        notes=notes,
    )
    return report, findings


__all__ = ["analyze_features"]
