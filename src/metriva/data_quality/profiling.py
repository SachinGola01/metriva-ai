"""Dataset profiling module (non-mutating structural and statistical summaries)."""

from __future__ import annotations

from collections import Counter

import numpy as np

from metriva.data_quality._normalize import NormalizedColumn, NormalizedDataset, canonical_cell_key
from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.results import (
    CategoricalDistribution,
    ColumnDType,
    ColumnProfile,
    DatasetProfile,
    NumericColumnStats,
)

_MAX_CATEGORICAL_TOP = 20


def _profile_numeric_stats(col: NormalizedColumn) -> NumericColumnStats | None:
    if col.inferred_dtype != ColumnDType.NUMERICAL:
        return None
    valid_mask = ~col.missing_mask
    if not np.any(valid_mask):
        return None
    vals = np.asarray(col.values[valid_mask], dtype=float)
    finite_vals = vals[np.isfinite(vals)]
    if len(finite_vals) == 0:
        return None

    return NumericColumnStats(
        mean=float(np.mean(finite_vals)),
        std=float(np.std(finite_vals)),
        min=float(np.min(finite_vals)),
        q25=float(np.quantile(finite_vals, 0.25)),
        median=float(np.median(finite_vals)),
        q75=float(np.quantile(finite_vals, 0.75)),
        max=float(np.max(finite_vals)),
        zero_count=int(np.sum(finite_vals == 0.0)),
        negative_count=int(np.sum(finite_vals < 0.0)),
    )


def _profile_categorical_distribution(col: NormalizedColumn) -> CategoricalDistribution | None:
    if col.inferred_dtype not in (ColumnDType.CATEGORICAL, ColumnDType.BOOLEAN):
        return None
    valid_mask = ~col.missing_mask
    non_missing_count = int(np.sum(valid_mask))
    if non_missing_count == 0:
        return None

    counts = Counter(str(val) for val in col.values[valid_mask])
    ordered = counts.most_common(_MAX_CATEGORICAL_TOP)
    top_values = {label: int(cnt) for label, cnt in ordered}
    top_percentages = {
        label: float(cnt / non_missing_count) for label, cnt in ordered
    }
    return CategoricalDistribution(
        top_values=top_values,
        top_percentages=top_percentages,
        total_categories=len(counts),
        truncated=len(counts) > _MAX_CATEGORICAL_TOP,
    )


def profile_dataset(
    dataset: NormalizedDataset,
    config: DataQualityConfig,
    *,
    duplicate_row_count: int = 0,
    duplicate_row_pct: float = 0.0,
) -> DatasetProfile:
    """Generate a comprehensive DatasetProfile without mutating user inputs."""
    row_count = dataset.row_count
    column_profiles: list[ColumnProfile] = []

    counts_by_dtype: dict[ColumnDType, int] = {
        ColumnDType.NUMERICAL: 0,
        ColumnDType.CATEGORICAL: 0,
        ColumnDType.BOOLEAN: 0,
        ColumnDType.DATETIME: 0,
        ColumnDType.OTHER: 0,
    }
    constant_cols: list[str] = []
    near_constant_cols: list[str] = []
    empty_cols: list[str] = []
    high_card_cols: list[str] = []

    for col in dataset.columns:
        counts_by_dtype[col.inferred_dtype] += 1
        missing_count = int(np.sum(col.missing_mask))
        non_missing_count = row_count - missing_count
        missing_pct = float(missing_count / row_count) if row_count > 0 else 0.0

        is_empty = row_count > 0 and non_missing_count == 0
        if non_missing_count > 0:
            valid_keys = [
                canonical_cell_key(val, False)
                for val, is_miss in zip(col.values, col.missing_mask, strict=True)
                if not is_miss
            ]
            freq = Counter(valid_keys)
            unique_count = len(freq)
            cardinality_ratio = float(unique_count / non_missing_count)
            top_freq_ratio = float(freq.most_common(1)[0][1] / non_missing_count)
        else:
            unique_count = 0
            cardinality_ratio = 0.0
            top_freq_ratio = 0.0

        is_constant = non_missing_count > 0 and unique_count <= 1
        is_near_constant = (
            not is_empty
            and not is_constant
            and non_missing_count >= 2
            and top_freq_ratio >= config.near_constant_threshold
        )
        is_high_cardinality = (
            col.inferred_dtype == ColumnDType.CATEGORICAL
            and non_missing_count >= config.high_cardinality_min_rows
            and cardinality_ratio >= config.high_cardinality_threshold
        )

        if is_empty:
            empty_cols.append(col.name)
        if is_constant:
            constant_cols.append(col.name)
        if is_near_constant:
            near_constant_cols.append(col.name)
        if is_high_cardinality:
            high_card_cols.append(col.name)

        column_profiles.append(
            ColumnProfile(
                name=col.name,
                inferred_dtype=col.inferred_dtype,
                raw_dtype=col.raw_dtype,
                non_missing_count=non_missing_count,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                cardinality_ratio=cardinality_ratio,
                is_constant=is_constant,
                is_near_constant=is_near_constant,
                is_empty=is_empty,
                is_high_cardinality=is_high_cardinality,
                numeric_stats=_profile_numeric_stats(col),
                categorical_distribution=_profile_categorical_distribution(col),
            )
        )

    return DatasetProfile(
        row_count=row_count,
        column_count=dataset.column_count,
        numerical_column_count=counts_by_dtype[ColumnDType.NUMERICAL],
        categorical_column_count=counts_by_dtype[ColumnDType.CATEGORICAL],
        boolean_column_count=counts_by_dtype[ColumnDType.BOOLEAN],
        datetime_column_count=counts_by_dtype[ColumnDType.DATETIME],
        other_column_count=counts_by_dtype[ColumnDType.OTHER],
        memory_usage_bytes=dataset.memory_usage_bytes,
        duplicate_row_count=duplicate_row_count,
        duplicate_row_pct=duplicate_row_pct,
        constant_columns=constant_cols,
        near_constant_columns=near_constant_cols,
        empty_columns=empty_cols,
        high_cardinality_columns=high_card_cols,
        columns=column_profiles,
    )


__all__ = ["profile_dataset"]
