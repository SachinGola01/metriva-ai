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
_INVALID_NUMERIC_TOKENS = frozenset(
    {"na", "n/a", "null", "none", "nan", "?", "-", "--", "unknown", "missing", "error", "invalid"}
)
_INFINITE_TOKENS = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})
_TARGET_NAME_HINTS = (
    "target",
    "label",
    "y",
    "class",
    "outcome",
    "churn",
    "fraud",
    "survived",
    "default",
    "diagnosis",
    "price",
    "salary",
)
_ID_NAME_TOKENS = ("id", "uuid", "guid", "key", "record_no", "row_no", "account_no")
_LEAKAGE_NAME_TOKENS = ("leak", "future_", "post_", "ground_truth", "target_copy", "label_copy")


def _try_float(val: object) -> tuple[bool, float | None]:
    if isinstance(val, bool):
        return False, None
    if isinstance(val, (int, float, np.number)):
        return True, float(val)
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return False, None
        try:
            return True, float(stripped)
        except ValueError:
            return False, None
    return False, None


def _count_infinite_and_invalid_numeric(col: NormalizedColumn) -> tuple[int, int]:
    """Count +/-inf values and corrupted numeric string tokens without mutating inputs."""
    inf_count = 0
    invalid_num_count = 0
    valid_mask = ~col.missing_mask
    if not np.any(valid_mask):
        return 0, 0

    if col.inferred_dtype == ColumnDType.NUMERICAL:
        try:
            vals = np.asarray(col.values[valid_mask], dtype=float)
            inf_count = int(np.sum(np.isinf(vals)))
        except (TypeError, ValueError):
            for val in col.values[valid_mask]:
                ok, num = _try_float(val)
                if ok and num is not None and np.isinf(num):
                    inf_count += 1
                elif not ok:
                    invalid_num_count += 1
        return inf_count, invalid_num_count

    if col.inferred_dtype in (ColumnDType.CATEGORICAL, ColumnDType.TEXT, ColumnDType.OTHER):
        non_missing = [val for val in col.values[valid_mask]]
        parsed_numeric = 0
        suspect_invalid = 0
        for val in non_missing:
            if isinstance(val, str):
                low = val.strip().lower()
                if low in _INFINITE_TOKENS:
                    inf_count += 1
                    continue
                if low in _INVALID_NUMERIC_TOKENS:
                    suspect_invalid += 1
                    continue
            ok, num = _try_float(val)
            if ok and num is not None:
                if np.isinf(num):
                    inf_count += 1
                else:
                    parsed_numeric += 1
            else:
                suspect_invalid += 1

        if non_missing and (parsed_numeric + inf_count) >= max(1, int(0.5 * len(non_missing))):
            invalid_num_count = suspect_invalid + inf_count
        else:
            invalid_num_count = sum(
                1
                for val in non_missing
                if isinstance(val, str)
                and val.strip().lower() in (_INVALID_NUMERIC_TOKENS | _INFINITE_TOKENS)
            )
    return inf_count, invalid_num_count


def _is_identifier_column(
    name: str,
    dtype: ColumnDType,
    unique_count: int,
    non_missing_count: int,
) -> bool:
    if non_missing_count == 0 or dtype == ColumnDType.TEXT:
        return False
    low = name.strip().lower()
    name_looks_like_id = (
        low in _ID_NAME_TOKENS
        or low.endswith("_id")
        or (low.endswith("id") and len(low) <= 8)
        or low.startswith("id_")
        or "uuid" in low
    )
    if name_looks_like_id and (unique_count / non_missing_count) >= 0.7:
        return True
    return bool(
        dtype == ColumnDType.CATEGORICAL
        and non_missing_count >= 10
        and (unique_count / non_missing_count) >= 0.98
        and ("_" in low or "id" in low or "code" in low)
    )


def _detect_potential_target(columns: list[NormalizedColumn]) -> str | None:
    for hint in _TARGET_NAME_HINTS:
        for col in columns:
            if col.name.strip().lower() == hint:
                return col.name
    for col in columns:
        low = col.name.strip().lower()
        if low.endswith("_target") or low.endswith("_label") or low.startswith("target_"):
            return col.name
    return None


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
    top_percentages = {label: float(cnt / non_missing_count) for label, cnt in ordered}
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
        ColumnDType.TEXT: 0,
        ColumnDType.OTHER: 0,
    }
    constant_cols: list[str] = []
    near_constant_cols: list[str] = []
    empty_cols: list[str] = []
    high_card_cols: list[str] = []
    potential_id_cols: list[str] = []
    potential_leakage_cols: list[str] = []
    total_infinite_values = 0
    total_invalid_numeric_values = 0
    potential_target = _detect_potential_target(list(dataset.columns))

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

        inf_count, invalid_num_count = _count_infinite_and_invalid_numeric(col)
        total_infinite_values += inf_count
        total_invalid_numeric_values += invalid_num_count
        is_text = col.inferred_dtype == ColumnDType.TEXT
        is_potential_id = _is_identifier_column(
            col.name,
            col.inferred_dtype,
            unique_count,
            non_missing_count,
        )
        if is_potential_id:
            potential_id_cols.append(col.name)
        low_col = col.name.strip().lower()
        if any(tok in low_col for tok in _LEAKAGE_NAME_TOKENS):
            potential_leakage_cols.append(col.name)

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
                is_text=is_text,
                is_potential_identifier=is_potential_id,
                infinite_value_count=inf_count,
                invalid_numeric_count=invalid_num_count,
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
        text_column_count=counts_by_dtype[ColumnDType.TEXT],
        other_column_count=counts_by_dtype[ColumnDType.OTHER],
        memory_usage_bytes=dataset.memory_usage_bytes,
        duplicate_row_count=duplicate_row_count,
        duplicate_row_pct=duplicate_row_pct,
        infinite_value_count=total_infinite_values,
        invalid_numeric_count=total_invalid_numeric_values,
        potential_target_column=potential_target,
        potential_id_columns=potential_id_cols,
        potential_leakage_columns=potential_leakage_cols,
        constant_columns=constant_cols,
        near_constant_columns=near_constant_cols,
        empty_columns=empty_cols,
        high_cardinality_columns=high_card_cols,
        columns=column_profiles,
    )


__all__ = ["profile_dataset"]
