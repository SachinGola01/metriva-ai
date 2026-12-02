"""Non-mutating dataset normalization across Pandas, NumPy, and record inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.exceptions import DataQualityError
from metriva.data_quality.results import ColumnDType


@dataclass(frozen=True)
class NormalizedColumn:
    """Read-only normalized representation of one dataset column."""

    name: str
    values: npt.NDArray[Any]
    raw_dtype: str
    inferred_dtype: ColumnDType
    nan_or_none_mask: npt.NDArray[np.bool_]
    empty_string_mask: npt.NDArray[np.bool_]
    missing_mask: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class NormalizedDataset:
    """Non-mutating normalized view of features and optional target."""

    row_count: int
    column_count: int
    memory_usage_bytes: int
    columns: tuple[NormalizedColumn, ...]
    column_map: dict[str, NormalizedColumn]
    target_column: str | None
    target_values: npt.NDArray[Any] | None
    target_dtype: ColumnDType | None
    target_missing_mask: npt.NDArray[np.bool_] | None

    @property
    def feature_names(self) -> list[str]:
        return [col.name for col in self.columns]


def is_pandas_dataframe(obj: Any) -> bool:
    """Return True if obj is a pandas DataFrame without requiring pandas import."""
    cls = type(obj)
    return cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas")


def is_pandas_series(obj: Any) -> bool:
    """Return True if obj is a pandas Series without requiring pandas import."""
    cls = type(obj)
    return cls.__name__ == "Series" and cls.__module__.startswith("pandas")


def _looks_like_free_text(values: list[str]) -> bool:
    """Distinguish multi-word unstructured text from discrete categorical labels."""
    if len(values) < 3:
        return False
    stripped = [v.strip() for v in values if v.strip()]
    if len(stripped) < 3:
        return False
    word_counts = [len(v.split()) for v in stripped]
    lengths = [len(v) for v in stripped]
    avg_words = sum(word_counts) / len(stripped)
    avg_len = sum(lengths) / len(stripped)
    space_ratio = sum(1 for v in stripped if " " in v) / len(stripped)
    unique_ratio = len(set(stripped)) / len(stripped)
    if len(stripped) >= 20 and unique_ratio < 0.4 and avg_len < 48:
        return False
    return (avg_words >= 3.5 and avg_len >= 20.0 and space_ratio >= 0.7) or (
        avg_len >= 48.0 and space_ratio >= 0.5
    )


def _infer_dtype_from_array(arr: npt.NDArray[Any], raw_dtype_str: str) -> ColumnDType:
    lowered = raw_dtype_str.lower()
    if "datetime" in lowered or np.issubdtype(arr.dtype, np.datetime64):
        return ColumnDType.DATETIME
    if lowered in {"bool", "boolean"} or arr.dtype == np.bool_:
        return ColumnDType.BOOLEAN
    if np.issubdtype(arr.dtype, np.number):
        return ColumnDType.NUMERICAL
    if arr.dtype == object:
        non_null = [v for v in arr if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if not non_null:
            return ColumnDType.OTHER
        if all(isinstance(v, bool) for v in non_null):
            return ColumnDType.BOOLEAN
        if all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in non_null
        ):
            return ColumnDType.NUMERICAL
        if all(isinstance(v, (datetime, date, np.datetime64)) for v in non_null):
            return ColumnDType.DATETIME
        if all(isinstance(v, str) for v in non_null):
            if _looks_like_free_text(non_null):
                return ColumnDType.TEXT
            return ColumnDType.CATEGORICAL
    if "category" in lowered:
        return ColumnDType.CATEGORICAL
    if "string" in lowered or "str" in lowered:
        non_null_str = [str(v) for v in arr if v is not None]
        if non_null_str and _looks_like_free_text(non_null_str):
            return ColumnDType.TEXT
        return ColumnDType.CATEGORICAL
    return ColumnDType.CATEGORICAL


def _compute_missing_masks(
    arr: npt.NDArray[Any],
    *,
    treat_empty_strings: bool,
    treat_whitespace: bool,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    n = len(arr)
    nan_mask: npt.NDArray[np.bool_] = np.zeros(n, dtype=bool)
    empty_mask: npt.NDArray[np.bool_] = np.zeros(n, dtype=bool)

    if n == 0:
        return nan_mask, empty_mask, nan_mask.copy()

    if np.issubdtype(arr.dtype, np.floating):
        nan_mask = np.asarray(~np.isfinite(arr) & np.isnan(arr), dtype=bool)
    elif np.issubdtype(arr.dtype, np.datetime64):
        nan_mask = np.asarray(np.isnat(arr), dtype=bool)
    elif np.issubdtype(arr.dtype, np.str_) or np.issubdtype(arr.dtype, np.bytes_):
        for idx, val in enumerate(arr):
            text = val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)
            if treat_empty_strings and (text == "" or (treat_whitespace and text.strip() == "")):
                empty_mask[idx] = True
    elif arr.dtype == object:
        for idx, val in enumerate(arr):
            if (
                val is None
                or val is np.nan
                or (isinstance(val, (float, np.floating)) and np.isnan(val))
                or type(val).__name__ == "NAType"
                or (hasattr(val, "isoformat") is False and str(val) == "NaT")
            ):
                nan_mask[idx] = True
            elif isinstance(val, str) and treat_empty_strings:
                if val == "" or (treat_whitespace and val.strip() == ""):
                    empty_mask[idx] = True
            else:
                # Handle pandas.Timestamp('NaT') or pd.NA safely without importing pandas.
                try:
                    if str(val) in {"NaT", "<NA>"} and type(val).__module__.startswith("pandas"):
                        nan_mask[idx] = True
                except Exception:
                    pass

    return nan_mask, empty_mask, np.asarray(nan_mask | empty_mask, dtype=bool)


def _extract_pandas_column(
    series: Any,
    *,
    treat_empty_strings: bool,
    treat_whitespace: bool,
) -> tuple[npt.NDArray[Any], str, ColumnDType, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    raw_dtype = str(series.dtype)
    # Use pandas isna() directly for exact NaN/None/pd.NA/NaT detection.
    pd_isna = np.asarray(series.isna().to_numpy(), dtype=bool)

    if raw_dtype == "boolean":
        arr = series.to_numpy(dtype=object, na_value=None)
        inferred = ColumnDType.BOOLEAN
    elif "datetime" in raw_dtype:
        arr = series.to_numpy()
        inferred = ColumnDType.DATETIME
    elif "category" in raw_dtype:
        arr = series.to_numpy(dtype=object, na_value=None)
        inferred = ColumnDType.CATEGORICAL
    elif "string" in raw_dtype:
        arr = series.to_numpy(dtype=object, na_value=None)
        inferred = _infer_dtype_from_array(arr, raw_dtype)
    else:
        arr = series.to_numpy()
        inferred = _infer_dtype_from_array(arr, raw_dtype)

    empty_mask = np.zeros(len(arr), dtype=bool)
    if treat_empty_strings and arr.dtype == object:
        for idx, val in enumerate(arr):
            if (
                not pd_isna[idx]
                and isinstance(val, str)
                and (val == "" or (treat_whitespace and val.strip() == ""))
            ):
                empty_mask[idx] = True

    return arr, raw_dtype, inferred, pd_isna, empty_mask


def canonical_cell_key(value: Any, is_missing: bool) -> tuple[int, Any]:
    """Return a hashable, deterministic representation for row/column equality."""
    if is_missing:
        return (0, None)
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, bool):
        return (1, value)
    if isinstance(value, (int, float, str, bytes)):
        return (2, value)
    return (3, repr(value))


def normalize_dataset(
    data: Any,
    *,
    target: Any = None,
    feature_names: Sequence[str] | None = None,
    config: DataQualityConfig | None = None,
) -> NormalizedDataset:
    """Convert supported DataFrame, NumPy, or record inputs into NormalizedDataset."""
    if data is None:
        raise DataQualityError("Dataset input must not be None.")

    cfg = config or DataQualityConfig()
    treat_empty = cfg.treat_empty_strings_as_missing
    treat_ws = cfg.treat_whitespace_as_missing

    columns_list: list[NormalizedColumn] = []
    target_col_name: str | None = cfg.target_column
    target_arr: npt.NDArray[Any] | None = None
    target_dtype: ColumnDType | None = None
    target_missing: npt.NDArray[np.bool_] | None = None

    if is_pandas_dataframe(data):
        row_count = int(data.shape[0])
        col_names = [str(col) for col in data.columns]
        if len(set(col_names)) != len(col_names):
            raise DataQualityError("DataFrame contains duplicate column names.")
        memory_bytes = int(data.memory_usage(deep=True).sum())

        if target_col_name is not None:
            if target_col_name not in col_names:
                raise DataQualityError(
                    f"Configured target_column '{target_col_name}' not found in dataset columns.",
                    context={"target_column": target_col_name, "columns": col_names},
                )
            if target is not None:
                raise DataQualityError(
                    "Provide either 'target_column' in DataFrame or separate 'target', not both."
                )

        for col_raw, col_name in zip(data.columns, col_names, strict=True):
            series = data[col_raw]
            arr, raw_dtype, inferred, nan_mask, empty_mask = _extract_pandas_column(
                series,
                treat_empty_strings=treat_empty,
                treat_whitespace=treat_ws,
            )
            combined = np.asarray(nan_mask | empty_mask, dtype=bool)
            if target_col_name is not None and col_name == target_col_name:
                target_arr = arr
                target_dtype = inferred
                target_missing = combined
            else:
                columns_list.append(
                    NormalizedColumn(
                        name=col_name,
                        values=arr,
                        raw_dtype=raw_dtype,
                        inferred_dtype=inferred,
                        nan_or_none_mask=nan_mask,
                        empty_string_mask=empty_mask,
                        missing_mask=combined,
                    )
                )

    elif isinstance(data, np.ndarray):
        if data.ndim == 0 or data.ndim > 2:
            raise DataQualityError(
                f"NumPy dataset input must be 1D or 2D, got {data.ndim}D.",
                context={"ndim": int(data.ndim)},
            )
        arr_2d = data.reshape(-1, 1) if data.ndim == 1 else data
        row_count = int(arr_2d.shape[0])
        n_cols = int(arr_2d.shape[1])
        memory_bytes = int(arr_2d.nbytes)

        if feature_names is not None:
            col_names = [str(name) for name in feature_names]
            if len(col_names) != n_cols:
                raise DataQualityError(
                    f"Length of feature_names ({len(col_names)}) does not match "
                    f"NumPy column count ({n_cols})."
                )
            if len(set(col_names)) != len(col_names):
                raise DataQualityError("feature_names must not contain duplicates.")
        else:
            col_names = [f"feature_{idx}" for idx in range(n_cols)]

        for idx, col_name in enumerate(col_names):
            col_arr = arr_2d[:, idx]
            raw_dtype = str(col_arr.dtype)
            inferred = _infer_dtype_from_array(col_arr, raw_dtype)
            nan_mask, empty_mask, combined = _compute_missing_masks(
                col_arr,
                treat_empty_strings=treat_empty,
                treat_whitespace=treat_ws,
            )
            if target_col_name is not None and col_name == target_col_name:
                target_arr = col_arr
                target_dtype = inferred
                target_missing = combined
            else:
                columns_list.append(
                    NormalizedColumn(
                        name=col_name,
                        values=col_arr,
                        raw_dtype=raw_dtype,
                        inferred_dtype=inferred,
                        nan_or_none_mask=nan_mask,
                        empty_string_mask=empty_mask,
                        missing_mask=combined,
                    )
                )
        if target_col_name is not None and target_arr is None and target is None:
            raise DataQualityError(
                f"Configured target_column '{target_col_name}' not found in feature_names."
            )

    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        if len(data) == 0:
            col_names = [str(n) for n in feature_names] if feature_names else []
            row_count = 0
            memory_bytes = 0
            for col_name in col_names:
                empty_arr = np.asarray([], dtype=object)
                empty_bool = np.zeros(0, dtype=bool)
                columns_list.append(
                    NormalizedColumn(
                        name=col_name,
                        values=empty_arr,
                        raw_dtype="object",
                        inferred_dtype=ColumnDType.OTHER,
                        nan_or_none_mask=empty_bool,
                        empty_string_mask=empty_bool,
                        missing_mask=empty_bool,
                    )
                )
        elif all(isinstance(row, Mapping) for row in data):
            row_count = len(data)
            keys: list[str] = []
            seen_keys: set[str] = set()
            for row in data:
                for key in row:
                    k_str = str(key)
                    if k_str not in seen_keys:
                        seen_keys.add(k_str)
                        keys.append(k_str)
            memory_bytes = sum(len(repr(row).encode("utf-8")) for row in data)
            for col_name in keys:
                col_arr = np.asarray([row.get(col_name, None) for row in data], dtype=object)
                inferred = _infer_dtype_from_array(col_arr, "object")
                nan_mask, empty_mask, combined = _compute_missing_masks(
                    col_arr,
                    treat_empty_strings=treat_empty,
                    treat_whitespace=treat_ws,
                )
                if target_col_name is not None and col_name == target_col_name:
                    target_arr = col_arr
                    target_dtype = inferred
                    target_missing = combined
                else:
                    columns_list.append(
                        NormalizedColumn(
                            name=col_name,
                            values=col_arr,
                            raw_dtype="object",
                            inferred_dtype=inferred,
                            nan_or_none_mask=nan_mask,
                            empty_string_mask=empty_mask,
                            missing_mask=combined,
                        )
                    )
            if target_col_name is not None and target_arr is None and target is None:
                raise DataQualityError(
                    f"Configured target_column '{target_col_name}' not found in records."
                )
        else:
            raise DataQualityError(
                "Unsupported sequence dataset input. Provide a DataFrame, 1D/2D NumPy array, "
                "or sequence of mappings."
            )
    else:
        raise DataQualityError(
            f"Unsupported dataset type '{type(data).__name__}'. Expected pandas DataFrame, "
            "NumPy ndarray, or sequence of mappings.",
            context={"input_type": type(data).__name__},
        )

    if target is not None:
        if is_pandas_series(target):
            t_arr, _t_raw, t_inferred, t_nan, t_empty = _extract_pandas_column(
                target,
                treat_empty_strings=treat_empty,
                treat_whitespace=treat_ws,
            )
            target_arr = t_arr
            target_dtype = t_inferred
            target_missing = np.asarray(t_nan | t_empty, dtype=bool)
            if target_col_name is None:
                target_col_name = str(target.name) if target.name is not None else "target"
        else:
            t_arr = np.asarray(target)
            if t_arr.ndim != 1:
                raise DataQualityError(
                    f"Target array must be 1D, got {t_arr.ndim}D.",
                    context={"target_ndim": int(t_arr.ndim)},
                )
            t_nan, t_empty, t_comb = _compute_missing_masks(
                t_arr,
                treat_empty_strings=treat_empty,
                treat_whitespace=treat_ws,
            )
            target_arr = t_arr
            target_dtype = _infer_dtype_from_array(t_arr, str(t_arr.dtype))
            target_missing = t_comb
            if target_col_name is None:
                target_col_name = "target"

        if len(target_arr) != row_count:
            raise DataQualityError(
                f"Target length ({len(target_arr)}) does not match "
                f"dataset row count ({row_count}).",
                context={"target_rows": len(target_arr), "dataset_rows": row_count},
            )

    col_map = {col.name: col for col in columns_list}
    return NormalizedDataset(
        row_count=row_count,
        column_count=len(columns_list),
        memory_usage_bytes=memory_bytes,
        columns=tuple(columns_list),
        column_map=col_map,
        target_column=target_col_name,
        target_values=target_arr,
        target_dtype=target_dtype,
        target_missing_mask=target_missing,
    )


__all__ = [
    "NormalizedColumn",
    "NormalizedDataset",
    "canonical_cell_key",
    "is_pandas_dataframe",
    "is_pandas_series",
    "normalize_dataset",
]
