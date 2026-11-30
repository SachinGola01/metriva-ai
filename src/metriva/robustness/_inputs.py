"""Non-mutating tabular input inspection, cloning, subsampling, and reconstruction helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.data_quality._normalize import is_pandas_dataframe, is_pandas_series
from metriva.robustness.exceptions import PerturbationError


@dataclass(frozen=True)
class TabularInputs:
    """Immutable view describing caller inputs without altering original objects."""

    is_dataframe: bool
    original_type_name: str
    feature_names: tuple[str, ...]
    numeric_indices: tuple[int, ...]
    categorical_indices: tuple[int, ...]
    boolean_indices: tuple[int, ...]
    sample_count: int
    feature_count: int
    raw_df: Any | None
    array_values: npt.NDArray[Any]


def _infer_column_kind(values: npt.NDArray[Any], raw_dtype_str: str) -> str:
    lowered = raw_dtype_str.lower()
    if lowered in {"bool", "boolean"} or values.dtype == np.bool_:
        return "boolean"
    if np.issubdtype(values.dtype, np.number):
        return "numeric"
    if values.dtype == object:
        non_null = [
            v
            for v in values
            if v is not None and not (isinstance(v, float) and np.isnan(v))
        ]
        if not non_null:
            return "categorical"
        if all(isinstance(v, bool) for v in non_null):
            return "boolean"
        if all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in non_null
        ):
            return "numeric"
    return "categorical"


def inspect_tabular_inputs(
    X: Any,
    *,
    feature_names: Sequence[str] | None = None,
) -> TabularInputs:
    """Validate and inspect 2D tabular features without mutating caller inputs."""
    if X is None:
        raise PerturbationError("Input feature matrix X must not be None.")

    if is_pandas_dataframe(X):
        row_count, col_count = X.shape
        if row_count == 0 or col_count == 0:
            raise PerturbationError(
                f"Input DataFrame must be non-empty, got shape ({row_count}, {col_count})."
            )
        cols = [str(c) for c in X.columns]
        if feature_names is not None:
            if len(feature_names) != col_count:
                raise PerturbationError(
                    f"feature_names length ({len(feature_names)}) does not match "
                    f"column count ({col_count})."
                )
            cols = [str(c) for c in feature_names]
        arr = X.to_numpy(copy=True)
        raw_df = X.copy(deep=True)
        dtypes = [str(X.iloc[:, idx].dtype) for idx in range(col_count)]
        is_df = True
    else:
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise PerturbationError(
                f"Input X must be 2D tabular data, got {arr.ndim}D.",
                context={"ndim": int(arr.ndim)},
            )
        row_count, col_count = arr.shape
        if row_count == 0 or col_count == 0:
            raise PerturbationError(
                f"Input array must be non-empty, got shape ({row_count}, {col_count})."
            )
        arr = np.array(arr, copy=True)
        if feature_names is not None:
            if len(feature_names) != col_count:
                raise PerturbationError(
                    f"feature_names length ({len(feature_names)}) does not match "
                    f"feature count ({col_count})."
                )
            cols = [str(c) for c in feature_names]
        else:
            cols = [f"feature_{idx}" for idx in range(col_count)]
        raw_df = None
        dtypes = [str(arr[:, idx].dtype) for idx in range(col_count)]
        is_df = False

    num_idx: list[int] = []
    cat_idx: list[int] = []
    bool_idx: list[int] = []
    for idx in range(col_count):
        kind = _infer_column_kind(arr[:, idx], dtypes[idx])
        if kind == "numeric":
            num_idx.append(idx)
        elif kind == "boolean":
            bool_idx.append(idx)
        else:
            cat_idx.append(idx)

    return TabularInputs(
        is_dataframe=is_df,
        original_type_name=type(X).__name__,
        feature_names=tuple(cols),
        numeric_indices=tuple(num_idx),
        categorical_indices=tuple(cat_idx),
        boolean_indices=tuple(bool_idx),
        sample_count=int(row_count),
        feature_count=int(col_count),
        raw_df=raw_df,
        array_values=arr,
    )


def subsample_indices(
    row_count: int,
    sample_size: int | None,
    seed: int,
) -> npt.NDArray[np.intp]:
    """Deterministically select sample indices without replacement."""
    if sample_size is None or sample_size >= row_count:
        return np.arange(row_count, dtype=np.intp)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(row_count, size=sample_size, replace=False)
    chosen.sort()
    return np.asarray(chosen, dtype=np.intp)


def slice_inputs(
    tabular: TabularInputs,
    indices: npt.NDArray[np.intp],
    y: Any = None,
) -> tuple[TabularInputs, Any]:
    """Return a newly copied, subsampled TabularInputs and optional aligned target array."""
    sliced_arr = np.array(tabular.array_values[indices], copy=True)
    if tabular.is_dataframe and tabular.raw_df is not None:
        sliced_df = tabular.raw_df.iloc[indices].copy(deep=True).reset_index(drop=True)
    else:
        sliced_df = None

    sliced_tab = TabularInputs(
        is_dataframe=tabular.is_dataframe,
        original_type_name=tabular.original_type_name,
        feature_names=tabular.feature_names,
        numeric_indices=tabular.numeric_indices,
        categorical_indices=tabular.categorical_indices,
        boolean_indices=tabular.boolean_indices,
        sample_count=len(indices),
        feature_count=tabular.feature_count,
        raw_df=sliced_df,
        array_values=sliced_arr,
    )

    sliced_y: Any = None
    if y is not None:
        if is_pandas_series(y):
            sliced_y = y.iloc[indices].to_numpy(copy=True)
        else:
            y_arr = np.asarray(y)
            if y_arr.shape[0] != tabular.sample_count:
                raise PerturbationError(
                    f"Target length ({y_arr.shape[0]}) does not match X rows "
                    f"({tabular.sample_count})."
                )
            sliced_y = np.array(y_arr[indices], copy=True)

    return sliced_tab, sliced_y


def clone_inputs_for_adapter(tabular: TabularInputs) -> Any:
    """Return a fresh copy in the caller's native container shape (DataFrame or ndarray)."""
    if tabular.is_dataframe and tabular.raw_df is not None:
        return tabular.raw_df.copy(deep=True)
    return np.array(tabular.array_values, copy=True)


def set_column_values(
    inputs_obj: Any,
    tabular: TabularInputs,
    col_idx: int,
    new_values: npt.NDArray[Any],
    *,
    allow_float_cast: bool = False,
) -> Any:
    """Set perturbed values on a cloned DataFrame or ndarray cleanly without mutating inputs."""
    col_name = tabular.feature_names[col_idx]
    if tabular.is_dataframe and is_pandas_dataframe(inputs_obj):
        target_series = inputs_obj[col_name]
        dtype_str = str(target_series.dtype).lower()
        if (
            allow_float_cast
            and np.issubdtype(new_values.dtype, np.floating)
            and ("int" in dtype_str or "bool" in dtype_str)
        ):
            inputs_obj[col_name] = new_values.astype(float)
        else:
            try:
                inputs_obj[col_name] = new_values
            except (TypeError, ValueError):
                inputs_obj[col_name] = new_values.astype(object)
        return inputs_obj

    arr = np.asarray(inputs_obj)
    if (
        allow_float_cast
        and np.issubdtype(new_values.dtype, np.floating)
        and not np.issubdtype(arr.dtype, np.floating)
        and arr.dtype != object
    ):
        arr = arr.astype(float)
    try:
        arr[:, col_idx] = new_values
    except (TypeError, ValueError):
        arr = arr.astype(object)
        arr[:, col_idx] = new_values
    return arr


__all__ = [
    "TabularInputs",
    "clone_inputs_for_adapter",
    "inspect_tabular_inputs",
    "set_column_values",
    "slice_inputs",
    "subsample_indices",
]
