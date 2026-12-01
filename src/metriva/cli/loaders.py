"""Safe, non-mutating dataset and artifact loaders for the MetrivaAI CLI."""

from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from metriva.adapters import ArtifactFormat, BaseModelAdapter
from metriva.core.exceptions import (
    DatasetError,
    ModelLoadError,
    SecurityError,
    UnsupportedModelError,
)
from metriva.core.logging import get_logger
from metriva.core.validation import validate_path
from metriva.sdk import MissingDependencyError, inspect_model_artifact, load_model

_LOGGER = get_logger("metriva.cli.loaders")
_SUPPORTED_DATA_EXTENSIONS: frozenset[str] = frozenset({".csv", ".json", ".parquet"})
_LARGE_FILE_BYTES: int = 50 * 1024 * 1024


@dataclass(frozen=True)
class LoadedTabularDataset:
    """Validated features, optional target, feature names, and non-fatal load warnings."""

    X: Any
    y: Any | None
    feature_names: tuple[str, ...]
    row_count: int
    warnings: tuple[str, ...]


def _parse_csv_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "" or text.lower() in {"na", "nan", "null", "none"}:
        return np.nan
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if "." not in text and "e" not in lowered:
            return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return raw


def _read_csv_fallback(path: Path) -> list[dict[str, Any]]:
    """Read CSV safely using Python's standard library when pandas is absent."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise DatasetError(
                f"CSV dataset '{path}' has no header row.",
                context={"path": str(path)},
            )
        rows: list[dict[str, Any]] = []
        for row in reader:
            rows.append(
                {str(k): _parse_csv_scalar(v or "") for k, v in row.items() if k is not None}
            )
        return rows


def load_tabular_dataset(
    dataset_path: str | Path,
    *,
    target_column: str | None = None,
    feature_columns: Sequence[str] | None = None,
    sample_size: int | None = None,
    seed: int = 42,
    allow_empty: bool = False,
) -> LoadedTabularDataset:
    """Safely load a tabular dataset from CSV, JSON, or Parquet without mutating source files."""
    path = validate_path(dataset_path, field_name="dataset_path")
    if not path.is_file():
        raise DatasetError(
            f"Dataset file does not exist: '{path}'.",
            context={"path": str(path)},
        )

    ext = path.suffix.lower()
    if ext not in _SUPPORTED_DATA_EXTENSIONS:
        supported = ", ".join(sorted(_SUPPORTED_DATA_EXTENSIONS))
        raise DatasetError(
            f"Unsupported dataset format '{ext or 'none'}'. Supported formats: {supported}.",
            context={"path": str(path), "extension": ext},
        )

    warnings: list[str] = []
    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        raise DatasetError(f"Cannot stat dataset '{path}': {exc}", cause=exc) from exc
    if size_bytes == 0:
        if not allow_empty:
            raise DatasetError(
                f"Dataset file '{path}' is empty (0 bytes).",
                context={"path": str(path)},
            )
    elif size_bytes > _LARGE_FILE_BYTES:
        warnings.append(
            f"Large dataset file ({size_bytes / (1024 * 1024):.1f} MB); consider `--sample-size`."
        )

    has_pandas = importlib.util.find_spec("pandas") is not None
    df_or_records: Any

    try:
        if ext == ".csv":
            if has_pandas:
                pd = importlib.import_module("pandas")
                df_or_records = pd.read_csv(path)
            else:
                df_or_records = _read_csv_fallback(path)
        elif ext == ".json":
            raw_text = path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                if has_pandas:
                    pd = importlib.import_module("pandas")
                    df_or_records = pd.DataFrame(parsed)
                else:
                    df_or_records = parsed
            elif isinstance(parsed, dict) and has_pandas:
                pd = importlib.import_module("pandas")
                df_or_records = pd.DataFrame(parsed)
            else:
                raise DatasetError(
                    f"JSON dataset '{path}' must contain a list of records (or columnar object).",
                    context={"path": str(path)},
                )
        else:  # .parquet
            if not has_pandas:
                raise MissingDependencyError(
                    "parquet",
                    ["pandas", "pyarrow"],
                    install_extra="core",
                )
            pd = importlib.import_module("pandas")
            df_or_records = pd.read_parquet(path)
    except (DatasetError, MissingDependencyError):
        raise
    except UnicodeDecodeError as exc:
        raise DatasetError(
            f"Encoding error reading '{path}': expected UTF-8 text ({exc}).",
            context={"path": str(path)},
            cause=exc,
        ) from exc
    except Exception as exc:
        raise DatasetError(
            f"Failed to load dataset '{path}': {exc}",
            context={"path": str(path)},
            cause=exc,
        ) from exc

    # Normalize inspection & slicing for pandas DataFrame vs fallback records
    if has_pandas and type(df_or_records).__name__ == "DataFrame":
        all_cols = [str(c) for c in df_or_records.columns]
        n_rows = len(df_or_records)
        if n_rows == 0 and not allow_empty:
            raise DatasetError(
                f"Dataset '{path}' contains 0 rows.",
                context={"path": str(path)},
            )
        if sample_size is not None and n_rows > sample_size:
            df_or_records = df_or_records.sample(n=sample_size, random_state=seed).sort_index()
            n_rows = len(df_or_records)
            warnings.append(f"Dataset deterministically subsampled to {sample_size} rows.")

        y_out: Any | None = None
        if target_column is not None:
            if target_column not in all_cols:
                raise DatasetError(
                    f"Target column '{target_column}' not found. Available columns: {all_cols}",
                    context={"target_column": target_column, "columns": all_cols},
                )
            y_out = df_or_records[target_column].copy()

        if feature_columns is not None:
            missing_feats = [c for c in feature_columns if c not in all_cols]
            if missing_feats:
                raise DatasetError(
                    f"Requested feature columns not found: {missing_feats}",
                    context={"missing_features": missing_feats, "columns": all_cols},
                )
            feat_cols = list(feature_columns)
        else:
            feat_cols = [c for c in all_cols if c != target_column]

        if not feat_cols:
            raise DatasetError(
                "Dataset contains no feature columns after excluding target column.",
                context={"path": str(path)},
            )
        X_out = df_or_records[feat_cols].copy()
        return LoadedTabularDataset(
            X=X_out,
            y=y_out,
            feature_names=tuple(feat_cols),
            row_count=n_rows,
            warnings=tuple(warnings),
        )

    # Pure Python record list fallback (when pandas is absent)
    records: list[dict[str, Any]] = list(df_or_records)
    n_rows = len(records)
    if n_rows == 0:
        if not allow_empty:
            raise DatasetError(f"Dataset '{path}' contains 0 rows.", context={"path": str(path)})
        return LoadedTabularDataset(
            X=np.empty((0, 0), dtype=float),
            y=None,
            feature_names=(),
            row_count=0,
            warnings=tuple(warnings),
        )

    all_cols = list(records[0].keys())
    if sample_size is not None and n_rows > sample_size:
        rng = np.random.default_rng(seed)
        chosen = sorted(int(i) for i in rng.choice(n_rows, size=sample_size, replace=False))
        records = [records[i] for i in chosen]
        n_rows = len(records)
        warnings.append(f"Dataset deterministically subsampled to {sample_size} rows.")

    y_out_arr: Any | None = None
    if target_column is not None:
        if target_column not in all_cols:
            raise DatasetError(
                f"Target column '{target_column}' not found. Available columns: {all_cols}",
                context={"target_column": target_column, "columns": all_cols},
            )
        y_out_arr = np.array([r[target_column] for r in records])

    if feature_columns is not None:
        missing_feats = [c for c in feature_columns if c not in all_cols]
        if missing_feats:
            raise DatasetError(
                f"Requested feature columns not found: {missing_feats}",
                context={"missing_features": missing_feats},
            )
        feat_cols = list(feature_columns)
    else:
        feat_cols = [c for c in all_cols if c != target_column]

    matrix = np.array([[r[col] for col in feat_cols] for r in records], dtype=object)
    # Try safe float conversion if all values are numeric/NaN
    try:
        matrix_float = matrix.astype(float)
        matrix = matrix_float
    except (TypeError, ValueError):
        pass

    return LoadedTabularDataset(
        X=matrix,
        y=y_out_arr,
        feature_names=tuple(feat_cols),
        row_count=n_rows,
        warnings=tuple(warnings),
    )


def load_model_for_cli(
    model_path: str | Path,
    *,
    trust_model: bool = False,
    framework: str | None = None,
) -> BaseModelAdapter:
    """Safely load a model artifact for CLI execution.

    Non-executable ONNX artifacts load directly without pickle when `onnxruntime`
    is installed. Formats requiring code deserialization (pickle, joblib, torch
    checkpoints) are strictly refused unless ``trust_model=True`` is explicitly given.
    """
    inspection = inspect_model_artifact(model_path)
    if not inspection.exists:
        raise ModelLoadError(
            f"Model artifact does not exist: '{inspection.path}'.",
            context={"path": str(inspection.path)},
        )

    if inspection.requires_trust_opt_in and not trust_model:
        raise SecurityError(
            f"Refusing automatic deserialization of '{inspection.path}' "
            f"(format={inspection.detected_format.value}) because pickle/executable formats "
            "can run arbitrary code on load. Inspect safely with `metriva model inspect`, "
            "or pass `--trust-model` only for artifacts you created or verified.",
            context={
                "path": str(inspection.path),
                "format": inspection.detected_format.value,
                "requires_trust_opt_in": True,
            },
        )

    if inspection.detected_format == ArtifactFormat.ONNX:
        if importlib.util.find_spec("onnxruntime") is None:
            raise MissingDependencyError("onnx", ["onnxruntime"], install_extra="onnx")
        ort = importlib.import_module("onnxruntime")
        session = ort.InferenceSession(str(inspection.path))
        return load_model(session, framework=framework, model_ref=inspection.path)

    if not trust_model:
        if inspection.missing_dependencies:
            raise MissingDependencyError(
                inspection.detected_format.value,
                list(inspection.missing_dependencies),
            )
        raise UnsupportedModelError(
            f"Automatic CLI loading for format '{inspection.detected_format.value}' is not "
            "supported without an in-memory SDK session.",
            context={"format": inspection.detected_format.value},
        )

    _LOGGER.warning(
        "Loading user-trusted model artifact via explicit --trust-model flag",
        extra={
            "context": {"path": str(inspection.path), "format": inspection.detected_format.value}
        },
    )

    try:
        if inspection.detected_format == ArtifactFormat.JOBLIB:
            if importlib.util.find_spec("joblib") is None:
                raise MissingDependencyError("joblib", ["joblib"])
            joblib = importlib.import_module("joblib")
            loaded_obj = joblib.load(inspection.path)
        elif inspection.detected_format == ArtifactFormat.PICKLE:
            with inspection.path.open("rb") as handle:
                loaded_obj = pickle.load(handle)
        else:
            if inspection.missing_dependencies:
                raise MissingDependencyError(
                    inspection.detected_format.value,
                    list(inspection.missing_dependencies),
                )
            raise UnsupportedModelError(
                f"Direct `--trust-model` CLI loading is not supported for format "
                f"'{inspection.detected_format.value}'; load via Python SDK instead.",
                context={"format": inspection.detected_format.value},
            )
    except (SecurityError, UnsupportedModelError, MissingDependencyError):
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load trusted artifact '{inspection.path}': {exc}",
            context={"path": str(inspection.path)},
            cause=exc,
        ) from exc

    return load_model(loaded_obj, framework=framework, model_ref=inspection.path)


__all__ = [
    "LoadedTabularDataset",
    "load_model_for_cli",
    "load_tabular_dataset",
]
