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
from metriva.core.enums import ModelDomain
from metriva.core.exceptions import (
    DatasetError,
    ModelLoadError,
    SecurityError,
    UnsupportedModelError,
)
from metriva.core.logging import get_logger
from metriva.core.validation import (
    infer_domain_from_task,
    normalize_model_domain,
    normalize_task_type,
    validate_path,
)
from metriva.sdk import MissingDependencyError, inspect_model_artifact, load_model

_LOGGER = get_logger("metriva.cli.loaders")
_SUPPORTED_DATA_EXTENSIONS: frozenset[str] = frozenset({".csv", ".json", ".parquet"})
_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
_LARGE_FILE_BYTES: int = 50 * 1024 * 1024


@dataclass(frozen=True)
class LoadedTabularDataset:
    """Validated features, optional target, feature names, and non-fatal load warnings."""

    X: Any
    y: Any | None
    feature_names: tuple[str, ...]
    row_count: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class LoadedDomainDataset:
    """Validated domain-aware CLI dataset supporting Vision, NLP, Time Series, and Tabular."""

    X: Any
    y: Any | None
    domain: ModelDomain
    feature_names: tuple[str, ...]
    timestamps: tuple[Any, ...] | None
    timestamp_column: str | None
    annotations: tuple[Any, ...] | None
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


def resolve_cli_domain(
    domain: str | ModelDomain | None = None,
    task_type: str | None = None,
) -> ModelDomain:
    """Resolve CLI model domain from explicit --domain flag or --task-type."""
    if domain is not None:
        return normalize_model_domain(domain)
    if task_type is not None:
        return infer_domain_from_task(normalize_task_type(task_type))
    return ModelDomain.TABULAR


def load_domain_dataset(
    dataset_path: str | Path,
    *,
    domain: str | ModelDomain | None = None,
    task_type: str | None = None,
    target_column: str | None = None,
    text_column: str | None = None,
    timestamp_column: str | None = None,
    input_format: str | None = None,
    sample_size: int | None = None,
    seed: int = 42,
    allow_empty: bool = False,
) -> LoadedDomainDataset:
    """Safely load a Vision, NLP, Time Series, or Tabular dataset for CLI commands."""
    resolved_domain = resolve_cli_domain(domain, task_type)
    path = Path(dataset_path)
    if not path.exists():
        raise DatasetError(f"Dataset path does not exist: '{path}'.", context={"path": str(path)})

    warnings: list[str] = []
    if path.is_dir():
        img_paths = sorted(
            str(p)
            for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not img_paths and not allow_empty:
            raise DatasetError(
                f"No supported image files found in directory '{path}'.",
                context={"path": str(path)},
            )
        if sample_size is not None and len(img_paths) > sample_size:
            img_paths = img_paths[:sample_size]
            warnings.append(f"Image directory deterministically truncated to {sample_size} files.")
        return LoadedDomainDataset(
            X=img_paths,
            y=None,
            domain=ModelDomain.VISION,
            feature_names=(),
            timestamps=None,
            timestamp_column=None,
            annotations=None,
            row_count=len(img_paths),
            warnings=tuple(warnings),
        )

    validate_path(path, must_exist=True)
    if not path.is_file():
        raise DatasetError(f"Expected a dataset file at '{path}'.", context={"path": str(path)})
    fmt = (input_format or "auto").strip().lower()
    suffix = path.suffix.lower()

    if fmt in {"npz", "npy"} or (fmt == "auto" and suffix in {".npz", ".npy"}):
        # allow_pickle=False guarantees safe non-executable array loading
        loaded_np = np.load(path, allow_pickle=False)
        if isinstance(loaded_np, np.ndarray):
            X_arr = loaded_np
            y_arr = None
            ts_tuple: tuple[Any, ...] | None = None
        else:
            keys = list(loaded_np.files)
            if "X" in keys:
                X_arr = loaded_np["X"]
            elif "images" in keys:
                X_arr = loaded_np["images"]
            elif keys:
                X_arr = loaded_np[keys[0]]
            else:
                raise DatasetError(f"NPZ archive '{path}' contains no arrays.")
            y_arr = (
                loaded_np["y"]
                if "y" in keys
                else (loaded_np["labels"] if "labels" in keys else None)
            )
            ts_tuple = tuple(loaded_np["timestamps"].tolist()) if "timestamps" in keys else None
            loaded_np.close()
        n_rows = len(X_arr)
        if sample_size is not None and n_rows > sample_size:
            X_arr = X_arr[:sample_size]
            if y_arr is not None:
                y_arr = y_arr[:sample_size]
            if ts_tuple is not None:
                ts_tuple = ts_tuple[:sample_size]
            n_rows = len(X_arr)
            warnings.append(f"Array dataset deterministically sliced to {sample_size} samples.")
        return LoadedDomainDataset(
            X=X_arr,
            y=y_arr,
            domain=resolved_domain,
            feature_names=(),
            timestamps=ts_tuple,
            timestamp_column=timestamp_column,
            annotations=None,
            row_count=n_rows,
            warnings=tuple(warnings),
        )

    if fmt == "json" or (fmt == "auto" and suffix == ".json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            X_val = (
                payload.get("X")
                if "X" in payload
                else payload.get("images")
                or payload.get("texts")
                or payload.get("series")
                or payload.get("data")
            )
            if X_val is None:
                raise DatasetError(
                    f"JSON object '{path}' must contain one of keys: "
                    "X, images, texts, series, or data.",
                    context={"path": str(path), "keys": list(payload.keys())},
                )
            y_val = payload.get("y") if "y" in payload else payload.get("labels")
            anns_raw = payload.get("annotations")
            ts_raw = payload.get("timestamps")
            X_out: Any = (
                np.asarray(X_val, dtype=float)
                if resolved_domain in {ModelDomain.VISION, ModelDomain.TIME_SERIES}
                and isinstance(X_val, list)
                and X_val
                and not isinstance(X_val[0], str)
                else X_val
            )
            n_items = len(X_val) if hasattr(X_val, "__len__") else 0
            return LoadedDomainDataset(
                X=X_out,
                y=y_val,
                domain=resolved_domain,
                feature_names=tuple(payload.get("feature_names") or ()),
                timestamps=tuple(ts_raw) if isinstance(ts_raw, list) else None,
                timestamp_column=timestamp_column or payload.get("timestamp_column"),
                annotations=tuple(anns_raw) if isinstance(anns_raw, list) else None,
                row_count=int(n_items),
                warnings=tuple(warnings),
            )

    # CSV, Parquet, or JSON record list
    tab = load_tabular_dataset(
        path,
        target_column=target_column,
        sample_size=None if resolved_domain == ModelDomain.TIME_SERIES else sample_size,
        seed=seed,
        allow_empty=allow_empty,
    )
    all_warnings = list(tab.warnings)
    if (
        resolved_domain == ModelDomain.TIME_SERIES
        and sample_size is not None
        and tab.row_count > sample_size
    ):
        tab = load_tabular_dataset(
            path,
            target_column=target_column,
            sample_size=None,
            seed=seed,
            allow_empty=allow_empty,
        )
        all_warnings.append(
            f"Time series deterministically sliced chronologically to first {sample_size} steps."
        )

    X_tab = tab.X
    y_tab = tab.y
    feat_names = list(tab.feature_names)
    timestamps_out: tuple[Any, ...] | None = None

    def _extract_col(col_name: str) -> tuple[list[Any], Any, tuple[str, ...]]:
        idx = feat_names.index(col_name)
        if hasattr(X_tab, "iloc"):
            col_vals = X_tab[col_name].tolist()
            rem = X_tab.drop(columns=[col_name])
            return col_vals, rem, tuple(c for c in feat_names if c != col_name)
        arr = np.asarray(X_tab, dtype=object)
        col_vals = arr[:, idx].tolist()
        rem_idx = [i for i in range(arr.shape[1]) if i != idx]
        rem_arr = arr[:, rem_idx] if rem_idx else np.empty((len(arr), 0))
        return col_vals, rem_arr, tuple(feat_names[i] for i in rem_idx)

    if resolved_domain == ModelDomain.TIME_SERIES:
        ts_col = timestamp_column
        if ts_col is None:
            for cand in ("timestamp", "date", "datetime", "time"):
                if cand in feat_names:
                    ts_col = cand
                    break
        if ts_col is not None and ts_col in feat_names:
            ts_vals, rem_X, rem_names = _extract_col(ts_col)
            timestamps_out = tuple(ts_vals)
            X_tab = rem_X
            feat_names = list(rem_names)
        if sample_size is not None and tab.row_count > sample_size:
            X_tab = X_tab.iloc[:sample_size] if hasattr(X_tab, "iloc") else X_tab[:sample_size]
            if y_tab is not None:
                y_tab = y_tab[:sample_size]
            if timestamps_out is not None:
                timestamps_out = timestamps_out[:sample_size]
        if hasattr(X_tab, "to_numpy"):
            X_tab = X_tab.to_numpy()
        return LoadedDomainDataset(
            X=X_tab,
            y=y_tab,
            domain=resolved_domain,
            feature_names=tuple(feat_names),
            timestamps=timestamps_out,
            timestamp_column=ts_col or timestamp_column,
            annotations=None,
            row_count=len(X_tab),
            warnings=tuple(all_warnings),
        )

    if resolved_domain == ModelDomain.NLP:
        t_col = text_column
        if t_col is None:
            for cand in ("text", "sentence", "review", "document", "content"):
                if cand in feat_names:
                    t_col = cand
                    break
            if t_col is None and len(feat_names) == 1:
                t_col = feat_names[0]
        if t_col is None or t_col not in feat_names:
            raise DatasetError(
                f"NLP dataset '{path}' requires --text-col (available: {feat_names}).",
                context={"path": str(path), "columns": feat_names},
            )
        txt_vals, _, _ = _extract_col(t_col)
        texts = [
            "" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v)
            for v in txt_vals
        ]
        return LoadedDomainDataset(
            X=texts,
            y=y_tab,
            domain=resolved_domain,
            feature_names=(t_col,),
            timestamps=None,
            timestamp_column=None,
            annotations=None,
            row_count=len(texts),
            warnings=tuple(all_warnings),
        )

    if resolved_domain == ModelDomain.VISION:
        img_col = None
        for cand in ("image_path", "image", "path", "file", "filepath"):
            if cand in feat_names:
                img_col = cand
                break
        if img_col is not None:
            raw_paths, _, _ = _extract_col(img_col)
            resolved_paths = []
            for p_raw in raw_paths:
                p_cand = Path(str(p_raw))
                if not p_cand.is_absolute() and (path.parent / p_cand).exists():
                    resolved_paths.append(str(path.parent / p_cand))
                else:
                    resolved_paths.append(str(p_raw))
            return LoadedDomainDataset(
                X=resolved_paths,
                y=y_tab,
                domain=resolved_domain,
                feature_names=(img_col,),
                timestamps=None,
                timestamp_column=None,
                annotations=None,
                row_count=len(resolved_paths),
                warnings=tuple(all_warnings),
            )

    return LoadedDomainDataset(
        X=X_tab,
        y=y_tab,
        domain=resolved_domain,
        feature_names=tuple(feat_names),
        timestamps=timestamps_out,
        timestamp_column=timestamp_column,
        annotations=None,
        row_count=tab.row_count,
        warnings=tuple(all_warnings),
    )


__all__ = [
    "LoadedDomainDataset",
    "LoadedTabularDataset",
    "load_domain_dataset",
    "load_model_for_cli",
    "load_tabular_dataset",
    "resolve_cli_domain",
]
