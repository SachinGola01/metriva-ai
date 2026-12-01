"""Universal typed domain data adapters for Vision, NLP, and Time Series inputs."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import Field

from metriva.adapters.exceptions import MissingDependencyError
from metriva.core.enums import ModelDomain, TaskType
from metriva.core.exceptions import DatasetError, ValidationError
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import infer_domain_from_task, normalize_model_domain

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif", ".gif"}
)


class DetectionAnnotation(MetrivaDomainModel):
    """Structured bounding-box annotation for a single image ([x1, y1, x2, y2])."""

    boxes: list[list[float]] = Field(default_factory=list)
    labels: list[int | str] = Field(default_factory=list)
    scores: list[float] | None = None


class VisionInputContract(MetrivaDomainModel):
    """Validated structural contract for computer vision image inputs."""

    layout: str
    sample_count: int = Field(ge=0)
    image_shapes: list[tuple[int, ...]] = Field(default_factory=list)
    channel_counts: list[int | None] = Field(default_factory=list)
    file_paths: list[str] = Field(default_factory=list)
    valid_indices: list[int] = Field(default_factory=list)
    invalid_items: dict[int, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class NLPInputContract(MetrivaDomainModel):
    """Validated structural contract for NLP raw text, tokenized, or encoded inputs."""

    input_kind: str
    sample_count: int = Field(ge=0)
    unexpected_type_indices: list[int] = Field(default_factory=list)
    empty_indices: list[int] = Field(default_factory=list)
    encoding_error_indices: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TimeSeriesInputContract(MetrivaDomainModel):
    """Validated temporal input contract preserving strict chronological ordering."""

    input_kind: str
    observation_count: int = Field(ge=0)
    sequence_length: int | None = None
    feature_count: int = Field(default=1, ge=0)
    timestamp_column: str | None = None
    forecast_horizon: int | None = None
    timestamps_present: bool = False
    is_monotone_increasing: bool | None = None
    warnings: list[str] = Field(default_factory=list)


def _infer_image_dims_and_channels(shape: tuple[int, ...]) -> tuple[str, int]:
    if len(shape) == 2:
        return "GRAY", 1
    if len(shape) == 3:
        if shape[2] in (1, 3, 4) and shape[0] not in (1, 3, 4):
            return "HWC", int(shape[2])
        if shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4):
            return "CHW", int(shape[0])
        return "HWC", int(shape[2])
    raise DatasetError(f"Expected 2D or 3D single image shape, got {shape}.")


def _inspect_png_dims(data: bytes) -> tuple[int, int, int] | None:
    """Safely parse PNG IHDR chunk without loading full image or calling Pillow."""
    if len(data) < 26 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    color_type = data[25]
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 3)
    return height, width, channels


def _inspect_bmp_dims(data: bytes) -> tuple[int, int, int] | None:
    if len(data) < 29 or data[:2] != b"BM":
        return None
    width = int.from_bytes(data[18:22], "little", signed=True)
    height = abs(int.from_bytes(data[22:26], "little", signed=True))
    bpp = int.from_bytes(data[28:30], "little")
    channels = max(1, bpp // 8)
    if width <= 0 or height <= 0:
        return None
    return height, width, channels


def inspect_image_file_header(path: Path) -> tuple[tuple[int, int, int] | None, str | None]:
    """Validate an on-disk image file using Pillow if available or safe header checks."""
    if not path.exists():
        return None, "missing_file"
    if not path.is_file():
        return None, "not_a_file"
    ext = path.suffix.lower()
    if ext not in _IMAGE_EXTENSIONS:
        return None, f"unsupported_format:{ext or 'none'}"

    if importlib.util.find_spec("PIL") is not None:
        try:
            pil_img = importlib.import_module("PIL.Image")
            with pil_img.open(path) as img:
                img.verify()
            with pil_img.open(path) as img2:
                w, h = img2.size
                mode = img2.mode
                ch = len(mode) if mode in ("L", "LA", "RGB", "RGBA") else 3
            return (int(h), int(w), int(ch)), None
        except Exception as exc:
            return None, f"corrupted_image:{exc}"

    try:
        header = path.read_bytes()[:64]
    except OSError as exc:
        return None, f"unreadable:{exc}"

    if len(header) == 0:
        return None, "corrupted_image:empty_file"

    if ext == ".png":
        dims = _inspect_png_dims(header)
        return (dims, None) if dims is not None else (None, "corrupted_image:invalid_png_header")
    if ext == ".bmp":
        dims = _inspect_bmp_dims(header)
        return (dims, None) if dims is not None else (None, "corrupted_image:invalid_bmp_header")
    if ext in (".jpg", ".jpeg"):
        if header[:2] == b"\xff\xd8":
            return None, None  # Valid JPEG SOI header; full decode requires Pillow
        return None, "corrupted_image:invalid_jpeg_header"
    return None, None


def load_image_array_from_path(path: Path) -> npt.NDArray[Any]:
    """Load an image file to a read-only NumPy array using optional Pillow."""
    if importlib.util.find_spec("PIL") is None:
        raise MissingDependencyError(
            "vision",
            ["pillow"],
            install_extra="vision",
        )
    pil_img = importlib.import_module("PIL.Image")
    with pil_img.open(path) as img:
        return np.asarray(img)


def normalize_vision_inputs(
    X: Any,
    *,
    load_pixels: bool = False,
) -> tuple[VisionInputContract, Any]:
    """Validate image arrays or file-path batches without mutating caller inputs."""
    if isinstance(X, np.ndarray):
        if X.ndim == 3:
            # Treat single 3D array as ambiguous unless flagged -> wrap as batch of 1 if HWC/CHW
            h_layout, ch = _infer_image_dims_and_channels(X.shape)
            return (
                VisionInputContract(
                    layout=f"N{h_layout}",
                    sample_count=1,
                    image_shapes=[tuple(int(d) for d in X.shape)],
                    channel_counts=[ch],
                    valid_indices=[0],
                    warnings=["Interpreted 3D array as single-image batch of shape (1, ...)."],
                ),
                X[np.newaxis, ...],
            )
        if X.ndim != 4:
            raise DatasetError(
                f"Vision array inputs must be 4D (N, H, W, C) or (N, C, H, W); got {X.shape}."
            )
        sample_layout, ch = _infer_image_dims_and_channels(X.shape[1:])
        n = int(X.shape[0])
        shapes = [tuple(int(d) for d in X.shape[1:])] * n
        channels: list[int | None] = [ch] * n
        return (
            VisionInputContract(
                layout=f"N{sample_layout}",
                sample_count=n,
                image_shapes=shapes,
                channel_counts=channels,
                valid_indices=list(range(n)),
            ),
            X,
        )

    if isinstance(X, Sequence) and not isinstance(X, (str, bytes)):
        items = list(X)
        if not items:
            return VisionInputContract(layout="empty", sample_count=0), []

        if all(isinstance(item, (str, Path)) for item in items):
            paths = [Path(item) for item in items]
            file_shapes: list[tuple[int, ...]] = []
            channels_list: list[int | None] = []
            valid: list[int] = []
            invalid: dict[int, str] = {}
            loaded_arrays: list[npt.NDArray[Any]] = []
            for idx, p in enumerate(paths):
                dims, err = inspect_image_file_header(p)
                if err is not None:
                    invalid[idx] = err
                    file_shapes.append(())
                    channels_list.append(None)
                else:
                    valid.append(idx)
                    file_shapes.append(dims if dims is not None else ())
                    channels_list.append(dims[2] if dims is not None else None)
                    if load_pixels:
                        loaded_arrays.append(load_image_array_from_path(p))
            return (
                VisionInputContract(
                    layout="FILE_PATHS",
                    sample_count=len(items),
                    image_shapes=file_shapes,
                    channel_counts=channels_list,
                    file_paths=[str(p) for p in paths],
                    valid_indices=valid,
                    invalid_items=invalid,
                ),
                loaded_arrays if load_pixels else list(items),
            )

        # List of NumPy arrays (possibly heterogeneous dimensions)
        arr_shapes: list[tuple[int, ...]] = []
        arr_channels: list[int | None] = []
        valid = []
        invalid = {}
        for idx, item in enumerate(items):
            if not isinstance(item, np.ndarray) or item.ndim not in (2, 3):
                invalid[idx] = "invalid_image_array"
                arr_shapes.append(())
                arr_channels.append(None)
            else:
                _, ch = _infer_image_dims_and_channels(item.shape)
                arr_shapes.append(tuple(int(d) for d in item.shape))
                arr_channels.append(ch)
                valid.append(idx)
        return (
            VisionInputContract(
                layout="ARRAY_LIST",
                sample_count=len(items),
                image_shapes=arr_shapes,
                channel_counts=arr_channels,
                valid_indices=valid,
                invalid_items=invalid,
            ),
            items,
        )

    raise DatasetError(
        f"Unsupported computer vision input type '{type(X).__name__}'. "
        "Expected 4D NumPy array or sequence of image arrays/file paths."
    )


def normalize_nlp_inputs(X: Any) -> tuple[NLPInputContract, Any]:
    """Validate raw text sequences, tokenized lists, or encoded dicts non-destructively."""
    if isinstance(X, Mapping):
        if not X:
            raise DatasetError("Encoded NLP mapping input must not be empty.")
        lengths = {k: len(v) for k, v in X.items()}
        if len(set(lengths.values())) != 1:
            raise DatasetError(f"Encoded NLP mapping values have mismatched lengths: {lengths}.")
        n = next(iter(lengths.values()))
        return (
            NLPInputContract(
                input_kind="encoded_mapping",
                sample_count=int(n),
            ),
            dict(X),
        )

    if isinstance(X, np.ndarray):
        if X.ndim == 1:
            items: list[Any] = X.tolist()
        elif X.ndim == 2 and np.issubdtype(X.dtype, np.integer):
            return (
                NLPInputContract(input_kind="tokenized", sample_count=int(X.shape[0])),
                X,
            )
        else:
            raise DatasetError(f"Unsupported NLP NumPy array shape {X.shape} and dtype {X.dtype}.")
    elif isinstance(X, Sequence) and not isinstance(X, (str, bytes)):
        items = list(X)
    else:
        cls_name = type(X).__name__
        if cls_name == "Series":
            items = list(X.tolist())
        else:
            raise DatasetError(
                f"Unsupported NLP input type '{cls_name}'. Expected text sequence or encoded dict."
            )

    if items and all(isinstance(it, (list, tuple, np.ndarray)) for it in items):
        return (
            NLPInputContract(input_kind="tokenized", sample_count=len(items)),
            items,
        )

    empty_idx: list[int] = []
    unexpected_idx: list[int] = []
    enc_err_idx: list[int] = []
    for idx, item in enumerate(items):
        if item is None or (isinstance(item, float) and np.isnan(item)):
            empty_idx.append(idx)
        elif isinstance(item, bytes):
            try:
                item.decode("utf-8")
            except UnicodeDecodeError:
                enc_err_idx.append(idx)
        elif not isinstance(item, str):
            unexpected_idx.append(idx)
        else:
            if not item.strip():
                empty_idx.append(idx)
            elif "\ufffd" in item:
                enc_err_idx.append(idx)

    return (
        NLPInputContract(
            input_kind="raw_text",
            sample_count=len(items),
            unexpected_type_indices=unexpected_idx,
            empty_indices=empty_idx,
            encoding_error_indices=enc_err_idx,
        ),
        items,
    )


def _coerce_timestamp_epoch(raw: Any) -> float | None:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) if np.isfinite(float(raw)) else None
    if isinstance(raw, datetime):
        return float(raw.timestamp())
    if hasattr(raw, "timestamp") and callable(raw.timestamp):
        try:
            return float(raw.timestamp())
        except Exception:
            return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        try:
            return float(datetime.fromisoformat(cleaned.replace("Z", "+00:00")).timestamp())
        except ValueError:
            return None
    return None


def normalize_timeseries_inputs(
    X: Any,
    *,
    timestamp_column: str | None = None,
    timestamps: Sequence[Any] | None = None,
    forecast_horizon: int | None = None,
) -> tuple[TimeSeriesInputContract, Any, list[Any] | None]:
    """Normalize ordered sequences or timestamped DataFrames while preserving temporal order."""
    resolved_ts: list[Any] | None = list(timestamps) if timestamps is not None else None
    warnings: list[str] = []
    cls = type(X)

    if cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas"):
        n_obs = len(X)
        if timestamp_column is not None:
            if timestamp_column not in X.columns:
                raise DatasetError(
                    f"Timestamp column '{timestamp_column}' not found in DataFrame."
                )
            resolved_ts = X[timestamp_column].tolist()
            feat_cols = [c for c in X.columns if c != timestamp_column]
            feature_count = len(feat_cols)
        else:
            feature_count = len(X.columns)
        kind = "dataframe"
        seq_len = None
    else:
        arr = np.asarray(X)
        if arr.ndim == 0:
            raise DatasetError("Time series input cannot be a 0D scalar.")
        n_obs = int(arr.shape[0])
        if arr.ndim == 1:
            kind = "univariate_array"
            seq_len = None
            feature_count = 1
        elif arr.ndim == 2:
            kind = "multivariate_array"
            seq_len = None
            feature_count = int(arr.shape[1])
        elif arr.ndim == 3:
            kind = "sequence_windows"
            seq_len = int(arr.shape[1])
            feature_count = int(arr.shape[2])
        else:
            raise DatasetError(f"Unsupported time series array rank {arr.ndim} (expected 1-3D).")

    is_mono: bool | None = None
    if resolved_ts is not None:
        if len(resolved_ts) != n_obs:
            raise DatasetError(
                f"Timestamp length ({len(resolved_ts)}) does not match observation count ({n_obs})."
            )
        parsed = [_coerce_timestamp_epoch(t) for t in resolved_ts]
        valid_ts = [p for p in parsed if p is not None]
        if len(valid_ts) >= 2:
            is_mono = all(valid_ts[i] >= valid_ts[i - 1] for i in range(1, len(valid_ts)))
            if not is_mono:
                warnings.append("Timestamps are NOT monotonically increasing (out-of-order rows).")

    return (
        TimeSeriesInputContract(
            input_kind=kind,
            observation_count=n_obs,
            sequence_length=seq_len,
            feature_count=feature_count,
            timestamp_column=timestamp_column,
            forecast_horizon=forecast_horizon,
            timestamps_present=resolved_ts is not None,
            is_monotone_increasing=is_mono,
            warnings=warnings,
        ),
        X,
        resolved_ts,
    )


def adapt_domain_inputs(
    X: Any,
    *,
    domain: ModelDomain | str | None = None,
    task_type: TaskType | None = None,
    timestamp_column: str | None = None,
    timestamps: Sequence[Any] | None = None,
    forecast_horizon: int | None = None,
) -> tuple[ModelDomain, Any, Any]:
    """Resolve natural structured input contract for the requested domain or task."""
    resolved_domain = (
        normalize_model_domain(domain)
        if domain is not None
        else (infer_domain_from_task(task_type) if task_type is not None else ModelDomain.TABULAR)
    )
    if resolved_domain == ModelDomain.VISION:
        contract, adapted = normalize_vision_inputs(X)
        return resolved_domain, contract, adapted
    if resolved_domain == ModelDomain.NLP:
        contract_nlp, adapted_nlp = normalize_nlp_inputs(X)
        return resolved_domain, contract_nlp, adapted_nlp
    if resolved_domain == ModelDomain.TIME_SERIES:
        contract_ts, adapted_ts, _ = normalize_timeseries_inputs(
            X,
            timestamp_column=timestamp_column,
            timestamps=timestamps,
            forecast_horizon=forecast_horizon,
        )
        return resolved_domain, contract_ts, adapted_ts
    raise ValidationError(
        f"Domain '{resolved_domain.value}' uses standard tabular input adapters."
    )


__all__ = [
    "DetectionAnnotation",
    "NLPInputContract",
    "TimeSeriesInputContract",
    "VisionInputContract",
    "adapt_domain_inputs",
    "inspect_image_file_header",
    "load_image_array_from_path",
    "normalize_nlp_inputs",
    "normalize_timeseries_inputs",
    "normalize_vision_inputs",
]
