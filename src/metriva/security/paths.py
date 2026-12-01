"""Workspace-scoped filesystem path validation, traversal guards, and upload checks."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

from metriva.core.exceptions import SecurityError

ALLOWED_MODEL_EXTENSIONS: frozenset[str] = frozenset(
    {".onnx", ".joblib", ".pkl", ".pickle", ".pt", ".pth", ".h5", ".keras", ".json", ".ubj", ".txt"}
)
ALLOWED_DATASET_EXTENSIONS: frozenset[str] = frozenset(
    {".csv", ".json", ".parquet", ".npz", ".npy"}
)
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def normalize_approved_roots(roots: Sequence[str | os.PathLike[str]]) -> tuple[Path, ...]:
    """Canonicalize approved workspace directory roots, rejecting invalid entries."""
    resolved: list[Path] = []
    for raw in roots:
        raw_str = os.fspath(raw)
        if "\x00" in raw_str or not str(raw_str).strip():
            raise SecurityError("Approved workspace root contains invalid characters.")
        p = Path(raw_str).expanduser().resolve()
        if p not in resolved:
            resolved.append(p)
    return tuple(resolved)


def validate_scoped_path(
    candidate: str | os.PathLike[str],
    *,
    approved_roots: Sequence[str | os.PathLike[str]],
    must_exist: bool = True,
    expect_file: bool | None = None,
    field_name: str = "path",
) -> Path:
    """Validate that a candidate path stays strictly within approved directory roots."""
    if not approved_roots:
        raise SecurityError(
            f"No approved directories configured; refusing filesystem access for '{field_name}'.",
            context={"field": field_name},
        )

    raw_str = os.fspath(candidate) if isinstance(candidate, os.PathLike) else candidate
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise SecurityError(
            f"Field '{field_name}' must be a non-empty path.",
            context={"field": field_name},
        )
    if "\x00" in raw_str:
        raise SecurityError(
            f"Path '{field_name}' contains a null byte.",
            context={"field": field_name},
        )

    raw_path = Path(raw_str).expanduser()
    if ".." in raw_path.parts:
        raise SecurityError(
            f"Path traversal ('..') is forbidden for '{field_name}'.",
            context={"field": field_name, "path": raw_str},
        )

    normalized_roots = normalize_approved_roots(approved_roots)
    if not raw_path.is_absolute():
        candidate_resolved = (normalized_roots[0] / raw_path).resolve()
    else:
        candidate_resolved = raw_path.resolve()

    inside_approved = any(
        candidate_resolved == root or candidate_resolved.is_relative_to(root)
        for root in normalized_roots
    )
    if not inside_approved:
        raise SecurityError(
            f"Access denied: '{field_name}' resolves outside approved workspace directories.",
            context={
                "field": field_name,
                "resolved_path": str(candidate_resolved),
                "approved_root_count": len(normalized_roots),
            },
        )

    if must_exist and not candidate_resolved.exists():
        raise SecurityError(
            f"Scoped path for '{field_name}' does not exist.",
            context={"field": field_name, "resolved_path": str(candidate_resolved)},
        )
    if expect_file is True and candidate_resolved.exists() and not candidate_resolved.is_file():
        raise SecurityError(
            f"Scoped path for '{field_name}' must be a regular file.",
            context={"field": field_name},
        )
    if expect_file is False and candidate_resolved.exists() and not candidate_resolved.is_dir():
        raise SecurityError(
            f"Scoped path for '{field_name}' must be a directory.",
            context={"field": field_name},
        )

    return candidate_resolved


def validate_upload_filename(
    filename: str,
    *,
    allowed_extensions: frozenset[str] | None = None,
) -> str:
    """Sanitize an uploaded filename, rejecting path separators and disallowed extensions."""
    if not isinstance(filename, str) or not filename.strip():
        raise SecurityError("Uploaded filename must not be empty.")
    if "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename:
        raise SecurityError(
            "Uploaded filename contains disallowed path characters.",
            context={"filename": filename},
        )
    base = Path(filename).name.strip()
    if not base or base in {".", ".."}:
        raise SecurityError("Invalid uploaded filename.")
    suffix = Path(base).suffix.lower()
    if allowed_extensions is not None and suffix not in allowed_extensions:
        raise SecurityError(
            f"Uploaded file extension '{suffix or '<none>'}' is not permitted.",
            context={"extension": suffix, "allowed": sorted(allowed_extensions)},
        )
    sanitized = _SAFE_FILENAME_RE.sub("_", base)
    return sanitized


def validate_upload_size(size_bytes: int, *, max_bytes: int) -> None:
    """Enforce maximum allowed upload size."""
    if size_bytes < 0:
        raise SecurityError("Upload byte size must be non-negative.")
    if size_bytes > max_bytes:
        raise SecurityError(
            f"Upload size ({size_bytes} bytes) exceeds configured limit ({max_bytes} bytes).",
            context={"size_bytes": size_bytes, "max_bytes": max_bytes},
        )


__all__ = [
    "ALLOWED_DATASET_EXTENSIONS",
    "ALLOWED_MODEL_EXTENSIONS",
    "normalize_approved_roots",
    "validate_scoped_path",
    "validate_upload_filename",
    "validate_upload_size",
]
