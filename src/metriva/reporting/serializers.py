"""Safe JSON, JS-script embedding, redaction, and path security controls for reports."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from metriva.core.exceptions import ReportingError, SecurityError
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_path

_SECRET_KEY_RE = re.compile(
    r"(^|_)(api_?key|secret|password|passwd|credential|private_?key|"
    r"access_?token|refresh_?token|auth_?token|bearer|connection_?string|"
    r"client_?secret|encryption_?key|dsn)$",
    re.IGNORECASE,
)

_SENSITIVE_DATASET_KEYS: frozenset[str] = frozenset(
    {
        "raw_records",
        "raw_samples",
        "dataset_rows",
        "original_dataset",
        "X_raw",
        "X_test",
        "X_train",
    }
)

_SAFE_HISTORY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_INLINE_SECRET_RE = re.compile(
    r"(bearer\s+[A-Za-z0-9._\-]{8,}|sk-[A-Za-z0-9]{12,})",
    re.IGNORECASE,
)


def payload_to_dict(result: Any, *, exclude_none: bool = False) -> dict[str, Any]:
    """Convert any MetrivaAI contract or mapping into a strictly finite JSON dict."""
    try:
        if isinstance(result, MetrivaDomainModel):
            payload = result.model_dump(mode="json", exclude_none=exclude_none)
        elif hasattr(result, "model_dump") and callable(result.model_dump):
            payload = dict(result.model_dump(mode="json", exclude_none=exclude_none))
        elif isinstance(result, dict):
            payload = dict(result)
        else:
            raise ReportingError(
                f"Cannot serialize object of type '{type(result).__name__}' to dictionary.",
                context={"type": type(result).__name__},
            )
        json.dumps(payload, allow_nan=False)
        return payload
    except ReportingError:
        raise
    except Exception as exc:
        raise ReportingError(
            f"Report payload serialization failed: {exc}",
            cause=exc,
        ) from exc


def payload_to_json(
    result: Any,
    *,
    indent: int | None = 2,
    exclude_none: bool = False,
) -> str:
    """Serialize any MetrivaAI report or dictionary into strict RFC JSON (no NaN/Infinity)."""
    data = payload_to_dict(result, exclude_none=exclude_none)
    return json.dumps(data, indent=indent, allow_nan=False)


def redact_sensitive_data(value: Any, *, strip_dataset_rows: bool = True) -> Any:
    """Recursively redact secret keys, bearer tokens, and raw record dumps cleanly."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _SECRET_KEY_RE.search(key_str) is not None:
                cleaned[key_str] = "[REDACTED]"
            elif strip_dataset_rows and key_str in _SENSITIVE_DATASET_KEYS:
                cleaned[key_str] = "[OMITTED_RAW_DATA]"
            else:
                cleaned[key_str] = redact_sensitive_data(
                    item,
                    strip_dataset_rows=strip_dataset_rows,
                )
        return cleaned
    if isinstance(value, list):
        return [
            redact_sensitive_data(item, strip_dataset_rows=strip_dataset_rows) for item in value
        ]
    if isinstance(value, str):
        return _INLINE_SECRET_RE.sub("[REDACTED_SECRET]", value)
    return value


def safe_json_for_html_script(value: Any, *, indent: int | None = None) -> str:
    """Serialize JSON cleanly for embedding inside `<script type='application/json'>` tags.

    Escapes `<`, `>`, `&`, and Unicode line separators so attacker-controlled feature names,
    warnings, or model names can never terminate the enclosing `<script>` tag or execute JS.
    """
    raw = json.dumps(value, indent=indent, allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def validate_safe_output_path(
    output_path: str | os.PathLike[str],
    *,
    allowed_root: str | os.PathLike[str] | None = None,
    field_name: str = "output_path",
) -> Path:
    """Validate output path against parent traversal (`..`) and root escape attacks."""
    normalized = validate_path(output_path, field_name=field_name)
    raw_str = os.fspath(output_path)
    # Inspect raw segments cleanly across POSIX `/` and Windows `\` separators.
    raw_segments = [seg for seg in re.split(r"[\\/]+", raw_str.strip()) if seg]
    if ".." in raw_segments or ".." in normalized.parts:
        raise SecurityError(
            f"Unsafe parent directory traversal ('..') detected in {field_name}: '{raw_str}'.",
            context={"field": field_name, "path": str(normalized)},
        )

    if allowed_root is not None:
        root_norm = validate_path(allowed_root, field_name="allowed_output_root").resolve()
        resolved_target = normalized.resolve()
        if resolved_target != root_norm and not resolved_target.is_relative_to(root_norm):
            raise SecurityError(
                f"Output path '{resolved_target}' escapes allowed root directory '{root_norm}'.",
                context={
                    "field": field_name,
                    "path": str(resolved_target),
                    "allowed_root": str(root_norm),
                },
            )
    return normalized


def validate_safe_history_id(history_id: str) -> str:
    """Ensure audit history identifiers are safe filename tokens with zero traversal."""
    cleaned = str(history_id).strip()
    if not _SAFE_HISTORY_ID_RE.match(cleaned) or ".." in cleaned:
        raise SecurityError(
            f"Invalid audit history identifier {history_id!r}.",
            context={"history_id": str(history_id)},
        )
    return cleaned


def load_report_payload(input_path: str | Path) -> dict[str, Any]:
    """Safely load and validate a UTF-8 JSON report payload from disk."""
    path = validate_path(input_path, field_name="input_path")
    raw_segments = [seg for seg in re.split(r"[\\/]+", os.fspath(input_path).strip()) if seg]
    if ".." in raw_segments or ".." in path.parts:
        raise SecurityError(
            f"Unsafe parent directory traversal ('..') detected in input_path: '{input_path}'.",
            context={"field": "input_path", "path": str(path)},
        )
    if not path.is_file():
        raise ReportingError(
            f"Report input file does not exist: '{path}'.",
            context={"path": str(path)},
        )
    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ReportingError(
            f"Report file '{path}' is not valid UTF-8 text: {exc}",
            context={"path": str(path)},
            cause=exc,
        ) from exc
    except OSError as exc:
        raise ReportingError(
            f"Cannot read report file '{path}': {exc}",
            context={"path": str(path)},
            cause=exc,
        ) from exc

    try:
        loaded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ReportingError(
            f"Report file '{path}' contains malformed JSON: {exc}",
            context={"path": str(path)},
            cause=exc,
        ) from exc

    if not isinstance(loaded, dict):
        raise ReportingError(
            f"Report JSON in '{path}' must be a top-level object/dictionary.",
            context={"path": str(path), "loaded_type": type(loaded).__name__},
        )
    return payload_to_dict(loaded)


__all__ = [
    "load_report_payload",
    "payload_to_dict",
    "payload_to_json",
    "redact_sensitive_data",
    "safe_json_for_html_script",
    "validate_safe_history_id",
    "validate_safe_output_path",
]
