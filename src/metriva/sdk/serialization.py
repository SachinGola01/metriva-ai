"""Strict JSON and dictionary serialization utilities for the MetrivaAI SDK."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_path
from metriva.sdk.exceptions import SerializationError


def to_dict(result: Any, *, exclude_none: bool = False) -> dict[str, Any]:
    """Convert any MetrivaAI result contract or mapping into a JSON-safe dictionary."""
    try:
        if isinstance(result, MetrivaDomainModel):
            payload = result.model_dump(mode="json", exclude_none=exclude_none)
        elif hasattr(result, "model_dump") and callable(result.model_dump):
            payload = dict(result.model_dump(mode="json", exclude_none=exclude_none))
        elif isinstance(result, dict):
            payload = dict(result)
        else:
            raise SerializationError(
                f"Cannot serialize object of type '{type(result).__name__}' to dictionary.",
                context={"type": type(result).__name__},
            )
        # Validate strict RFC JSON safety (rejects NaN / Infinity anywhere in payload)
        json.dumps(payload, allow_nan=False)
        return payload
    except SerializationError:
        raise
    except Exception as exc:
        raise SerializationError(
            f"Result dictionary serialization failed: {exc}",
            cause=exc,
        ) from exc


def to_json(
    result: Any,
    *,
    indent: int | None = 2,
    exclude_none: bool = False,
) -> str:
    """Serialize any MetrivaAI result contract into strict JSON (rejecting NaN/Infinity)."""
    try:
        payload = to_dict(result, exclude_none=exclude_none)
        return json.dumps(payload, indent=indent, allow_nan=False, sort_keys=False)
    except SerializationError:
        raise
    except Exception as exc:
        raise SerializationError(
            f"Result JSON serialization failed: {exc}",
            cause=exc,
        ) from exc


def save_json(
    result: Any,
    output_path: str | Path,
    *,
    indent: int | None = 2,
    exclude_none: bool = False,
) -> Path:
    """Persist a serialized SDK result locally as UTF-8 JSON without uploading anything."""
    try:
        target = validate_path(output_path, field_name="output_path")
        json_text = to_json(result, indent=indent, exclude_none=exclude_none)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json_text, encoding="utf-8")
        return target
    except SerializationError:
        raise
    except Exception as exc:
        raise SerializationError(
            f"Failed to write serialized JSON to '{output_path}': {exc}",
            cause=exc,
        ) from exc


__all__ = [
    "save_json",
    "to_dict",
    "to_json",
]
