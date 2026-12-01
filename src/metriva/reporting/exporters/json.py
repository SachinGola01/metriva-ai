"""Canonical schema-versioned strict JSON report exporter and loader."""

from __future__ import annotations

import json
from typing import Any

from metriva.reporting.builder import ReportBuilder
from metriva.reporting.config import ReportConfig
from metriva.reporting.schemas import (
    REPORT_SCHEMA_VERSION,
    StructuredAuditReport,
    StructuredComparisonReport,
)
from metriva.reporting.serializers import (
    load_report_payload,
    payload_to_dict,
    payload_to_json,
    redact_sensitive_data,
)


def render_json_report(
    payload: Any,
    *,
    indent: int | None = 2,
    structured: bool = False,
    config: ReportConfig | None = None,
) -> str:
    """Render any MetrivaAI payload or structured report into strict finite JSON."""
    cfg = config or ReportConfig()
    if structured:
        target = ReportBuilder().build(payload, config=cfg)
        return payload_to_json(target, indent=indent)

    raw_dict = payload_to_dict(payload)
    if cfg.redact_sensitive_metadata:
        raw_dict = redact_sensitive_data(raw_dict)
    # Preserve raw JSON payload keys cleanly unless structured=True is requested
    return json.dumps(raw_dict, indent=indent, allow_nan=False)


def export_structured_json(
    payload: Any,
    *,
    indent: int | None = 2,
    config: ReportConfig | None = None,
) -> str:
    """Render a canonical schema-versioned StructuredAuditReport or StructuredComparisonReport."""
    built = ReportBuilder().build(payload, config=config)
    return payload_to_json(built, indent=indent)


def load_structured_report(
    input_path: str,
    *,
    builder: ReportBuilder | None = None,
) -> StructuredAuditReport | StructuredComparisonReport:
    """Safely load a JSON file and convert/validate it into a Phase 12 structured report."""
    loaded = load_report_payload(input_path)
    return (builder or ReportBuilder()).build(loaded)


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "export_structured_json",
    "load_structured_report",
    "render_json_report",
]
