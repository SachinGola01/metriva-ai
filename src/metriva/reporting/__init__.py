"""Audit and experiment reporting module for MetrivaAI.

Provides structured, reproducible rendering and export in human-readable text,
strict JSON (zero NaN/Infinity), and self-contained HTML5 formats.
"""

from __future__ import annotations

from metriva.reporting.exceptions import ReportingError
from metriva.reporting.exporters import (
    ReportExportFormat,
    export_report,
    load_report_payload,
    normalize_report_format,
    render_html_report,
    render_human_report,
    render_json_report,
)

__all__ = [
    "ReportExportFormat",
    "ReportingError",
    "export_report",
    "load_report_payload",
    "normalize_report_format",
    "render_html_report",
    "render_human_report",
    "render_json_report",
]
