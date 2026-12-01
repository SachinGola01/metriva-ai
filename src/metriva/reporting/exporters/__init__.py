"""Unified Phase 12 reporting exporters (HTML, PDF, JSON, CSV, Human) + safe file IO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from metriva.core.exceptions import ReportingError
from metriva.reporting.config import ReportConfig, ReportExportFormat, normalize_report_format
from metriva.reporting.exporters.csv import (
    CSV_TABLE_COLUMNS,
    export_csv_tables,
    extract_csv_tables,
    render_csv_report,
)
from metriva.reporting.exporters.html import render_html_report
from metriva.reporting.exporters.human import format_human_from_dict, render_human_report
from metriva.reporting.exporters.json import (
    REPORT_SCHEMA_VERSION,
    export_structured_json,
    load_structured_report,
    render_json_report,
)
from metriva.reporting.exporters.pdf import is_pdf_exporter_available, render_pdf_bytes
from metriva.reporting.serializers import load_report_payload, validate_safe_output_path


def export_report(
    payload: Any,
    *,
    output_format: ReportExportFormat | str = ReportExportFormat.HUMAN,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    title: str | None = None,
    config: ReportConfig | None = None,
    structured_json: bool = False,
    csv_table: str | None = None,
) -> tuple[str, Path | None]:
    """Render and optionally persist a MetrivaAI report across human, JSON, HTML, PDF, or CSV."""
    fmt = normalize_report_format(output_format)
    cfg = config or ReportConfig()
    if title is not None:
        cfg = cfg.model_copy(update={"title": title})

    pdf_bytes: bytes | None = None
    if fmt == ReportExportFormat.JSON:
        rendered = render_json_report(payload, structured=structured_json, config=cfg)
    elif fmt == ReportExportFormat.HTML:
        rendered = render_html_report(payload, title=title, config=cfg)
    elif fmt == ReportExportFormat.CSV:
        rendered = render_csv_report(payload, table=csv_table, config=cfg)
    elif fmt == ReportExportFormat.PDF:
        pdf_bytes = render_pdf_bytes(payload, title=title, config=cfg)
        rendered = f"[PDF binary payload: {len(pdf_bytes)} bytes]"
    else:
        rendered = render_human_report(payload)

    written_path: Path | None = None
    if output_path is not None:
        target = validate_safe_output_path(
            output_path,
            allowed_root=cfg.allowed_output_root,
            field_name="output_path",
        )
        if target.exists() and not overwrite:
            raise ReportingError(
                f"Output file '{target}' already exists. Pass `--overwrite` to replace it.",
                context={"path": str(target)},
            )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if pdf_bytes is not None:
                target.write_bytes(pdf_bytes)
                rendered = f"PDF report saved to: {target} ({len(pdf_bytes)} bytes)"
            else:
                target.write_text(rendered, encoding="utf-8")
            written_path = target
        except OSError as exc:
            raise ReportingError(
                f"Failed to write report to '{target}': {exc}",
                context={"path": str(target)},
                cause=exc,
            ) from exc

    return rendered, written_path


__all__ = [
    "CSV_TABLE_COLUMNS",
    "REPORT_SCHEMA_VERSION",
    "ReportExportFormat",
    "export_csv_tables",
    "export_report",
    "export_structured_json",
    "extract_csv_tables",
    "format_human_from_dict",
    "is_pdf_exporter_available",
    "load_report_payload",
    "load_structured_report",
    "normalize_report_format",
    "render_csv_report",
    "render_html_report",
    "render_human_report",
    "render_json_report",
    "render_pdf_bytes",
]
