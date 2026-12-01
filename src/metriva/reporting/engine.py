"""Unified ReportingEngine orchestrating structured reports, dashboards, exports, and history."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from metriva.reporting.builder import ReportBuilder
from metriva.reporting.config import HistoryConfig, ReportConfig, ReportExportFormat
from metriva.reporting.dashboard import ReportDashboard
from metriva.reporting.exporters import export_csv_tables, export_report
from metriva.reporting.history import LocalAuditHistoryStore
from metriva.reporting.schemas import (
    AuditHistoryComparison,
    AuditHistoryEntry,
    StructuredAuditReport,
    StructuredComparisonReport,
)
from metriva.reporting.serializers import load_report_payload


class ReportingEngine:
    """Shared local-first Reporting & Dashboard Engine across SDK, CLI, and Web."""

    def __init__(
        self,
        *,
        builder: ReportBuilder | None = None,
        default_config: ReportConfig | None = None,
    ) -> None:
        self.builder = builder or ReportBuilder()
        self.default_config = default_config or ReportConfig()

    def build(
        self,
        payload: Any = None,
        *,
        config: ReportConfig | None = None,
        **kwargs: Any,
    ) -> StructuredAuditReport | StructuredComparisonReport:
        """Build a structured report from existing MetrivaAI outputs without re-auditing."""
        return self.builder.build(payload, config=config or self.default_config, **kwargs)

    def show(
        self,
        payload: Any,
        *,
        output_path: str | Path | None = None,
        overwrite: bool = False,
        open_browser: bool | None = None,
        config: ReportConfig | None = None,
    ) -> ReportDashboard:
        """Render an interactive offline ReportDashboard from an audit or comparison result."""
        return ReportDashboard.from_payload(
            payload,
            config=config or self.default_config,
            output_path=output_path,
            overwrite=overwrite,
            open_browser=open_browser,
            builder=self.builder,
        )

    def export(
        self,
        payload: Any,
        output_path: str | Path | None = None,
        *,
        format: ReportExportFormat | str = ReportExportFormat.HTML,
        overwrite: bool = False,
        title: str | None = None,
        structured_json: bool = False,
        csv_table: str | None = None,
        config: ReportConfig | None = None,
    ) -> tuple[str, Path | None]:
        """Export a report in HTML, PDF, JSON, CSV, or human format cleanly."""
        return export_report(
            payload,
            output_format=format,
            output_path=output_path,
            overwrite=overwrite,
            title=title,
            config=config or self.default_config,
            structured_json=structured_json,
            csv_table=csv_table,
        )

    def export_csv_suite(
        self,
        payload: Any,
        output_dir: str | Path,
        *,
        overwrite: bool = False,
        config: ReportConfig | None = None,
    ) -> dict[str, Path]:
        """Export all available CSV tables as separate files under `output_dir`."""
        return export_csv_tables(
            payload,
            output_dir,
            overwrite=overwrite,
            config=config or self.default_config,
        )

    def load(
        self,
        input_path: str | Path,
    ) -> StructuredAuditReport | StructuredComparisonReport:
        """Safely load a saved JSON payload from disk and normalize it cleanly."""
        raw = load_report_payload(input_path)
        return self.builder.build(raw)

    def get_history_store(
        self,
        history_dir: str | Path | None = None,
        *,
        config: HistoryConfig | None = None,
    ) -> LocalAuditHistoryStore:
        """Create a local audit history store anchored at configured directory."""
        hcfg = config or self.default_config.history
        return LocalAuditHistoryStore(history_dir, config=hcfg, builder=self.builder)

    def save_history(
        self,
        payload: Any,
        *,
        history_dir: str | Path | None = None,
        history_id: str | None = None,
    ) -> AuditHistoryEntry:
        """Save report metadata & structured payload to local audit history."""
        return self.get_history_store(history_dir).save(
            payload,
            history_id=history_id,
            report_config=self.default_config,
        )

    def list_history(
        self,
        *,
        history_dir: str | Path | None = None,
        model_name: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        report_kind: str | None = None,
        limit: int | None = None,
    ) -> tuple[list[AuditHistoryEntry], list[str]]:
        """List stored historical audit entries with optional filters."""
        return self.get_history_store(history_dir).list_entries(
            model_name=model_name,
            since=since,
            until=until,
            report_kind=report_kind,
            limit=limit,
        )

    def load_history(
        self,
        history_id: str,
        *,
        history_dir: str | Path | None = None,
    ) -> tuple[AuditHistoryEntry, StructuredAuditReport | StructuredComparisonReport]:
        """Load a saved report from local audit history by ID."""
        return self.get_history_store(history_dir).load(history_id)

    def compare_history(
        self,
        baseline_id: str,
        current_id: str,
        *,
        history_dir: str | Path | None = None,
    ) -> AuditHistoryComparison:
        """Compare two locally saved historical audit reports."""
        return self.get_history_store(history_dir).compare(baseline_id, current_id)


__all__ = ["ReportingEngine"]
