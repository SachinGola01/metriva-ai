"""Professional reporting, interactive dashboard, exports, and audit history for MetrivaAI."""

from __future__ import annotations

from metriva.reporting.builder import ReportBuilder
from metriva.reporting.config import (
    DashboardConfig,
    HistoryConfig,
    ReportConfig,
    ReportExportFormat,
    ReportTheme,
    normalize_report_format,
)
from metriva.reporting.dashboard import ReportDashboard
from metriva.reporting.engine import ReportingEngine
from metriva.reporting.exceptions import ReportingError
from metriva.reporting.exporters import (
    CSV_TABLE_COLUMNS,
    export_csv_tables,
    export_report,
    export_structured_json,
    extract_csv_tables,
    is_pdf_exporter_available,
    load_report_payload,
    load_structured_report,
    render_csv_report,
    render_html_report,
    render_human_report,
    render_json_report,
    render_pdf_bytes,
)
from metriva.reporting.history import LocalAuditHistoryStore
from metriva.reporting.schemas import (
    REPORT_SCHEMA_VERSION,
    AuditHistoryComparison,
    AuditHistoryEntry,
    ChartSpec,
    ExecutiveSummaryBlock,
    HistoricalMetricDelta,
    ReportMetadata,
    StructuredAuditReport,
    StructuredComparisonReport,
    VisualizationStatus,
)
from metriva.reporting.serializers import (
    redact_sensitive_data,
    safe_json_for_html_script,
    validate_safe_history_id,
    validate_safe_output_path,
)

__all__ = [
    "CSV_TABLE_COLUMNS",
    "REPORT_SCHEMA_VERSION",
    "AuditHistoryComparison",
    "AuditHistoryEntry",
    "ChartSpec",
    "DashboardConfig",
    "ExecutiveSummaryBlock",
    "HistoricalMetricDelta",
    "HistoryConfig",
    "LocalAuditHistoryStore",
    "ReportBuilder",
    "ReportConfig",
    "ReportDashboard",
    "ReportExportFormat",
    "ReportMetadata",
    "ReportTheme",
    "ReportingEngine",
    "ReportingError",
    "StructuredAuditReport",
    "StructuredComparisonReport",
    "VisualizationStatus",
    "export_csv_tables",
    "export_report",
    "export_structured_json",
    "extract_csv_tables",
    "is_pdf_exporter_available",
    "load_report_payload",
    "load_structured_report",
    "normalize_report_format",
    "redact_sensitive_data",
    "render_csv_report",
    "render_html_report",
    "render_human_report",
    "render_json_report",
    "render_pdf_bytes",
    "safe_json_for_html_script",
    "validate_safe_history_id",
    "validate_safe_output_path",
]
