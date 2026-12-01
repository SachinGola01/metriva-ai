"""Configuration schemas and format/theme enums for MetrivaAI Phase 12 reporting."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field

from metriva.core.models import MetrivaDomainModel


class ReportExportFormat(str, Enum):
    """Supported report output formats across CLI, Python SDK, and ReportingEngine."""

    HUMAN = "human"
    JSON = "json"
    HTML = "html"
    PDF = "pdf"
    CSV = "csv"


class ReportTheme(str, Enum):
    """Supported visual themes for interactive HTML dashboards."""

    LIGHT = "light"
    DARK = "dark"
    AUTO = "auto"


class HistoryConfig(MetrivaDomainModel):
    """Local-first audit history storage configuration."""

    enabled: bool = True
    history_dir: Path = Field(default=Path(".metriva/history"))
    max_entries: int = Field(default=500, ge=1, le=50000)
    store_full_payload: bool = True
    include_dataset_samples: bool = False


class DashboardConfig(MetrivaDomainModel):
    """Interactive HTML dashboard rendering and viewing behavior."""

    default_theme: ReportTheme = ReportTheme.LIGHT
    open_browser: bool = False
    auto_save_html: bool = False
    max_recommendations_preview: int = Field(default=50, ge=1, le=500)


class ReportConfig(MetrivaDomainModel):
    """Top-level configuration for structured report building, security, and exports."""

    title: str | None = None
    include_raw_json_appendix: bool = True
    redact_sensitive_metadata: bool = True
    allowed_output_root: Path | None = None
    theme: ReportTheme = ReportTheme.LIGHT
    max_table_rows: int = Field(default=100, ge=1, le=5000)
    csv_table: str | None = None
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    history: HistoryConfig = Field(default_factory=HistoryConfig)


def normalize_report_format(value: ReportExportFormat | str) -> ReportExportFormat:
    """Normalize and validate a requested report export format."""
    from metriva.core.exceptions import ReportingError

    if isinstance(value, ReportExportFormat):
        return value
    cleaned = str(value).strip().lower()
    try:
        return ReportExportFormat(cleaned)
    except ValueError as exc:
        valid = ", ".join(item.value for item in ReportExportFormat)
        raise ReportingError(
            f"Unsupported report format {value!r}. Supported formats: {valid}.",
            context={"format": str(value)},
            cause=exc,
        ) from exc


__all__ = [
    "DashboardConfig",
    "HistoryConfig",
    "ReportConfig",
    "ReportExportFormat",
    "ReportTheme",
    "normalize_report_format",
]
