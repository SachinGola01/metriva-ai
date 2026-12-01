"""Interactive local dashboard object returned by `report.show()` and `ReportingEngine.show()`."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Any

from metriva.core.exceptions import ReportingError
from metriva.reporting.builder import ReportBuilder
from metriva.reporting.config import ReportConfig
from metriva.reporting.exporters.html import render_html_report
from metriva.reporting.schemas import StructuredAuditReport, StructuredComparisonReport
from metriva.reporting.serializers import validate_safe_output_path


class ReportDashboard:
    """Offline interactive browser dashboard handle for a structured MetrivaAI report."""

    def __init__(
        self,
        *,
        structured_report: StructuredAuditReport | StructuredComparisonReport,
        html_content: str,
        output_path: Path | None = None,
        opened_in_browser: bool = False,
        warnings: list[str] | None = None,
    ) -> None:
        self.structured_report = structured_report
        self.html = html_content
        self.output_path = output_path
        self.opened_in_browser = opened_in_browser
        self.warnings = list(warnings or [])

    @classmethod
    def from_payload(
        cls,
        payload: Any,
        *,
        config: ReportConfig | None = None,
        output_path: str | Path | None = None,
        overwrite: bool = False,
        open_browser: bool | None = None,
        builder: ReportBuilder | None = None,
    ) -> ReportDashboard:
        """Build an interactive dashboard HTML handle from any audit or comparison payload."""
        cfg = config or ReportConfig()
        built = (builder or ReportBuilder()).build(payload, config=cfg)
        html_text = render_html_report(built, config=cfg, template_name="dashboard.html")

        saved_path: Path | None = None
        warnings: list[str] = []
        should_save = output_path is not None or cfg.dashboard.auto_save_html
        if should_save:
            raw_target = (
                output_path
                if output_path is not None
                else Path(".metriva/reports") / f"{built.metadata.report_id}.html"
            )
            target = validate_safe_output_path(
                raw_target,
                allowed_root=cfg.allowed_output_root,
                field_name="dashboard_output_path",
            )
            if target.exists() and not overwrite:
                raise ReportingError(
                    f"Dashboard HTML '{target}' already exists. "
                    "Pass `overwrite=True` to replace it.",
                    context={"path": str(target)},
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(html_text, encoding="utf-8")
            saved_path = target

        do_open = cfg.dashboard.open_browser if open_browser is None else open_browser
        opened = False
        if do_open:
            if saved_path is None:
                warnings.append(
                    "Browser launch skipped: provide `output_path` or enable "
                    "`auto_save_html` to open a local file URI."
                )
            else:
                opened = bool(webbrowser.open(saved_path.resolve().as_uri()))

        return cls(
            structured_report=built,
            html_content=html_text,
            output_path=saved_path,
            opened_in_browser=opened,
            warnings=warnings,
        )

    def to_html(self) -> str:
        """Return complete offline HTML5 dashboard content."""
        return self.html

    def save(
        self,
        output_path: str | Path,
        *,
        overwrite: bool = False,
        allowed_root: str | Path | None = None,
    ) -> Path:
        """Persist dashboard HTML locally with path traversal and overwrite guards."""
        target = validate_safe_output_path(
            output_path,
            allowed_root=allowed_root,
            field_name="output_path",
        )
        if target.exists() and not overwrite:
            raise ReportingError(
                f"Dashboard file '{target}' already exists. Pass `overwrite=True` to replace it.",
                context={"path": str(target)},
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.html, encoding="utf-8")
        self.output_path = target
        return target

    def open(self) -> bool:
        """Open a locally saved dashboard file (`file://` URI only, never external URLs)."""
        if self.output_path is None or not self.output_path.is_file():
            raise ReportingError(
                "Save dashboard locally before calling `.open()`.",
            )
        self.opened_in_browser = bool(webbrowser.open(self.output_path.resolve().as_uri()))
        return self.opened_in_browser

    def _repr_html_(self) -> str:
        """Allow clean rich HTML rendering inside Jupyter/IPython environments."""
        return self.html

    def summary(self) -> str:
        """Return concise text description of the dashboard instance."""
        kind = self.structured_report.metadata.report_kind
        viz_avail = sum(
            1 for c in self.structured_report.visualizations if c.status.value == "available"
        )
        return (
            f"ReportDashboard(kind={kind}, charts_available={viz_avail}/"
            f"{len(self.structured_report.visualizations)}, saved={self.output_path})"
        )


__all__ = ["ReportDashboard"]
