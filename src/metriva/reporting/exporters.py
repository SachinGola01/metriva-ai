"""Reusable terminal, JSON, and HTML report rendering and export utilities."""

from __future__ import annotations

import html
import json
from enum import Enum
from pathlib import Path
from typing import Any

from metriva.core.exceptions import ReportingError
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_path
from metriva.sdk import summarize_result, to_dict, to_json


class ReportExportFormat(str, Enum):
    """Supported report output formats across CLI and reporting services."""

    HUMAN = "human"
    JSON = "json"
    HTML = "html"


def normalize_report_format(value: ReportExportFormat | str) -> ReportExportFormat:
    """Normalize and validate requested report export format."""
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


def load_report_payload(input_path: str | Path) -> dict[str, Any]:
    """Safely load and validate an existing MetrivaAI JSON report file."""
    path = validate_path(input_path, field_name="input_path")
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
    # Re-validate strict NaN/Infinity prohibition
    return to_dict(loaded)


def _format_human_from_dict(data: dict[str, Any]) -> str:
    """Format any MetrivaAI dictionary report payload into readable terminal text."""
    lines: list[str] = []
    if "metrics" in data and "task_type" in data and "sample_count" in data:
        lines.append(f"MetrivaAI Evaluation Report [{data.get('task_type')}]")
        lines.append(f"  Samples: {data.get('sample_count')}")
        metrics = data.get("metrics", {})
        if isinstance(metrics, dict) and metrics:
            lines.append("  Metrics:")
            for k, v in metrics.items():
                val_str = f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
                lines.append(f"    - {k}: {val_str}")
    elif "score" in data and "leakage" in data and "profile" in data:
        profile = data.get("profile", {})
        score = data.get("score", {})
        leakage = data.get("leakage", {})
        lines.append("MetrivaAI Data Quality & Leakage Report")
        lines.append(
            f"  Shape: {profile.get('row_count')} rows x {profile.get('column_count')} columns"
        )
        lines.append(f"  DataQualityScore: {score.get('overall_score')}/100")
        lines.append(f"  Leakage findings: {len(leakage.get('findings', []))}")
    elif "data_drift" in data and "prediction_drift" in data:
        dd = data.get("data_drift", {})
        lines.append("MetrivaAI Drift Detection Report")
        lines.append(
            f"  Drifted features: {dd.get('drifted_feature_count')}/"
            f"{dd.get('tested_feature_count')} ({dd.get('drifted_features', [])})"
        )
        lines.append(f"  Prediction drifted: {data.get('prediction_drift', {}).get('drifted')}")
        suspected = data.get("concept_drift", {}).get("concept_drift_suspected")
        lines.append(f"  Concept drift suspected: {suspected}")
    elif "diagnosis" in data and "generalization_gap" in data:
        diag = str(data.get("diagnosis", "unknown")).upper()
        gap_info = data.get("generalization_gap") or {}
        lines.append("MetrivaAI Overfitting & Underfitting Report")
        lines.append(
            f"  Diagnosis: {diag} (severity={data.get('severity')}, "
            f"confidence={data.get('diagnosis_confidence')})"
        )
        lines.append(
            f"  Metric: {data.get('primary_metric')} | "
            f"Train: {data.get('training_score')} | "
            f"Validation: {data.get('validation_score')} | "
            f"Gap: {gap_info.get('generalization_gap')}"
        )
        lc = data.get("learning_curve") or {}
        if lc:
            lines.append(
                f"  Learning Curve: supported={lc.get('supported')}, "
                f"executed={lc.get('executed')}, points={len(lc.get('points', []))}"
            )
        causes = data.get("possible_causes") or []
        if causes:
            lines.append(f"  Possible Causes ({len(causes)}):")
            for cause in causes[:8]:
                if isinstance(cause, dict):
                    lines.append(
                        f"    - [{cause.get('evidence_strength')}] {cause.get('title')}"
                    )
        recs = data.get("recommendations") or []
        if recs:
            lines.append(f"  Recommendations ({len(recs)}):")
            for rec in recs[:8]:
                if isinstance(rec, dict):
                    lines.append(f"    - [{rec.get('priority')}] {rec.get('title')}")
    elif "ranking" in data and "recommendation" in data and "metric_table" in data:
        rec = data.get("recommendation") or {}
        lines.append(f"MetrivaAI Model Comparison Report [{data.get('task_type')}]")
        lines.append(
            f"  Mode: {data.get('ranking_mode')} | Primary Metric: {data.get('primary_metric')}"
        )
        lines.append(
            f"  Status: {rec.get('status')} | Winner: {rec.get('overall_winner') or 'none'}"
        )
        ranking = data.get("ranking") or []
        if isinstance(ranking, list) and ranking:
            lines.append("  Ranking:")
            for item in ranking[:10]:
                if isinstance(item, dict):
                    elig = "eligible" if item.get("eligible") else "INELIGIBLE"
                    score = item.get("overall_score")
                    s_str = f"{score:.2f}" if isinstance(score, (int, float)) else "n/a"
                    lines.append(
                        f"    #{item.get('rank')} {item.get('model_name')} "
                        f"({elig}): score={s_str}"
                    )
        tradeoffs = rec.get("tradeoffs") or []
        if tradeoffs:
            lines.append("  Trade-offs:")
            for item in tradeoffs[:6]:
                lines.append(f"    - {item}")
    elif "issues" in data and "recommendations" in data and "analyzed_sources" in data:
        lines.append("MetrivaAI Improvement Advisor Report")
        lines.append(
            f"  Sources: {', '.join(data.get('analyzed_sources') or []) or 'none'} | "
            f"Issues: {len(data.get('issues') or [])} | "
            f"Recommendations: {len(data.get('recommendations') or [])}"
        )
        for rec in (data.get("recommendations") or [])[:10]:
            if isinstance(rec, dict):
                prio = str(rec.get("priority", "medium")).upper()
                lines.append(f"    - [{prio}] {rec.get('title')}: {rec.get('suggested_action')}")
    elif "overall_score" in data and "dimension_scores" in data and "score_coverage" in data:
        overall = data.get("overall_score")
        status_str = str(data.get("status", "inconclusive")).upper()
        score_text = (
            f"{round(float(overall))}/100"
            if isinstance(overall, (int, float))
            else "INCONCLUSIVE"
        )
        cov = float(data.get("score_coverage") or 0.0) * 100.0
        lines.append("MetrivaAI Model Health Score Report")
        lines.append(
            f"  Overall Health Score: {score_text} ({status_str}) | "
            f"Dimensions: {data.get('evaluated_dimension_count')}/"
            f"{data.get('total_dimension_count')} ({cov:.0f}% coverage)"
        )
        dims = data.get("dimension_scores") or {}
        if isinstance(dims, dict):
            for key, dim in dims.items():
                if isinstance(dim, dict):
                    if dim.get("available") and isinstance(dim.get("score"), (int, float)):
                        lines.append(
                            f"    - {key}: {dim['score']:.1f}/100 ({dim.get('status')})"
                        )
                    else:
                        lines.append(
                            f"    - {key}: unavailable ({dim.get('unavailable_reason')})"
                        )
        concerns = data.get("main_concerns") or []
        if concerns:
            lines.append("  Main concerns:")
            for item in concerns[:6]:
                lines.append(f"    - {item}")
        top_recs = data.get("top_recommendations") or []
        if top_recs:
            lines.append("  Top recommendations:")
            for idx, item in enumerate(top_recs[:5], start=1):
                lines.append(f"    {idx}. {item}")
    elif "scores" in data and "audit_result" in data:
        lines.append("MetrivaAI Unified Model Audit Report")
        lines.append(f"  Status: {data.get('audit_result', {}).get('status')}")
        lines.append(f"  Scores: {data.get('scores')}")
    else:
        lines.append("MetrivaAI Report")
        for key in list(data.keys())[:12]:
            val = data[key]
            if not isinstance(val, (dict, list)):
                lines.append(f"  {key}: {val}")

    findings = data.get("findings")
    if isinstance(findings, list) and findings:
        lines.append(f"  Findings ({len(findings)}):")
        for item in findings[:15]:
            if isinstance(item, dict):
                sev = str(item.get("severity", "info")).upper()
                lines.append(f"    [{sev}] {item.get('title', 'Finding')}")

    warnings = data.get("warnings")
    if isinstance(warnings, list) and warnings:
        lines.append(f"  Warnings ({len(warnings)}):")
        for w in warnings[:10]:
            lines.append(f"    - {w}")

    return "\n".join(lines)


def render_human_report(payload: Any) -> str:
    """Render any MetrivaAI result contract or validated dict as readable text."""
    if isinstance(payload, MetrivaDomainModel):
        base_summary = summarize_result(payload)
        data = to_dict(payload)
        extra_lines: list[str] = [base_summary]
        findings = data.get("findings")
        if isinstance(findings, list) and findings:
            extra_lines.append(f"Findings ({len(findings)}):")
            for item in findings[:15]:
                if isinstance(item, dict):
                    sev = str(item.get("severity", "info")).upper()
                    extra_lines.append(f"  [{sev}] {item.get('title', 'Finding')}")
        warnings = data.get("warnings")
        if isinstance(warnings, list) and warnings:
            extra_lines.append(f"Warnings ({len(warnings)}):")
            for w in warnings[:10]:
                extra_lines.append(f"  - {w}")
        recs = data.get("recommendations")
        if isinstance(recs, list) and recs:
            extra_lines.append(f"Recommendations ({len(recs)}):")
            for rec in recs[:10]:
                if isinstance(rec, dict):
                    extra_lines.append(f"  - {rec.get('title', 'Recommendation')}")
        return "\n".join(extra_lines)

    data = to_dict(payload)
    return _format_human_from_dict(data)


def render_json_report(payload: Any, *, indent: int = 2) -> str:
    """Render any MetrivaAI result or validated dict as strict JSON."""
    return to_json(payload, indent=indent)


def _html_section_table(title: str, mapping: dict[str, Any]) -> str:
    if not mapping:
        return ""
    rows = []
    for k, v in mapping.items():
        rows.append(
            f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
        )
    return f"<h2>{html.escape(title)}</h2><table>{''.join(rows)}</table>"


def render_html_report(payload: Any, *, title: str | None = None) -> str:
    """Render any MetrivaAI result or validated dict as self-contained safe HTML5."""
    data = to_dict(payload)
    json_blob = to_json(data, indent=2)
    summary_text = render_human_report(payload)
    doc_title = title or "MetrivaAI Report"

    sections: list[str] = []
    if isinstance(data.get("metrics"), dict) and data["metrics"]:
        sections.append(_html_section_table("Metrics", data["metrics"]))
    if isinstance(data.get("scores"), dict) and data["scores"]:
        sections.append(_html_section_table("Scores", data["scores"]))
    if isinstance(data.get("score"), dict) and "overall_score" in data["score"]:
        sections.append(
            _html_section_table("Quality Score", {"overall_score": data["score"]["overall_score"]})
        )

    findings = data.get("findings")
    if isinstance(findings, list) and findings:
        items = "".join(
            f"<li><strong>[{html.escape(str(f.get('severity', 'info')).upper())}]</strong> "
            f"{html.escape(str(f.get('title', 'Finding')))} - "
            f"{html.escape(str(f.get('description', f.get('reason', ''))))}</li>"
            for f in findings
            if isinstance(f, dict)
        )
        sections.append(f"<h2>Findings</h2><ul>{items}</ul>")

    warnings = data.get("warnings")
    if isinstance(warnings, list) and warnings:
        items = "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings)
        sections.append(f"<h2>Warnings</h2><ul>{items}</ul>")

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n'
        '  <meta charset="utf-8">\n'
        f"  <title>{html.escape(doc_title)}</title>\n"
        "  <style>"
        "body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;"
        "line-height:1.5;color:#1f2937}"
        "table{border-collapse:collapse;width:100%;margin-bottom:1.5rem}"
        "th,td{border:1px solid #d1d5db;padding:0.5rem;text-align:left}"
        "th{background:#f3f4f6;width:35%}"
        "pre{background:#f9fafb;border:1px solid #e5e7eb;padding:1rem;overflow-x:auto}"
        "</style>\n"
        "</head>\n<body>\n"
        f"  <h1>{html.escape(doc_title)}</h1>\n"
        f"  <h2>Summary</h2>\n  <pre>{html.escape(summary_text)}</pre>\n"
        f"  {''.join(sections)}\n"
        f"  <h2>Structured JSON Payload</h2>\n  <pre>{html.escape(json_blob)}</pre>\n"
        "</body>\n</html>\n"
    )


def export_report(
    payload: Any,
    *,
    output_format: ReportExportFormat | str = ReportExportFormat.HUMAN,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    title: str | None = None,
) -> tuple[str, Path | None]:
    """Render and optionally persist a MetrivaAI report with overwrite protection."""
    fmt = normalize_report_format(output_format)
    if fmt == ReportExportFormat.JSON:
        rendered = render_json_report(payload)
    elif fmt == ReportExportFormat.HTML:
        rendered = render_html_report(payload, title=title)
    else:
        rendered = render_human_report(payload)

    written_path: Path | None = None
    if output_path is not None:
        target = validate_path(output_path, field_name="output_path")
        if target.exists() and not overwrite:
            raise ReportingError(
                f"Output file '{target}' already exists. Pass `--overwrite` to replace it.",
                context={"path": str(target)},
            )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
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
    "ReportExportFormat",
    "ReportingError",
    "export_report",
    "load_report_payload",
    "normalize_report_format",
    "render_html_report",
    "render_human_report",
    "render_json_report",
]
