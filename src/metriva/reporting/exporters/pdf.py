"""Multi-page PDF report exporter using optional `reportlab` dependency."""

from __future__ import annotations

import importlib
import importlib.util
import io
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

from metriva.core.exceptions import ReportingError
from metriva.reporting.builder import ReportBuilder
from metriva.reporting.config import ReportConfig
from metriva.reporting.schemas import StructuredAuditReport, StructuredComparisonReport

_INSTALL_HINT = (
    "PDF export requires the optional 'reportlab' dependency. "
    'Install it with: pip install "metriva-ai[reporting]" (or pip install reportlab).'
)


def is_pdf_exporter_available() -> bool:
    """Return True when the optional `reportlab` library is importable."""
    return importlib.util.find_spec("reportlab") is not None


def _import_reportlab() -> tuple[Any, Any, Any, Any, Any]:
    """Dynamically load reportlab modules or raise a helpful ReportingError."""
    if not is_pdf_exporter_available():
        raise ReportingError(_INSTALL_HINT, context={"missing_dependency": "reportlab"})
    try:
        colors = importlib.import_module("reportlab.lib.colors")
        pagesizes = importlib.import_module("reportlab.lib.pagesizes")
        styles = importlib.import_module("reportlab.lib.styles")
        platypus = importlib.import_module("reportlab.platypus")
        shapes = importlib.import_module("reportlab.graphics.shapes")
        return colors, pagesizes, styles, platypus, shapes
    except Exception as exc:
        raise ReportingError(
            f"{_INSTALL_HINT} Underlying import error: {exc}",
            context={"missing_dependency": "reportlab"},
            cause=exc,
        ) from exc


def _build_bar_drawing(
    shapes: Any,
    colors: Any,
    items: list[tuple[str, float]],
    *,
    width: float = 460.0,
    max_val: float = 100.0,
) -> Any:
    """Render crisp vector horizontal bar chart inside PDF flowables cleanly."""
    row_h = 20.0
    height = max(40.0, len(items) * row_h + 16.0)
    drawing = shapes.Drawing(width, height)
    label_w = 145.0
    bar_max_w = width - label_w - 60.0

    for idx, (lbl, val) in enumerate(items[:10]):
        y = height - (idx + 1) * row_h
        short_lbl = lbl[:24] + ("..." if len(lbl) > 24 else "")
        drawing.add(
            shapes.String(
                2.0, y + 6.0, short_lbl, fontSize=8.5, fillColor=colors.HexColor("#1e293b")
            )
        )
        drawing.add(
            shapes.Rect(
                label_w,
                y + 3.0,
                bar_max_w,
                11.0,
                fillColor=colors.HexColor("#e2e8f0"),
                strokeColor=None,
            )
        )
        frac = max(0.0, min(1.0, val / max(1e-6, max_val)))
        fill_col = colors.HexColor(
            "#2563eb" if val >= 70 else ("#d97706" if val >= 50 else "#dc2626")
        )
        drawing.add(
            shapes.Rect(
                label_w,
                y + 3.0,
                max(2.0, bar_max_w * frac),
                11.0,
                fillColor=fill_col,
                strokeColor=None,
            )
        )
        drawing.add(
            shapes.String(
                label_w + bar_max_w + 6.0,
                y + 6.0,
                f"{val:.1f}",
                fontSize=8.5,
                fillColor=colors.HexColor("#0f172a"),
            )
        )
    return drawing


def _pxml(val: Any) -> str:
    return _xml_escape(str("" if val is None else val))


def render_pdf_bytes(
    payload: Any,
    *,
    title: str | None = None,
    config: ReportConfig | None = None,
) -> bytes:
    """Render a multi-page MetrivaAI PDF report with executive summary, charts, and limitations."""
    colors, pagesizes, styles, platypus, shapes = _import_reportlab()
    cfg = config or ReportConfig()
    if title is not None:
        cfg = cfg.model_copy(update={"title": title})
    built = ReportBuilder().build(payload, config=cfg)

    buf = io.BytesIO()
    doc_title = title or built.metadata.title

    def _draw_footer(canvas_obj: Any, doc_obj: Any) -> None:
        canvas_obj.saveState()
        canvas_obj.setFont("Helvetica", 8)
        canvas_obj.setFillColor(colors.HexColor("#64748b"))
        canvas_obj.drawString(
            40,
            24,
            f"MetrivaAI v{built.metadata.metriva_version} | Schema {built.metadata.schema_version}",
        )
        canvas_obj.drawRightString(pagesizes.letter[0] - 40, 24, f"Page {doc_obj.page}")
        canvas_obj.restoreState()

    doc = platypus.SimpleDocTemplate(
        buf,
        pagesize=pagesizes.letter,
        title=doc_title,
        author="MetrivaAI",
        subject="MetrivaAI Model Evaluation & Governance Report",
        leftMargin=42,
        rightMargin=42,
        topMargin=42,
        bottomMargin=42,
    )

    stylesheet = styles.getSampleStyleSheet()
    h1 = stylesheet["Heading1"]
    h2 = stylesheet["Heading2"]
    body = stylesheet["BodyText"]

    story: list[Any] = [
        platypus.Paragraph(_pxml(doc_title), h1),
        platypus.Spacer(1, 6),
        platypus.Paragraph(
            _pxml(
                f"Generated: {built.metadata.generated_at.strftime('%Y-%m-%d %H:%M UTC')} "
                f"| Report ID: {built.metadata.report_id}"
            ),
            body,
        ),
        platypus.Spacer(1, 10),
    ]

    if isinstance(built, StructuredComparisonReport):
        rec = built.recommendation
        story.append(platypus.Paragraph("Executive Comparison Summary", h2))
        comp_rows = [
            ["Winner", str(rec.get("overall_winner") or "None")],
            ["Status", str(rec.get("status"))],
            ["Task Type", built.task_type],
            ["Primary Metric", built.primary_metric],
            ["Models Compared", ", ".join(built.model_names)],
        ]
        tbl = platypus.Table(comp_rows, colWidths=[140, 360])
        tbl.setStyle(
            platypus.TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        story.extend([tbl, platypus.Spacer(1, 10)])
        score_bars = [
            (str(r["model_name"]), float(r["overall_score"]))
            for r in built.ranking
            if isinstance(r.get("overall_score"), (int, float))
        ]
        if score_bars:
            story.append(platypus.Paragraph("Ranking Score Chart", h2))
            story.append(_build_bar_drawing(shapes, colors, score_bars))
            story.append(platypus.Spacer(1, 10))
        if built.tradeoffs:
            story.append(platypus.Paragraph("Key Trade-offs", h2))
            for t in built.tradeoffs[:10]:
                story.append(platypus.Paragraph(_pxml(f"- {t}"), body))
        doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
        return buf.getvalue()

    assert isinstance(built, StructuredAuditReport)
    ex = built.executive_summary
    score_str = (
        f"{ex.overall_health_score:.1f}/100"
        if ex.overall_health_score is not None
        else "INCONCLUSIVE"
    )
    story.append(platypus.Paragraph("Executive Summary", h2))
    exec_rows = [
        ["Model Name", ex.model_name],
        ["Audit ID", ex.audit_id],
        ["Task Type / Framework", f"{ex.task_type} / {ex.framework}"],
        ["Overall Health Score", f"{score_str} ({ex.health_status.upper()})"],
        [
            "Score Coverage",
            f"{ex.score_coverage * 100:.0f}% "
            f"({ex.evaluated_dimension_count}/{ex.total_dimension_count} dimensions)",
        ],
        [
            "Findings (Critical / Total)",
            f"{ex.critical_findings_count} / {ex.total_findings_count}",
        ],
        ["Recommendations", str(ex.recommendation_count)],
        ["Deployment Readiness", ex.deployment_readiness],
    ]
    tbl = platypus.Table(exec_rows, colWidths=[165, 345])
    tbl.setStyle(
        platypus.TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.extend(
        [
            tbl,
            platypus.Spacer(1, 8),
            platypus.Paragraph(_pxml(ex.plain_language_summary), body),
            platypus.Spacer(1, 10),
        ]
    )

    # Health dimension chart
    dim_bars = [
        (k.replace("_", " ").title(), float(d["score"]))
        for k, d in (built.health.get("dimensions") or {}).items()
        if isinstance(d, dict) and d.get("available") and isinstance(d.get("score"), (int, float))
    ]
    if dim_bars:
        story.append(platypus.Paragraph("Model Health Dimensions", h2))
        story.append(_build_bar_drawing(shapes, colors, dim_bars))
        story.append(platypus.Spacer(1, 10))

    # Performance metrics (Labelled or Unlabelled inference diagnostics)
    if built.performance.get("available") and built.performance.get("metrics"):
        story.append(platypus.Paragraph("Performance Metrics (Labelled Evaluation)", h2))
        m_rows = [["Metric", "Value"]] + [
            [k, f"{v:.4f}" if isinstance(v, float) else str(v)]
            for k, v in list((built.performance.get("metrics") or {}).items())[:15]
        ]
        mtbl = platypus.Table(m_rows, colWidths=[200, 310])
        mtbl.setStyle(
            platypus.TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        story.extend([mtbl, platypus.Spacer(1, 10)])
    else:
        story.append(platypus.Paragraph("Performance & Inference Summary", h2))
        story.append(platypus.Paragraph(_pxml(built.performance.get("reason")), body))
        inf_diag = built.performance.get("inference_diagnostics")
        if isinstance(inf_diag, dict) and inf_diag.get("available"):
            u_rows = [["Diagnostic", "Observed Value"]]
            p_dist = inf_diag.get("prediction_distribution") or {}
            c_dist = inf_diag.get("confidence_distribution") or {}
            if p_dist.get("kind") == "discrete":
                for entry in (p_dist.get("counts") or [])[:8]:
                    prop_pct = float(entry.get("proportion") or 0.0) * 100.0
                    u_rows.append(
                        [
                            f"Class {entry.get('label')}",
                            f"{entry.get('count')} ({prop_pct:.1f}%)",
                        ]
                    )
            if c_dist.get("available"):
                u_rows.append(
                    [
                        "Mean Confidence",
                        f"{float(c_dist.get('mean_confidence') or 0.0) * 100:.1f}%",
                    ]
                )
            if len(u_rows) > 1:
                utbl = platypus.Table(u_rows, colWidths=[200, 310])
                utbl.setStyle(
                    platypus.TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                            ("FONTSIZE", (0, 0), (-1, -1), 9),
                        ]
                    )
                )
                story.extend([utbl, platypus.Spacer(1, 10)])

    # Findings & Recommendations
    issues = built.advisor.get("issues") or []
    if issues:
        story.append(platypus.Paragraph(_pxml(f"Major Findings ({len(issues)})"), h2))
        for iss in issues[:12]:
            sev_txt = str(iss.get("severity", "")).upper()
            story.append(
                platypus.Paragraph(
                    _pxml(f"[{sev_txt}] {iss.get('title')}: {iss.get('description')}"),
                    body,
                )
            )
        story.append(platypus.Spacer(1, 8))

    recs = built.advisor.get("recommendations") or []
    if recs:
        story.append(platypus.Paragraph(_pxml(f"Prioritized Recommendations ({len(recs)})"), h2))
        for rec in recs[:12]:
            prio_txt = str(rec.get("priority", "")).upper()
            story.append(
                platypus.Paragraph(
                    _pxml(f"[{prio_txt}] {rec.get('title')} - {rec.get('suggested_action')}"),
                    body,
                )
            )
        story.append(platypus.Spacer(1, 8))

    # Audit Limitations
    if built.deployment.get("readiness_status") is not None:
        dep = built.deployment
        story.append(platypus.Paragraph("Deployment Readiness Assessment", h2))
        dep_sc = dep.get("readiness_score")
        dep_sc_str = f"{dep_sc:.1f}/100" if isinstance(dep_sc, (int, float)) else "INCONCLUSIVE"
        dep_rows = [
            ["Readiness Status", str(dep.get("readiness_status", "")).upper()],
            ["Readiness Score", dep_sc_str],
            ["Diagnosis", str(dep.get("diagnosis_rationale", ""))],
            [
                "Batch Throughput",
                f"{dep.get('batch_throughput_samples_per_sec')} samples/sec",
            ],
        ]
        dtbl = platypus.Table(dep_rows, colWidths=[165, 345])
        dtbl.setStyle(
            platypus.TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        story.extend([dtbl, platypus.Spacer(1, 8)])

    story.append(platypus.Paragraph("Audit Limitations & Missing Dimensions", h2))
    missing_inputs = built.limitations.get("missing_inputs") or {}
    if missing_inputs:
        for k, reason in list(missing_inputs.items())[:10]:
            story.append(platypus.Paragraph(_pxml(f"- {k}: {reason}"), body))
    else:
        story.append(platypus.Paragraph("No missing audit inputs reported.", body))

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return buf.getvalue()


__all__ = ["is_pdf_exporter_available", "render_pdf_bytes"]
