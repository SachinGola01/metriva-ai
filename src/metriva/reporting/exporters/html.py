"""Standalone, offline, XSS-safe interactive HTML5 report & dashboard renderer."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from metriva.reporting.builder import ReportBuilder
from metriva.reporting.config import ReportConfig, ReportTheme
from metriva.reporting.schemas import (
    ChartSpec,
    StructuredAuditReport,
    StructuredComparisonReport,
    VisualizationStatus,
)
from metriva.reporting.serializers import payload_to_dict, safe_json_for_html_script

_REPORTING_ROOT = Path(__file__).resolve().parents[1]
_TEMPLATES_DIR = _REPORTING_ROOT / "templates"
_CSS_PATH = _REPORTING_ROOT / "assets" / "css" / "report.css"
_JS_PATH = _REPORTING_ROOT / "assets" / "js" / "charts.js"


def _esc(val: Any) -> str:
    return html.escape(str("" if val is None else val), quote=True)


def _fmt_num(val: Any, digits: int = 4) -> str:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return "n/a" if val is None else _esc(val)
    if float(val).is_integer() and abs(float(val)) < 1e9 and digits > 2:
        return f"{float(val):.4f}" if abs(float(val)) <= 1.0 else f"{int(val)}"
    return f"{float(val):.{digits}f}"


def _badge(label: Any, cls_hint: str | None = None) -> str:
    raw = str(label or "unknown")
    key = (cls_hint or raw).strip().lower()
    safe_cls = (
        key
        if key
        in {
            "excellent",
            "good",
            "moderate",
            "poor",
            "critical",
            "high",
            "medium",
            "low",
            "informational",
            "inconclusive",
            "unavailable",
        }
        else "inconclusive"
    )
    return f'<span class="badge badge-{safe_cls}">{_esc(raw)}</span>'


def _kpi(label: str, value: str, badge_html: str = "") -> str:
    extra = f"<div>{badge_html}</div>" if badge_html else ""
    return (
        '<div class="kpi">'
        f'<div class="label">{_esc(label)}</div>'
        f'<div class="val">{_esc(value)}</div>'
        f"{extra}"
        "</div>"
    )


def _chart_card(chart: ChartSpec) -> str:
    chart_json = html.escape(json.dumps(chart.model_dump(mode="json"), allow_nan=False), quote=True)
    if chart.status == VisualizationStatus.AVAILABLE:
        return (
            '<div class="chart-card">'
            f"<h4>{_esc(chart.title)}</h4>"
            f'<div class="chart-canvas" data-chart-json="{chart_json}"></div>'
            f'<p class="chart-desc">{_esc(chart.explanation)}</p>'
            "</div>"
        )
    return (
        '<div class="chart-card">'
        f"<h4>{_esc(chart.title)}</h4>"
        f'<div class="unavail-box">Unavailable: '
        f"{_esc(chart.unavailable_reason or chart.explanation)}</div>"
        "</div>"
    )


def _section_charts_html(charts: list[ChartSpec], section_id: str) -> str:
    matching = [c for c in charts if c.section_id == section_id]
    if not matching:
        return ""
    return f'<div class="charts-grid">{"".join(_chart_card(c) for c in matching)}</div>'


def _kv_table(
    rows: list[tuple[str, Any]], col_a: str = "Metric / Field", col_b: str = "Value"
) -> str:
    if not rows:
        return ""
    body = "".join(f"<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>" for k, v in rows)
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr><th>{_esc(col_a)}</th><th>{_esc(col_b)}</th></tr></thead>"
        f"<tbody>{body}</tbody>"
        "</table></div>"
    )


def _render_audit_sections(
    rep: StructuredAuditReport, *, include_raw_json: bool
) -> tuple[str, str]:
    nav_items = [
        ("exec-summary", "Executive Summary"),
        ("health", "Model Health"),
        ("performance", "Performance"),
        ("data-quality", "Data Quality"),
        ("generalization", "Generalization"),
        ("robustness", "Robustness"),
        ("drift", "Drift Analysis"),
        ("explainability", "Explainability"),
        ("advisor", "Improvement Advisor"),
        ("deployment", "Deployment"),
    ]
    if rep.data_preparation.get("available"):
        nav_items.append(("data-preparation", "Data Preparation"))
    if rep.universal:
        nav_items.append(("universal", "Domain Breakdown"))
    nav_items.extend(
        [
            ("limitations", "Audit Limitations"),
            ("visualizations", "All Visualizations"),
        ]
    )
    nav_html = "".join(f'<a href="#{sid}">{_esc(lbl)}</a>' for sid, lbl in nav_items)

    ex = rep.executive_summary
    score_str = (
        f"{ex.overall_health_score:.1f}/100"
        if ex.overall_health_score is not None
        else "INCONCLUSIVE"
    )
    cov_pct = (
        f"{ex.score_coverage * 100.0:.0f}% "
        f"({ex.evaluated_dimension_count}/{ex.total_dimension_count} dims)"
    )

    exec_html = (
        '<section id="exec-summary" class="card">'
        "<h2>A. Executive Summary</h2>"
        '<div class="kpi-grid">'
        + _kpi("Model Name", ex.model_name)
        + _kpi("Overall Health Score", score_str, _badge(ex.health_status))
        + _kpi("Score Coverage", cov_pct)
        + _kpi("Domain / Task", f"{ex.domain} / {ex.task_type} ({ex.framework})")
        + _kpi(
            "Findings (Critical / Total)",
            f"{ex.critical_findings_count} / {ex.total_findings_count}",
        )
        + _kpi("Recommendations", str(ex.recommendation_count))
        + "</div>"
        + f"<p><strong>Deployment Readiness:</strong> {_esc(ex.deployment_readiness)}</p>"
        + f"<p>{_esc(ex.plain_language_summary)}</p>"
        + _kv_table(
            [
                ("Audit ID", ex.audit_id),
                (
                    "Audit Timestamp",
                    ex.audit_timestamp.isoformat() if ex.audit_timestamp else "n/a",
                ),
                ("Schema Version", rep.metadata.schema_version),
            ],
            "Metadata",
            "Value",
        )
        + "</section>"
    )

    # B. Model Health
    h = rep.health
    dim_rows = []
    for k, d in (h.get("dimensions") or {}).items():
        if not isinstance(d, dict):
            continue
        s_txt = (
            f"{d['score']:.1f}/100"
            if d.get("available") and d.get("score") is not None
            else "Unavailable"
        )
        note = d.get("unavailable_reason") or d.get("explanation") or ""
        dim_rows.append(
            f"<tr><td>{_esc(k)}</td><td>{_esc(s_txt)}</td><td>{_badge(d.get('status'))}</td>"
            f"<td>{float(d.get('configured_weight', 0.0)) * 100:.0f}%</td>"
            f"<td>{float(d.get('effective_weight', 0.0)) * 100:.0f}%</td>"
            f"<td>{_esc(note)}</td></tr>"
        )
    health_html = (
        '<section id="health" class="card">'
        "<h2>B. Model Health Overview</h2>"
        + _section_charts_html(rep.visualizations, "health")
        + '<div class="table-wrap"><table>'
        "<thead><tr><th>Dimension</th><th>Score</th><th>Status</th><th>Configured Weight</th>"
        "<th>Effective Weight</th><th>Details / Availability</th></tr></thead>"
        f"<tbody>{''.join(dim_rows)}</tbody></table></div>"
        "</section>"
    )

    # C. Performance
    perf = rep.performance
    inf_diag = perf.get("inference_diagnostics") if isinstance(perf, dict) else None
    default_mode = "labelled" if perf.get("available") else "unlabelled"
    audit_mode_txt = str(perf.get("audit_mode") or default_mode)
    if perf.get("available"):
        m_rows = [(k, _fmt_num(v)) for k, v in (perf.get("metrics") or {}).items()]
        cm = perf.get("confusion_matrix")
        cm_html = ""
        if isinstance(cm, dict) and cm.get("matrix"):
            lbls = cm.get("labels") or []
            hdr = "".join(f"<th>Pred {_esc(lbl)}</th>" for lbl in lbls)
            body = "".join(
                f"<tr><th>True {_esc(lbls[idx] if idx < len(lbls) else idx)}</th>"
                + "".join(f"<td>{_esc(cell)}</td>" for cell in row)
                + "</tr>"
                for idx, row in enumerate(cm["matrix"])
            )
            cm_html = (
                '<h3>Confusion Matrix</h3><div class="table-wrap"><table>'
                f"<thead><tr><th></th>{hdr}</tr></thead><tbody>{body}</tbody></table></div>"
            )
        perf_inner = (
            f"<p>Audit Mode: <strong>{_esc(audit_mode_txt.upper())}</strong> | "
            f"Task: <strong>{_esc(perf.get('task_type'))}</strong> | "
            f"Samples: {_esc(perf.get('sample_count'))}</p>"
            + _kv_table(m_rows, "Metric", "Score")
            + cm_html
            + _section_charts_html(rep.visualizations, "performance")
        )
    else:
        diag_rows: list[tuple[str, Any]] = []
        if isinstance(inf_diag, dict) and inf_diag.get("available"):
            p_dist = inf_diag.get("prediction_distribution") or {}
            c_dist = inf_diag.get("confidence_distribution") or {}
            if p_dist.get("kind") == "discrete":
                for entry in (p_dist.get("counts") or [])[:10]:
                    prop_pct = float(entry.get("proportion") or 0.0) * 100.0
                    diag_rows.append(
                        (
                            f"Predicted Class '{entry.get('label')}'",
                            f"{entry.get('count')} ({prop_pct:.1f}%)",
                        )
                    )
            elif p_dist.get("summary"):
                s = p_dist["summary"]
                diag_rows.append(
                    (
                        "Predicted Output Summary",
                        f"mean={_fmt_num(s.get('mean'))}, std={_fmt_num(s.get('std'))}, "
                        f"range=[{_fmt_num(s.get('min'))}, {_fmt_num(s.get('max'))}]",
                    )
                )
            if c_dist.get("available"):
                diag_rows.append(
                    (
                        "Mean / Median Prediction Confidence",
                        f"{float(c_dist.get('mean_confidence') or 0.0) * 100:.1f}% / "
                        f"{float(c_dist.get('median_confidence') or 0.0) * 100:.1f}%",
                    )
                )
        unavail_map = perf.get("unavailable_metrics") or perf.get("undefined_metrics") or {}
        unavail_rows = [(k, v) for k, v in list(unavail_map.items())[:12]]
        diag_tbl = (
            _kv_table(diag_rows, "Unlabelled Inference Diagnostic", "Value") if diag_rows else ""
        )
        perf_inner = (
            f"<p>Audit Mode: <strong>{_esc(audit_mode_txt.upper())}</strong></p>"
            f'<div class="unavail-box">{_esc(perf.get("reason"))}</div>'
            + diag_tbl
            + (
                _kv_table(unavail_rows, "Unavailable Supervised Metric", "Reason")
                if unavail_rows
                else ""
            )
            + _section_charts_html(rep.visualizations, "performance")
        )
    perf_html = (
        '<section id="performance" class="card">'
        f"<h2>C. Model Performance</h2>{perf_inner}</section>"
    )

    # D. Data Quality
    dq = rep.data_quality
    if dq.get("available"):
        miss = dq.get("missing_values") or {}
        dup = dq.get("duplicates") or {}
        out = dq.get("outliers") or {}
        imb = dq.get("class_imbalance") or {}
        leak = dq.get("leakage") or {}
        dq_rows = [
            ("Data Health Score", f"{dq.get('overall_score')}/100"),
            ("Dataset Shape", f"{dq.get('row_count')} rows x {dq.get('column_count')} columns"),
            ("Overall Missing %", f"{float(miss.get('overall_missing_pct', 0.0)) * 100:.2f}%"),
            (
                "Duplicate Rows",
                f"{dup.get('duplicate_row_count')} "
                f"({float(dup.get('duplicate_row_pct', 0.0)) * 100:.2f}%)",
            ),
            ("Total Outliers", f"{out.get('total_outlier_count')} ({out.get('method')})"),
            (
                "Class Imbalance Ratio",
                str(
                    imb.get("majority_to_minority_ratio") or imb.get("unavailable_reason") or "n/a"
                ),
            ),
            (
                "Constant / Near-Constant Columns",
                ", ".join(dq.get("constant_columns") or []) or "none",
            ),
            ("Highly Correlated Pairs", str(len(dq.get("high_correlation_pairs") or []))),
            (
                "Data Leakage Findings",
                f"{leak.get('finding_count')} ({leak.get('confirmed_count')} confirmed)",
            ),
        ]
        dq_findings = "".join(
            f"<details><summary>{_badge(f.get('severity'))} {_esc(f.get('title'))}</summary>"
            f"<p>{_esc(f.get('description'))}</p></details>"
            for f in (dq.get("findings") or [])[:25]
        )
        leak_items = "".join(
            f"<details><summary>{_badge(f.get('severity'))} "
            f"[Leakage: confirmed={_esc(f.get('confirmed'))}] "
            f"{_esc(f.get('title'))}</summary><p>{_esc(f.get('reason'))}</p>"
            f"<p><strong>Action:</strong> {_esc(f.get('recommended_action'))}</p></details>"
            for f in (leak.get("findings") or [])[:25]
        )
        dq_inner = (
            _kv_table(dq_rows)
            + leak_items
            + dq_findings
            + _section_charts_html(rep.visualizations, "data_quality")
        )
    else:
        dq_inner = f'<div class="unavail-box">{_esc(dq.get("reason"))}</div>'
    dq_html = (
        '<section id="data-quality" class="card">'
        f"<h2>D. Data Quality & Leakage</h2>{dq_inner}</section>"
    )

    # E. Generalization
    gen = rep.generalization
    if gen.get("available"):
        gen_rows = [
            ("Diagnosis", str(gen.get("diagnosis"))),
            ("Severity / Confidence", f"{gen.get('severity')} / {gen.get('confidence')}"),
            ("Primary Metric", str(gen.get("primary_metric"))),
            ("Training Score", _fmt_num(gen.get("training_score"))),
            ("Validation / Test Score", _fmt_num(gen.get("validation_score"))),
            ("Generalization Gap", _fmt_num(gen.get("generalization_gap"))),
        ]
        causes_html = "".join(
            f"<li>{_badge(c.get('evidence_strength'))} <strong>{_esc(c.get('title'))}</strong>: "
            f"{_esc(c.get('explanation'))}</li>"
            for c in (gen.get("possible_causes") or [])
        )
        gen_inner = (
            f"<p>{_esc(gen.get('rationale'))}</p>"
            + _kv_table(gen_rows)
            + (f"<h3>Possible Causes</h3><ul>{causes_html}</ul>" if causes_html else "")
            + _section_charts_html(rep.visualizations, "generalization")
        )
    else:
        gen_inner = f'<div class="unavail-box">{_esc(gen.get("reason"))}</div>'
    gen_html = (
        f'<section id="generalization" class="card">'
        f"<h2>E. Generalization Analysis</h2>{gen_inner}</section>"
    )

    # F. Robustness
    rob = rep.robustness
    if rob.get("available"):
        rob_rows = [
            ("Robustness Score", _fmt_num(rob.get("robustness_score"), 2)),
            ("Prediction Stability Score", _fmt_num(rob.get("prediction_stability_score"), 2)),
            ("Mean Label Flip Rate", _fmt_num(rob.get("mean_label_flip_rate"), 4)),
            (
                "Most Sensitive Features",
                ", ".join(rob.get("most_sensitive_features") or []) or "none",
            ),
        ]
        sc_rows = "".join(
            f"<tr><td>{_esc(s.get('strategy'))}</td><td>{_esc(s.get('intensity'))}</td>"
            f"<td>{_fmt_num(s.get('scenario_score'), 2)}</td>"
            f"<td>{_fmt_num(s.get('label_flip_rate'), 4)}</td>"
            f"<td>{_esc(s.get('skipped_reason') or 'applied')}</td></tr>"
            for s in (rob.get("scenarios") or [])[:25]
        )
        sc_table = (
            '<div class="table-wrap"><table><thead><tr><th>Strategy</th><th>Intensity</th>'
            "<th>Score</th><th>Label Flip Rate</th><th>Status</th></tr></thead>"
            f"<tbody>{sc_rows}</tbody></table></div>"
            if sc_rows
            else ""
        )
        rob_inner = (
            _kv_table(rob_rows) + sc_table + _section_charts_html(rep.visualizations, "robustness")
        )
    else:
        rob_inner = f'<div class="unavail-box">{_esc(rob.get("reason"))}</div>'
    rob_html = (
        '<section id="robustness" class="card">'
        f"<h2>F. Robustness & Stress Testing</h2>{rob_inner}</section>"
    )

    # G. Drift
    dr = rep.drift
    if dr.get("available"):
        pd_blk = dr.get("prediction_drift") or {}
        cd_blk = dr.get("concept_drift") or {}
        dr_rows = [
            ("Drift Severity Score", _fmt_num(dr.get("drift_severity_score"), 2)),
            ("Dataset Drifted", str(dr.get("dataset_drifted"))),
            (
                "Drifted Features",
                f"{dr.get('drifted_feature_count')}/{dr.get('tested_feature_count')}",
            ),
            (
                "Prediction Drift",
                f"{pd_blk.get('drifted')} (unavailable_reason={pd_blk.get('unavailable_reason')})",
            ),
            (
                "Concept Drift Suspected",
                f"{cd_blk.get('concept_drift_suspected')} "
                f"(degradation={cd_blk.get('performance_degradation')})",
            ),
        ]
        f_rows = "".join(
            f"<tr><td>{_esc(f.get('feature'))}</td><td>{_fmt_num(f.get('psi'), 4)}</td>"
            f"<td>{_fmt_num(f.get('p_value'), 4)}</td><td>{_esc(f.get('drifted'))}</td>"
            f"<td>{_badge(f.get('severity'))}</td></tr>"
            for f in (dr.get("feature_results") or [])[:25]
        )
        f_tbl = (
            '<div class="table-wrap"><table><thead><tr><th>Feature</th><th>PSI</th>'
            "<th>p-value</th><th>Drifted</th><th>Severity</th></tr></thead>"
            f"<tbody>{f_rows}</tbody></table></div>"
            if f_rows
            else ""
        )
        dr_inner = _kv_table(dr_rows) + f_tbl + _section_charts_html(rep.visualizations, "drift")
    else:
        dr_inner = f'<div class="unavail-box">{_esc(dr.get("reason"))}</div>'
    dr_html = f'<section id="drift" class="card"><h2>G. Drift Analysis</h2>{dr_inner}</section>'

    # H. Explainability (strict method provenance labeling!)
    xai = rep.explainability
    if xai.get("available"):
        imp_rows = "".join(
            f"<tr><td>{_esc(item.get('rank'))}</td><td>{_esc(item.get('feature'))}</td>"
            f"<td>{_fmt_num(item.get('importance'), 5)}</td><td>{_esc(item.get('method'))}</td>"
            f"<td>{_esc(item.get('origin'))}</td></tr>"
            for item in (xai.get("global_importances") or [])[:25]
        )
        shap_used = "shap" in (xai.get("methods_executed") or [])
        xai_inner = (
            f"<p><strong>Executed Method(s):</strong> "
            f"{_esc(', '.join(xai.get('methods_executed') or []))} | "
            f"<strong>Origin:</strong> {_esc(xai.get('primary_origin'))} | "
            f"<strong>SHAP Executed:</strong> {_esc(shap_used)}</p>"
            f"<p>{_esc(xai.get('behavior_summary'))}</p>"
            '<div class="table-wrap"><table><thead><tr><th>Rank</th><th>Feature</th>'
            "<th>Importance</th><th>Method</th><th>Provenance</th></tr></thead>"
            f"<tbody>{imp_rows}</tbody></table></div>"
            + _section_charts_html(rep.visualizations, "explainability")
        )
    else:
        xai_inner = f'<div class="unavail-box">{_esc(xai.get("reason"))}</div>'
    xai_html = (
        f'<section id="explainability" class="card"><h2>H. Explainability</h2>{xai_inner}</section>'
    )

    # I. Improvement Advisor
    adv = rep.advisor
    issues_html = "".join(
        f"<details><summary>{_badge(i.get('severity'))} {_esc(i.get('title'))} "
        f"({_esc(i.get('category'))})</summary>"
        f"<p>{_esc(i.get('description'))}</p>"
        f"<p><strong>Evidence strength:</strong> {_esc(i.get('evidence_strength'))}</p></details>"
        for i in (adv.get("issues") or [])
    )
    recs_html = "".join(
        f'<div class="rec-item" data-rank="{idx}" data-priority="{_esc(r.get("priority"))}" '
        f'data-category="{_esc(r.get("category"))}">'
        f"<details open><summary>{_badge(r.get('priority'))} {_esc(r.get('title'))} "
        f"<em>[{_esc(r.get('category'))}]</em></summary>"
        f"<p><strong>Suggested Action:</strong> {_esc(r.get('suggested_action'))}</p>"
        f"<p><strong>Expected Benefit:</strong> {_esc(r.get('expected_benefit'))}</p>"
        f"<p><strong>Why Recommended:</strong> {_esc(r.get('why_recommended'))}</p>"
        f"<p><strong>Priority Rationale:</strong> {_esc(r.get('priority_explanation'))}</p>"
        "</details></div>"
        for idx, r in enumerate(adv.get("recommendations") or [])
    )
    filter_bar = (
        '<div class="filter-bar">'
        '<input id="rec-search" type="search" placeholder="Filter recommendations..." '
        'oninput="window.metrivaFilterRecommendations()">'
        '<select id="rec-priority" onchange="window.metrivaFilterRecommendations()">'
        '<option value="all">All Priorities</option>'
        '<option value="critical">CRITICAL</option>'
        '<option value="high">HIGH</option>'
        '<option value="medium">MEDIUM</option>'
        '<option value="low">LOW</option>'
        '<option value="informational">INFORMATIONAL</option>'
        "</select>"
        '<select id="rec-sort" onchange="window.metrivaFilterRecommendations()">'
        '<option value="priority">Sort by Priority</option>'
        '<option value="category">Sort by Category</option>'
        "</select>"
        "</div>"
    )
    adv_html = (
        '<section id="advisor" class="card">'
        "<h2>I. Improvement Advisor</h2>"
        f"<h3>Detected Issues ({len(adv.get('issues') or [])})</h3>"
        f"{issues_html or '<p>No issues detected.</p>'}"
        f"<h3>Prioritized Recommendations ({len(adv.get('recommendations') or [])})</h3>"
        + filter_bar
        + f'<div id="rec-list">'
        f"{recs_html or '<p>No actionable recommendations triggered.</p>'}</div>"
        + _section_charts_html(rep.visualizations, "advisor")
        + "</section>"
    )

    # J. Deployment Performance
    dep = rep.deployment
    if dep.get("available"):
        ss = dep.get("single_sample_latency") or {}
        bs = dep.get("batch_latency") or {}
        res = dep.get("resources") or {}
        env = dep.get("environment") or {}
        batch_lat_txt = (
            f"{_fmt_num(bs.get('mean_ms'), 2)} / {_fmt_num(bs.get('p95_ms'), 2)} / "
            f"{_fmt_num(bs.get('p99_ms'), 2)} ms"
            if bs
            else "Unavailable"
        )
        mem_val = res.get("process_rss_mb") or res.get("tracemalloc_peak_kb")
        mem_txt = f"{mem_val} ({res.get('memory_measurement_method')})"
        env_txt = (
            f"Python {env.get('python_version')} on {env.get('platform')} ({env.get('machine')})"
        )
        dep_rows = [
            (
                "Single-Sample Mean Latency",
                f"{_fmt_num(ss.get('mean_ms'), 2)} ms" if ss else "Unavailable",
            ),
            ("Batch Mean / P95 / P99 Latency", batch_lat_txt),
            (
                "Batch Throughput",
                f"{_fmt_num(dep.get('batch_throughput_samples_per_sec'), 1)} samples/sec",
            ),
            (
                "Artifact Size",
                f"{_fmt_num(res.get('artifact_size_mb'), 3)} MB"
                if res.get("artifact_size_mb") is not None
                else "Unavailable (in-memory model)",
            ),
            ("Memory Measurement", mem_txt),
            ("Environment", env_txt),
        ]
        if dep.get("readiness_status") is not None:
            dep_sc = dep.get("readiness_score")
            dep_cov = float(dep.get("score_coverage") or 0.0) * 100.0
            sweep = dep.get("batch_sweep") or {}
            conc = dep.get("concurrency") or {}
            c_res = dep.get("constraint_results") or []
            dep_rows.insert(
                0,
                (
                    "Deployment Readiness Diagnosis",
                    f"{str(dep.get('readiness_status')).upper()} | "
                    f"Score={_fmt_num(dep_sc, 1)}/100 (coverage={dep_cov:.0f}%)",
                ),
            )
            if sweep.get("optimal_throughput_batch_size") is not None:
                dep_rows.append(
                    (
                        "Batch Scaling Optimal / Range",
                        f"batch={sweep.get('optimal_throughput_batch_size')} | "
                        f"range={sweep.get('recommended_batch_range')}",
                    )
                )
            dep_rows.append(
                (
                    "Concurrency Check",
                    f"{conc.get('strategy')} (executed={conc.get('executed')}, "
                    f"error_rate={conc.get('error_rate')})",
                )
            )
            if c_res:
                p_cnt = sum(1 for c in c_res if c.get("status") == "pass")
                f_cnt = sum(1 for c in c_res if c.get("status") == "fail")
                i_cnt = sum(1 for c in c_res if c.get("status") == "inconclusive")
                dep_rows.append(
                    (
                        "Hard Constraints",
                        f"pass={p_cnt}, fail={f_cnt}, inconclusive={i_cnt}",
                    )
                )
        dep_inner = _kv_table(dep_rows) + _section_charts_html(rep.visualizations, "deployment")
    else:
        dep_inner = f'<div class="unavail-box">{_esc(dep.get("reason"))}</div>'
    dep_html = (
        '<section id="deployment" class="card">'
        f"<h2>J. Deployment Performance</h2>{dep_inner}</section>"
    )

    prep_html = ""
    if rep.data_preparation.get("available"):
        dp = rep.data_preparation
        orig = dp.get("original_summary") or {}
        prep = dp.get("prepared_summary") or {}
        compat_a = dp.get("compatibility_after") or dp.get("compatibility_before") or {}
        cfg_block = dp.get("config") or {}
        p_rows: list[tuple[str, Any]] = [
            ("Preparation Mode", str(cfg_block.get("mode", "assisted")).upper()),
            ("Random Seed", dp.get("random_seed", cfg_block.get("random_seed", 42))),
            (
                "Original -> Prepared Rows",
                f"{orig.get('row_count', 'n/a')} -> {prep.get('row_count', 'n/a')}",
            ),
            (
                "Original -> Prepared Columns",
                f"{orig.get('column_count', 'n/a')} -> {prep.get('column_count', 'n/a')}",
            ),
            (
                "Missing Cells (Original -> Prepared)",
                f"{orig.get('missing_cell_count', 0)} -> {prep.get('missing_cell_count', 0)}",
            ),
            (
                "Data Quality Score (Before -> After)",
                f"{_fmt_num(orig.get('data_quality_score'), 1)} -> "
                f"{_fmt_num(prep.get('data_quality_score'), 1)}",
            ),
            (
                "Approved Steps Applied",
                ", ".join(dp.get("approved_step_ids") or []) or "none",
            ),
            (
                "Rejected Steps",
                ", ".join(dp.get("rejected_step_ids") or []) or "none",
            ),
            (
                "Model Compatibility Status",
                f"{str(compat_a.get('status', 'n/a')).upper()} — {compat_a.get('summary', '')}",
            ),
        ]
        ops_rows = "".join(
            f"<tr><td>{_esc(op.get('step_id'))}</td>"
            f"<td>{_badge(op.get('safety'))}</td>"
            f"<td>{_esc(op.get('status'))}</td>"
            f"<td>{_esc(op.get('fit_on_split', 'train'))}</td>"
            f"<td>{_esc(op.get('details'))}</td></tr>"
            for op in (dp.get("operations") or [])
            if isinstance(op, dict)
        )
        ops_table = (
            '<h3>Preparation Operations & Safety Gating</h3><div class="table-wrap"><table>'
            "<thead><tr><th>Step</th><th>Safety</th><th>Status</th>"
            "<th>Fit Split</th><th>Details</th></tr></thead>"
            f"<tbody>{ops_rows}</tbody></table></div>"
            if ops_rows
            else ""
        )
        prep_html = (
            '<section id="data-preparation" class="card">'
            "<h2>Data Preparation, Compatibility & Provenance</h2>"
            + _kv_table(p_rows)
            + ops_table
            + "</section>"
        )

    univ_html = ""
    if rep.universal:
        u = rep.universal
        u_rows: list[tuple[str, Any]] = [
            ("Domain", u.get("domain")),
            ("Task Type", u.get("task_type")),
            ("Framework", u.get("framework")),
        ]
        ev_u = u.get("evaluation")
        if isinstance(ev_u, dict) and isinstance(ev_u.get("metrics"), dict):
            top_k_val = ev_u["metrics"].get("top_k_accuracy")
            if top_k_val is not None:
                u_rows.append(("Top-k Accuracy", _fmt_num(top_k_val)))
        det = u.get("object_detection")
        if isinstance(det, dict):
            u_rows.extend(
                [
                    ("Object Detection mAP", _fmt_num(det.get("map"))),
                    ("mAP@0.50", _fmt_num(det.get("map_50"))),
                    ("mAP@0.75", _fmt_num(det.get("map_75"))),
                    ("Detection F1", _fmt_num(det.get("f1"))),
                ]
            )
        an = u.get("anomaly_evaluation")
        if isinstance(an, dict):
            u_rows.extend(
                [
                    ("Anomaly Precision", _fmt_num(an.get("precision"))),
                    ("Anomaly Recall", _fmt_num(an.get("recall"))),
                    ("Anomaly F1", _fmt_num(an.get("f1"))),
                    ("False Positive Rate", _fmt_num(an.get("false_positive_rate"))),
                    ("Mean Detection Delay", _fmt_num(an.get("mean_detection_delay_steps"))),
                ]
            )
        sent = u.get("sentiment_analysis")
        if isinstance(sent, dict):
            u_rows.append(("Low-Confidence Rate", _fmt_num(sent.get("low_confidence_rate"))))
        adv_u = u.get("adversarial")
        if isinstance(adv_u, dict):
            u_rows.extend(
                [
                    ("Adversarial Regime", adv_u.get("regime")),
                    ("Adversarial Budget", adv_u.get("budget")),
                    ("Worst Case Degradation", _fmt_num(adv_u.get("worst_case_degradation"))),
                    ("Max Flip Rate", _fmt_num(adv_u.get("max_flip_rate"))),
                    ("Formal Certification", adv_u.get("is_formal_certification")),
                    ("Certification Disclaimer", adv_u.get("certification_disclaimer")),
                ]
            )
        scenarios = u.get("robustness_scenarios") or []
        scen_html = ""
        if isinstance(scenarios, list) and scenarios:
            s_rows = "".join(
                f"<tr><td>{_esc(s.get('strategy'))}</td>"
                f"<td>{_esc(s.get('regime'))}</td>"
                f"<td>{_fmt_num(s.get('baseline_metric'))}</td>"
                f"<td>{_fmt_num(s.get('perturbed_metric'))}</td>"
                f"<td>{_fmt_num(s.get('degradation'))}</td>"
                f"<td>{_esc(s.get('unsupported_reason') or 'OK')}</td></tr>"
                for s in scenarios
                if isinstance(s, dict)
            )
            scen_html = (
                '<h3>Domain Perturbation Scenarios</h3><div class="table-wrap"><table>'
                "<thead><tr><th>Strategy</th><th>Regime</th><th>Baseline</th>"
                "<th>Perturbed</th><th>Degradation</th><th>Status</th></tr></thead>"
                f"<tbody>{s_rows}</tbody></table></div>"
            )
        univ_html = (
            '<section id="universal" class="card">'
            "<h2>Universal Domain Breakdown</h2>" + _kv_table(u_rows) + scen_html + "</section>"
        )

    # K. Limitations
    lim = rep.limitations
    lim_blocks: list[str] = []
    for lbl, mapping in (
        ("Missing Inputs", lim.get("missing_inputs")),
        ("Skipped Checks", lim.get("skipped_checks")),
        ("Unsupported Tests", lim.get("unsupported_tests")),
        ("Failed Checks", lim.get("failed_checks")),
    ):
        if isinstance(mapping, dict) and mapping:
            lim_blocks.append(
                f"<h3>{_esc(lbl)}</h3>" + _kv_table(list(mapping.items()), "Check", "Detail")
            )
    for lbl, seq in (
        ("Framework / Statistical Limitations", lim.get("framework_limitations")),
        ("Inconclusive Findings", lim.get("inconclusive_findings")),
        ("Warnings", lim.get("warnings")),
    ):
        if isinstance(seq, list) and seq:
            items = "".join(f"<li>{_esc(x)}</li>" for x in seq)
            lim_blocks.append(f"<h3>{_esc(lbl)}</h3><ul>{items}</ul>")
    lim_html = (
        '<section id="limitations" class="card">'
        "<h2>K. Audit Limitations & Warnings</h2>"
        + (
            "".join(lim_blocks)
            if lim_blocks
            else "<p>All requested checks completed cleanly with zero reported warnings.</p>"
        )
        + "</section>"
    )

    viz_html = (
        '<section id="visualizations" class="card">'
        "<h2>Visual Analytics Summary</h2>"
        f'<div class="charts-grid">{"".join(_chart_card(c) for c in rep.visualizations)}</div>'
        "</section>"
    )

    json_appendix = ""
    if include_raw_json:
        json_appendix = (
            '<section class="card"><details><summary>Structured JSON Payload</summary>'
            f"<pre>{_esc(json.dumps(payload_to_dict(rep), indent=2, allow_nan=False))}</pre>"
            "</details></section>"
        )

    body = "".join(
        [
            exec_html,
            health_html,
            perf_html,
            dq_html,
            gen_html,
            rob_html,
            dr_html,
            xai_html,
            adv_html,
            dep_html,
            prep_html,
            univ_html,
            lim_html,
            viz_html,
            json_appendix,
        ]
    )
    return nav_html, body


def _render_comparison_sections(comp: StructuredComparisonReport) -> tuple[str, str]:
    nav_items = [
        ("summary", "Winner & Summary"),
        ("ranking", "Overall Ranking"),
        ("metrics", "Metric Table"),
        ("constraints", "Constraints & Costs"),
        ("visualizations", "Visualizations"),
        ("limitations", "Limitations"),
    ]
    nav_html = "".join(f'<a href="#{sid}">{_esc(lbl)}</a>' for sid, lbl in nav_items)

    rec = comp.recommendation
    reasons_li = "".join(f"<li>{_esc(r)}</li>" for r in (rec.get("reasons") or []))
    tradeoffs_li = "".join(f"<li>{_esc(t)}</li>" for t in comp.tradeoffs)
    sum_html = (
        '<section id="summary" class="card">'
        "<h2>Winner & Decision Summary</h2>"
        '<div class="kpi-grid">'
        + _kpi(
            "Recommended Winner",
            str(rec.get("overall_winner") or "None"),
            _badge(rec.get("status")),
        )
        + _kpi("Task Type", comp.task_type)
        + _kpi("Primary Metric", comp.primary_metric)
        + _kpi("Ranking Mode", comp.ranking_mode)
        + "</div>"
        + f"<h3>Reasons</h3><ul>{reasons_li}</ul>"
        + (f"<h3>Trade-offs</h3><ul>{tradeoffs_li}</ul>" if comp.tradeoffs else "")
        + "</section>"
    )

    rank_rows = "".join(
        f"<tr><td>#{_esc(r.get('rank'))}</td><td><strong>{_esc(r.get('model_name'))}</strong></td>"
        f"<td>{'Eligible' if r.get('eligible') else 'INELIGIBLE'}</td>"
        f"<td>{_fmt_num(r.get('overall_score'), 2)}</td>"
        f"<td>{_fmt_num(r.get('primary_metric_value'), 4)}</td>"
        f"<td>{_esc(r.get('rank_explanation'))}</td></tr>"
        for r in comp.ranking
    )
    rank_html = (
        '<section id="ranking" class="card">'
        "<h2>Overall Model Ranking</h2>"
        '<div class="table-wrap"><table><thead><tr><th>Rank</th><th>Model</th>'
        "<th>Eligibility</th><th>Score</th><th>Primary Metric</th><th>Rationale</th></tr></thead>"
        f"<tbody>{rank_rows}</tbody></table></div>"
        "</section>"
    )

    # Metric Table
    model_cols = "".join(f"<th>{_esc(m)}</th>" for m in comp.model_names)
    m_rows = ""
    for row in comp.metric_table:
        vals = row.get("values") or {}
        cells = "".join(
            f"<td>{_fmt_num(vals.get(m), 4) if vals.get(m) is not None else 'n/a'}</td>"
            for m in comp.model_names
        )
        m_name = _esc(row.get("display_name") or row.get("metric_id"))
        m_best = _esc(row.get("best_model") or "n/a")
        m_rows += f"<tr><td>{m_name}</td>{cells}<td>{m_best}</td></tr>"
    metrics_html = (
        '<section id="metrics" class="card">'
        "<h2>Cross-Model Metric Comparison</h2>"
        '<div class="table-wrap"><table>'
        f"<thead><tr><th>Metric</th>{model_cols}<th>Best</th></tr></thead>"
        f"<tbody>{m_rows}</tbody></table></div>"
        "</section>"
    )

    # Constraints
    c_rows = ""
    for m_name, ce in comp.constraint_results.items():
        if isinstance(ce, dict):
            viols = "; ".join(ce.get("violations") or []) or "Passed all constraints"
            c_rows += (
                f"<tr><td>{_esc(m_name)}</td>"
                f"<td>{'Yes' if ce.get('eligible') else 'No'}</td><td>{_esc(viols)}</td></tr>"
            )
    const_html = (
        '<section id="constraints" class="card">'
        "<h2>Hard Constraints Evaluation</h2>"
        '<div class="table-wrap"><table>'
        "<thead><tr><th>Model</th><th>Eligible</th><th>Details</th></tr></thead>"
        f"<tbody>{c_rows}</tbody></table></div></section>"
    )

    viz_html = (
        '<section id="visualizations" class="card">'
        "<h2>Comparison Visualizations</h2>"
        f'<div class="charts-grid">{"".join(_chart_card(c) for c in comp.visualizations)}</div>'
        "</section>"
    )

    lim_items = "".join(f"<li>{_esc(w)}</li>" for w in comp.limitations)
    unsup_rows = [(k, ", ".join(v)) for k, v in comp.unsupported_capabilities.items() if v]
    lim_html = (
        '<section id="limitations" class="card">'
        "<h2>Unsupported Measurements & Warnings</h2>"
        + (_kv_table(unsup_rows, "Model", "Unsupported") if unsup_rows else "")
        + (f"<ul>{lim_items}</ul>" if lim_items else "<p>None recorded.</p>")
        + "</section>"
    )
    return nav_html, "".join([sum_html, rank_html, metrics_html, const_html, viz_html, lim_html])


def render_html_report(
    payload: Any,
    *,
    title: str | None = None,
    config: ReportConfig | None = None,
    template_name: str = "report.html",
) -> str:
    """Render any MetrivaAI report contract, comparison, or dict as offline standalone HTML5."""
    cfg = config or ReportConfig()
    if title is not None:
        cfg = cfg.model_copy(update={"title": title})

    theme = cfg.theme.value if cfg.theme != ReportTheme.AUTO else "light"
    built = ReportBuilder().build(payload, config=cfg)

    tpl_file = "comparison.html" if isinstance(built, StructuredComparisonReport) else template_name
    template_path = _TEMPLATES_DIR / tpl_file
    fallback_tpl = (
        "<!DOCTYPE html><html lang='en' data-theme='{{THEME}}'><head><meta charset='utf-8'>"
        "<title>{{TITLE}}</title><style>{{INLINE_CSS}}</style></head>"
        "<body>{{BODY_SECTIONS}}<script>{{INLINE_JS}}</script></body></html>"
    )
    tpl_text = (
        template_path.read_text(encoding="utf-8") if template_path.is_file() else fallback_tpl
    )
    css_text = _CSS_PATH.read_text(encoding="utf-8") if _CSS_PATH.is_file() else ""
    js_text = _JS_PATH.read_text(encoding="utf-8") if _JS_PATH.is_file() else ""

    if isinstance(built, StructuredComparisonReport):
        nav_html, body_html = _render_comparison_sections(built)
        doc_title = title or built.metadata.title
        subtitle = f"Comparison ID: {built.comparison_id} | Models: {', '.join(built.model_names)}"
    else:
        nav_html, body_html = _render_audit_sections(
            built, include_raw_json=cfg.include_raw_json_appendix
        )
        doc_title = title or built.metadata.title
        subtitle = (
            f"Model: {built.executive_summary.model_name} | "
            f"Audit ID: {built.executive_summary.audit_id} | "
            f"Generated: {built.metadata.generated_at.strftime('%Y-%m-%d %H:%M UTC')}"
        )

    safe_json_blob = safe_json_for_html_script(payload_to_dict(built))
    rendered = tpl_text
    rendered = rendered.replace("{{THEME}}", _esc(theme))
    rendered = rendered.replace("{{TITLE}}", _esc(doc_title))
    rendered = rendered.replace("{{SUBTITLE}}", _esc(subtitle))
    rendered = rendered.replace("{{INLINE_CSS}}", css_text)
    rendered = rendered.replace("{{INLINE_JS}}", js_text)
    rendered = rendered.replace("{{NAV_LINKS}}", nav_html)
    rendered = rendered.replace("{{BODY_SECTIONS}}", body_html)
    rendered = rendered.replace("{{SAFE_REPORT_JSON}}", safe_json_blob)
    return rendered


__all__ = ["render_html_report"]
