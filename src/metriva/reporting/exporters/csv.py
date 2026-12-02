"""Structured CSV report exporters with documented columns across all audit tables."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from metriva.core.exceptions import ReportingError
from metriva.reporting.builder import ReportBuilder
from metriva.reporting.config import ReportConfig
from metriva.reporting.schemas import StructuredAuditReport, StructuredComparisonReport
from metriva.reporting.serializers import validate_safe_output_path

CSV_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "summary": (
        "report_kind",
        "section",
        "record_key",
        "metric_or_field",
        "value",
        "status",
        "severity",
        "notes",
    ),
    "evaluation_metrics": (
        "metric_id",
        "value",
        "status",
        "task_type",
        "sample_count",
        "undefined_reason",
    ),
    "health_dimensions": (
        "dimension",
        "available",
        "score",
        "status",
        "configured_weight",
        "effective_weight",
        "weighted_contribution",
        "unavailable_reason",
        "explanation",
    ),
    "data_quality_findings": (
        "finding_type",
        "category",
        "severity",
        "confirmed",
        "title",
        "affected_columns",
        "description",
    ),
    "generalization": (
        "metric_id",
        "train_score",
        "validation_score",
        "generalization_gap",
        "relative_gap",
        "diagnosis",
        "severity",
        "significant_gap",
    ),
    "robustness": (
        "strategy",
        "intensity",
        "applied",
        "baseline_metric_value",
        "perturbed_metric_value",
        "relative_degradation_pct",
        "prediction_consistency",
        "label_flip_rate",
        "scenario_score",
        "skipped_reason",
    ),
    "drift": (
        "feature",
        "dtype",
        "psi",
        "js_divergence",
        "ks_statistic",
        "chi2_statistic",
        "p_value",
        "adjusted_p_value",
        "drifted",
        "severity",
        "missing_rate_delta",
    ),
    "feature_importance": (
        "rank",
        "feature",
        "importance",
        "std",
        "method",
        "origin",
    ),
    "recommendations": (
        "recommendation_id",
        "rule_id",
        "category",
        "priority",
        "severity",
        "implementation_difficulty",
        "title",
        "suggested_action",
        "expected_benefit",
        "source_engine",
    ),
    "benchmark": (
        "model_name",
        "executed",
        "batch_size",
        "single_mean_ms",
        "batch_mean_ms",
        "p95_ms",
        "p99_ms",
        "batch_throughput_sps",
        "artifact_size_mb",
        "memory_mb",
    ),
    "comparison_metrics": (
        "rank",
        "model_name",
        "eligible",
        "overall_score",
        "primary_metric_value",
        "violations",
        "rank_explanation",
    ),
}


def _rows_to_csv(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        sanitized = {col: ("" if row.get(col) is None else row.get(col)) for col in columns}
        writer.writerow(sanitized)
    return buf.getvalue()


def extract_csv_tables(
    payload: Any,
    *,
    config: ReportConfig | None = None,
) -> dict[str, tuple[tuple[str, ...], list[dict[str, Any]]]]:
    """Extract normalized tabular datasets cleanly from a StructuredAudit/ComparisonReport."""
    built = ReportBuilder().build(payload, config=config)
    tables: dict[str, tuple[tuple[str, ...], list[dict[str, Any]]]] = {}

    if isinstance(built, StructuredComparisonReport):
        comp_rows: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []
        for entry in built.ranking:
            ce = entry.get("constraint_evaluation") or {}
            viols = "; ".join(ce.get("violations") or [])
            comp_rows.append(
                {
                    "rank": entry.get("rank"),
                    "model_name": entry.get("model_name"),
                    "eligible": entry.get("eligible"),
                    "overall_score": entry.get("overall_score"),
                    "primary_metric_value": entry.get("primary_metric_value"),
                    "violations": viols,
                    "rank_explanation": entry.get("rank_explanation"),
                }
            )
            summary_rows.append(
                {
                    "report_kind": "comparison",
                    "section": "ranking",
                    "record_key": entry.get("model_name"),
                    "metric_or_field": "overall_score",
                    "value": entry.get("overall_score"),
                    "status": "eligible" if entry.get("eligible") else "ineligible",
                    "severity": "info",
                    "notes": viols or entry.get("rank_explanation"),
                }
            )
        tables["summary"] = (CSV_TABLE_COLUMNS["summary"], summary_rows)
        tables["comparison_metrics"] = (CSV_TABLE_COLUMNS["comparison_metrics"], comp_rows)
        if built.benchmark_rows:
            b_rows = [
                {
                    "model_name": r.get("model_name"),
                    "executed": True,
                    "batch_size": "",
                    "single_mean_ms": "",
                    "batch_mean_ms": r.get("latency_mean_ms"),
                    "p95_ms": "",
                    "p99_ms": "",
                    "batch_throughput_sps": r.get("throughput_sps"),
                    "artifact_size_mb": r.get("artifact_size_mb"),
                    "memory_mb": r.get("memory_mb"),
                }
                for r in built.benchmark_rows
            ]
            tables["benchmark"] = (CSV_TABLE_COLUMNS["benchmark"], b_rows)
        return tables

    assert isinstance(built, StructuredAuditReport)
    ex = built.executive_summary
    summary_rows = [
        {
            "report_kind": "audit",
            "section": "executive_summary",
            "record_key": ex.model_name,
            "metric_or_field": "overall_health_score",
            "value": ex.overall_health_score,
            "status": ex.health_status,
            "severity": "info",
            "notes": ex.deployment_readiness,
        }
    ]

    # Health dimensions
    health_rows: list[dict[str, Any]] = []
    for k, dim in (built.health.get("dimensions") or {}).items():
        if not isinstance(dim, dict):
            continue
        health_rows.append(
            {
                "dimension": k,
                "available": dim.get("available"),
                "score": dim.get("score"),
                "status": dim.get("status"),
                "configured_weight": dim.get("configured_weight"),
                "effective_weight": dim.get("effective_weight"),
                "weighted_contribution": dim.get("weighted_contribution"),
                "unavailable_reason": dim.get("unavailable_reason"),
                "explanation": dim.get("explanation"),
            }
        )
        summary_rows.append(
            {
                "report_kind": "audit",
                "section": "health_dimensions",
                "record_key": k,
                "metric_or_field": "score",
                "value": dim.get("score"),
                "status": dim.get("status"),
                "severity": "info",
                "notes": dim.get("unavailable_reason") or dim.get("explanation"),
            }
        )
    tables["health_dimensions"] = (CSV_TABLE_COLUMNS["health_dimensions"], health_rows)

    # Evaluation metrics
    eval_rows: list[dict[str, Any]] = []
    if built.performance.get("available"):
        metrics_map = built.performance.get("metrics") or {}
        undef_map = built.performance.get("undefined_metrics") or {}
        for mid, val in metrics_map.items():
            eval_rows.append(
                {
                    "metric_id": mid,
                    "value": val,
                    "status": "computed",
                    "task_type": built.performance.get("task_type"),
                    "sample_count": built.performance.get("sample_count"),
                    "undefined_reason": "",
                }
            )
            summary_rows.append(
                {
                    "report_kind": "audit",
                    "section": "evaluation_metrics",
                    "record_key": mid,
                    "metric_or_field": mid,
                    "value": val,
                    "status": "computed",
                    "severity": "info",
                    "notes": built.performance.get("task_type"),
                }
            )
        for mid, reason in undef_map.items():
            eval_rows.append(
                {
                    "metric_id": mid,
                    "value": "",
                    "status": "undefined",
                    "task_type": built.performance.get("task_type"),
                    "sample_count": built.performance.get("sample_count"),
                    "undefined_reason": reason,
                }
            )
    else:
        unavail_map = (
            built.performance.get("unavailable_metrics")
            or built.performance.get("undefined_metrics")
            or {}
        )
        inf_diag = built.performance.get("inference_diagnostics") or {}
        for mid, reason in unavail_map.items():
            eval_rows.append(
                {
                    "metric_id": mid,
                    "value": "",
                    "status": "unavailable_unlabelled",
                    "task_type": built.performance.get("task_type") or "unlabelled",
                    "sample_count": (
                        inf_diag.get("sample_count") if isinstance(inf_diag, dict) else ""
                    ),
                    "undefined_reason": reason,
                }
            )
        if isinstance(inf_diag, dict) and inf_diag.get("available"):
            p_dist = inf_diag.get("prediction_distribution") or {}
            if p_dist.get("kind") == "discrete":
                for entry in (p_dist.get("counts") or [])[:15]:
                    summary_rows.append(
                        {
                            "report_kind": "audit",
                            "section": "unlabelled_prediction_distribution",
                            "record_key": str(entry.get("label")),
                            "metric_or_field": "predicted_proportion",
                            "value": entry.get("proportion"),
                            "status": "measured",
                            "severity": "info",
                            "notes": f"count={entry.get('count')}",
                        }
                    )
            c_dist = inf_diag.get("confidence_distribution") or {}
            if c_dist.get("available"):
                summary_rows.append(
                    {
                        "report_kind": "audit",
                        "section": "unlabelled_confidence_distribution",
                        "record_key": "mean_confidence",
                        "metric_or_field": "mean_confidence",
                        "value": c_dist.get("mean_confidence"),
                        "status": "measured",
                        "severity": "info",
                        "notes": f"median={c_dist.get('median_confidence')}",
                    }
                )
    tables["evaluation_metrics"] = (CSV_TABLE_COLUMNS["evaluation_metrics"], eval_rows)

    # Data quality findings
    dq_rows: list[dict[str, Any]] = []
    if built.data_quality.get("available"):
        for item in built.data_quality.get("findings") or []:
            dq_rows.append(
                {
                    "finding_type": "quality",
                    "category": item.get("category"),
                    "severity": item.get("severity"),
                    "confirmed": True,
                    "title": item.get("title"),
                    "affected_columns": "; ".join(item.get("affected_columns") or []),
                    "description": item.get("description"),
                }
            )
        leak_list = (built.data_quality.get("leakage") or {}).get("findings") or []
        for item in leak_list:
            dq_rows.append(
                {
                    "finding_type": "leakage",
                    "category": item.get("leakage_type"),
                    "severity": item.get("severity"),
                    "confirmed": item.get("confirmed"),
                    "title": item.get("title"),
                    "affected_columns": "; ".join(item.get("affected_columns") or []),
                    "description": item.get("reason"),
                }
            )
    tables["data_quality_findings"] = (CSV_TABLE_COLUMNS["data_quality_findings"], dq_rows)

    # Generalization
    gen_rows: list[dict[str, Any]] = []
    if built.generalization.get("available"):
        gen = built.generalization
        gen_rows.append(
            {
                "metric_id": gen.get("primary_metric"),
                "train_score": gen.get("training_score"),
                "validation_score": gen.get("validation_score"),
                "generalization_gap": gen.get("generalization_gap"),
                "relative_gap": gen.get("relative_gap"),
                "diagnosis": gen.get("diagnosis"),
                "severity": gen.get("severity"),
                "significant_gap": gen.get("significant_gap"),
            }
        )
        for mid, extra in (gen.get("additional_metric_gaps") or {}).items():
            gen_rows.append(
                {
                    "metric_id": mid,
                    "train_score": extra.get("train_score"),
                    "validation_score": extra.get("validation_score"),
                    "generalization_gap": extra.get("generalization_gap"),
                    "relative_gap": "",
                    "diagnosis": gen.get("diagnosis"),
                    "severity": gen.get("severity"),
                    "significant_gap": extra.get("significant_gap"),
                }
            )
    tables["generalization"] = (CSV_TABLE_COLUMNS["generalization"], gen_rows)

    # Robustness
    rob_rows = (
        list(built.robustness.get("scenarios") or []) if built.robustness.get("available") else []
    )
    tables["robustness"] = (CSV_TABLE_COLUMNS["robustness"], rob_rows)

    # Drift
    drift_rows = (
        list(built.drift.get("feature_results") or []) if built.drift.get("available") else []
    )
    tables["drift"] = (CSV_TABLE_COLUMNS["drift"], drift_rows)

    # Feature importance
    imp_rows = (
        list(built.explainability.get("global_importances") or [])
        if built.explainability.get("available")
        else []
    )
    tables["feature_importance"] = (CSV_TABLE_COLUMNS["feature_importance"], imp_rows)

    # Recommendations
    rec_rows = list(built.advisor.get("recommendations") or [])
    for rec in rec_rows:
        summary_rows.append(
            {
                "report_kind": "audit",
                "section": "recommendations",
                "record_key": rec.get("rule_id"),
                "metric_or_field": rec.get("title"),
                "value": rec.get("priority"),
                "status": rec.get("implementation_difficulty"),
                "severity": rec.get("severity"),
                "notes": rec.get("suggested_action"),
            }
        )
    tables["recommendations"] = (CSV_TABLE_COLUMNS["recommendations"], rec_rows)

    # Benchmark
    bench_rows: list[dict[str, Any]] = []
    if built.deployment.get("available"):
        dep = built.deployment
        ss = dep.get("single_sample_latency") or {}
        bs = dep.get("batch_latency") or {}
        res = dep.get("resources") or {}
        bench_rows.append(
            {
                "model_name": dep.get("model_name"),
                "executed": True,
                "batch_size": dep.get("batch_size"),
                "single_mean_ms": ss.get("mean_ms"),
                "batch_mean_ms": bs.get("mean_ms"),
                "p95_ms": bs.get("p95_ms") or ss.get("p95_ms"),
                "p99_ms": bs.get("p99_ms") or ss.get("p99_ms"),
                "batch_throughput_sps": dep.get("batch_throughput_samples_per_sec"),
                "artifact_size_mb": res.get("artifact_size_mb"),
                "memory_mb": res.get("process_rss_mb"),
            }
        )
    tables["benchmark"] = (CSV_TABLE_COLUMNS["benchmark"], bench_rows)
    tables["summary"] = (CSV_TABLE_COLUMNS["summary"], summary_rows)
    return tables


def render_csv_report(
    payload: Any,
    *,
    table: str | None = None,
    config: ReportConfig | None = None,
) -> str:
    """Render structured MetrivaAI report records into RFC 4180 CSV text."""
    tables = extract_csv_tables(payload, config=config)
    selected = (table or (config.csv_table if config else None) or "summary").strip().lower()
    if selected not in tables:
        valid = ", ".join(sorted(tables.keys()))
        raise ReportingError(
            f"Unknown CSV table {selected!r}. Available tables for this report: {valid}.",
            context={"table": selected, "available_tables": sorted(tables.keys())},
        )
    cols, rows = tables[selected]
    return _rows_to_csv(cols, rows)


def export_csv_tables(
    payload: Any,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    config: ReportConfig | None = None,
) -> dict[str, Path]:
    """Export all available CSV tables as separate files in a target directory."""
    target_dir = validate_safe_output_path(
        output_dir,
        allowed_root=config.allowed_output_root if config else None,
        field_name="output_dir",
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    tables = extract_csv_tables(payload, config=config)
    written: dict[str, Path] = {}
    for name, (cols, rows) in tables.items():
        if not rows:
            continue
        file_path = validate_safe_output_path(
            target_dir / f"{name}.csv",
            allowed_root=target_dir,
            field_name="csv_output_path",
        )
        if file_path.exists() and not overwrite:
            raise ReportingError(
                f"Output CSV '{file_path}' already exists. Pass `overwrite=True` to replace it.",
                context={"path": str(file_path)},
            )
        file_path.write_text(_rows_to_csv(cols, rows), encoding="utf-8")
        written[name] = file_path
    return written


__all__ = [
    "CSV_TABLE_COLUMNS",
    "export_csv_tables",
    "extract_csv_tables",
    "render_csv_report",
]
