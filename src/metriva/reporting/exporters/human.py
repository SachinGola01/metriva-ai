"""Human-readable terminal rendering for structured and raw MetrivaAI payloads."""

from __future__ import annotations

from typing import Any

from metriva.core.models import MetrivaDomainModel
from metriva.reporting.schemas import StructuredAuditReport, StructuredComparisonReport
from metriva.reporting.serializers import payload_to_dict


def format_human_from_dict(data: dict[str, Any]) -> str:
    """Format any MetrivaAI dictionary payload into readable terminal text."""
    lines: list[str] = []
    if "executive_summary" in data and "visualizations" in data and "health" in data:
        ex = data.get("executive_summary") or {}
        score = ex.get("overall_health_score")
        score_str = f"{score:.1f}/100" if isinstance(score, (int, float)) else "INCONCLUSIVE"
        cov = float(ex.get("score_coverage") or 0.0) * 100.0
        lines.append(f"MetrivaAI Audit Report — {ex.get('model_name')}")
        lines.append(
            f"  Health: {score_str} ({str(ex.get('health_status', 'inconclusive')).upper()}) | "
            f"Coverage: {cov:.0f}% | Domain: {ex.get('domain', 'tabular')} | "
            f"Task: {ex.get('task_type')} | Framework: {ex.get('framework')}"
        )
        lines.append(f"  Readiness: {ex.get('deployment_readiness')}")
        perf_blk = data.get("performance") or {}
        metrics = perf_blk.get("metrics") or {}
        audit_mode = perf_blk.get("audit_mode")
        if audit_mode:
            lines.append(f"  Audit Mode: {str(audit_mode).upper()}")
        if isinstance(metrics, dict) and metrics:
            top_m = ", ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in list(metrics.items())[:6]
            )
            lines.append(f"  Performance: {top_m}")
        elif perf_blk.get("reason"):
            lines.append(f"  Performance: {perf_blk.get('reason')}")
        inf_diag = perf_blk.get("inference_diagnostics")
        if isinstance(inf_diag, dict) and inf_diag.get("available"):
            p_dist = inf_diag.get("prediction_distribution") or {}
            if p_dist.get("kind") == "discrete" and p_dist.get("counts"):
                dist_txt = ", ".join(
                    f"{e.get('label')}:{e.get('count')}" for e in (p_dist.get("counts") or [])[:6]
                )
                lines.append(f"  Prediction Distribution: {dist_txt}")
            c_dist = inf_diag.get("confidence_distribution") or {}
            if c_dist.get("available"):
                lines.append(
                    f"  Mean Confidence: {float(c_dist.get('mean_confidence') or 0.0) * 100:.1f}%"
                )
        univ = data.get("universal") or {}
        if isinstance(univ, dict) and univ:
            lines.append(
                f"  Universal Domain: {univ.get('domain')} | "
                f"Scenarios: {len(univ.get('robustness_scenarios') or [])}"
            )
        dp = data.get("data_preparation") or {}
        if isinstance(dp, dict) and dp.get("available"):
            orig = dp.get("original_summary") or {}
            prep = dp.get("prepared_summary") or {}
            lines.append(
                f"  Data Preparation (seed={dp.get('random_seed', 42)}): "
                f"rows={orig.get('row_count')}->{prep.get('row_count')}, "
                f"missing={orig.get('missing_cell_count')}->{prep.get('missing_cell_count')}, "
                f"approved={dp.get('approved_step_ids', [])}"
            )
        recs = (data.get("advisor") or {}).get("recommendations") or []
        if recs:
            lines.append(f"  Recommendations ({len(recs)}):")
            for rec in recs[:8]:
                if isinstance(rec, dict):
                    lines.append(
                        f"    - [{str(rec.get('priority', 'medium')).upper()}] {rec.get('title')}"
                    )
        return "\n".join(lines)

    if "domain" in data and "task_type" in data and "robustness_scenarios" in data:
        lines.append(
            f"MetrivaAI Universal Domain Audit [{data.get('domain')} / {data.get('task_type')}]"
        )
        if data.get("top_k_accuracy") is not None:
            lines.append(f"  Top-k Accuracy: {data.get('top_k_accuracy'):.4f}")
        det = data.get("object_detection")
        if isinstance(det, dict):
            lines.append(
                f"  Object Detection: mAP={det.get('map')}, mAP@50={det.get('map_50')}, "
                f"F1={det.get('f1')}"
            )
        an = data.get("anomaly_evaluation")
        if isinstance(an, dict):
            lines.append(
                f"  Anomaly Detection: Precision={an.get('precision')}, "
                f"Recall={an.get('recall')}, F1={an.get('f1')}, FPR={an.get('false_positive_rate')}"
            )
        if data.get("robustness_scenarios"):
            lines.append(f"  Robustness Scenarios: {len(data.get('robustness_scenarios') or [])}")
        adv = data.get("adversarial")
        if isinstance(adv, dict):
            lines.append(
                f"  Adversarial ({adv.get('regime')}): "
                f"worst_case_degradation={adv.get('worst_case_degradation')} "
                f"[formal_certification={adv.get('is_formal_certification')}]"
            )
        return "\n".join(lines)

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
                    lines.append(f"    - [{cause.get('evidence_strength')}] {cause.get('title')}")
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
                        f"    #{item.get('rank')} {item.get('model_name')} ({elig}): score={s_str}"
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
            f"{round(float(overall))}/100" if isinstance(overall, (int, float)) else "INCONCLUSIVE"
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
                        lines.append(f"    - {key}: {dim['score']:.1f}/100 ({dim.get('status')})")
                    else:
                        lines.append(f"    - {key}: unavailable ({dim.get('unavailable_reason')})")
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
        dp = data.get("preparation_outcome")
        if isinstance(dp, dict):
            orig = dp.get("original_summary") or {}
            prep = dp.get("prepared_summary") or {}
            lines.append(
                f"  Data Preparation: mode={dp.get('config', {}).get('mode')}, "
                f"seed={dp.get('random_seed')}, "
                f"rows={orig.get('row_count')}->{prep.get('row_count')}, "
                f"missing={orig.get('missing_cell_count')}->{prep.get('missing_cell_count')}, "
                f"quality={orig.get('data_quality_score')}->{prep.get('data_quality_score')}"
            )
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
    """Render any MetrivaAI result contract or validated dict as readable terminal text."""
    if isinstance(payload, StructuredAuditReport):
        return format_human_from_dict(payload_to_dict(payload))
    if isinstance(payload, StructuredComparisonReport):
        return format_human_from_dict(payload_to_dict(payload))

    if isinstance(payload, MetrivaDomainModel) and hasattr(payload, "summary"):
        base_summary = str(payload.summary())
        data = payload_to_dict(payload)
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

    return format_human_from_dict(payload_to_dict(payload))


__all__ = ["format_human_from_dict", "render_human_report"]
