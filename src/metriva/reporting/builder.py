"""Non-mutating ReportBuilder transforming MetrivaAI result contracts into structured reports."""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from metriva.ai import (
    AdvisorResult,
    ImprovementAdvisorEngine,
    ModelHealthEngine,
    ModelHealthResult,
)
from metriva.ai.inputs import AuditBundle, normalize_audit_bundle
from metriva.comparison.results import ModelComparisonResult
from metriva.core.enums import SeverityLevel, TaskType
from metriva.core.exceptions import ReportingError
from metriva.data_quality.results import DataQualityResult
from metriva.deployment.results import DeploymentAssessmentResult
from metriva.drift.results import DriftResult
from metriva.evaluation.results import EvaluationResult
from metriva.explainability.results import ExplainabilityResult
from metriva.generalization.results import GeneralizationResult
from metriva.reporting.config import ReportConfig
from metriva.reporting.schemas import (
    REPORT_SCHEMA_VERSION,
    ChartSpec,
    ExecutiveSummaryBlock,
    ReportMetadata,
    StructuredAuditReport,
    StructuredComparisonReport,
    VisualizationStatus,
)
from metriva.reporting.serializers import payload_to_dict, redact_sensitive_data
from metriva.robustness.results import PerturbationAnalysisReport, RobustnessResult
from metriva.universal.results import UniversalDomainResult

_CLASSIFICATION_METRIC_ORDER: tuple[str, ...] = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "average_precision",
    "specificity",
    "balanced_accuracy",
    "mcc",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "roc_auc_ovr",
)

_REGRESSION_METRIC_ORDER: tuple[str, ...] = (
    "mae",
    "mse",
    "rmse",
    "r2",
    "mape",
    "explained_variance",
)


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _unavail_chart(
    *,
    chart_id: str,
    chart_type: Any,
    title: str,
    section_id: str,
    reason: str,
    explanation: str = "",
) -> ChartSpec:
    return ChartSpec(
        chart_id=chart_id,
        chart_type=chart_type,
        title=title,
        section_id=section_id,
        status=VisualizationStatus.UNAVAILABLE,
        unavailable_reason=reason,
        explanation=explanation or reason,
    )


def _extract_meta_scalars(report: Any, bundle: AuditBundle) -> dict[str, Any]:
    """Extract clean metadata identifiers without mutating source objects."""
    audit_id = str(uuid4())
    audit_ts: datetime | None = None
    framework = "unknown"
    task_type = "unknown"

    if report is not None:
        for id_attr in (
            "audit_id",
            "testing_id",
            "evaluation_id",
            "analysis_id",
            "drift_id",
            "explanation_id",
        ):
            val = getattr(report, id_attr, None)
            if val is not None:
                audit_id = str(val)
                break
        else:
            if isinstance(report, dict) and report.get("audit_id"):
                audit_id = str(report["audit_id"])

        for ts_attr in (
            "audited_at",
            "tested_at",
            "evaluated_at",
            "analyzed_at",
            "detected_at",
            "explained_at",
        ):
            val = getattr(report, ts_attr, None)
            if isinstance(val, datetime):
                audit_ts = val
                break

        mm = getattr(report, "model_metadata", None) or getattr(report, "model", None)
        if mm is not None:
            fw = getattr(mm, "framework", None)
            framework = getattr(fw, "value", str(fw)) if fw is not None else framework
            tt = getattr(mm, "task_type", None)
            if tt is not None:
                task_type = getattr(tt, "value", str(tt))

    if bundle.evaluation is not None:
        task_type = bundle.evaluation.task_type.value
        if audit_ts is None:
            audit_ts = bundle.evaluation.evaluated_at
        if framework == "unknown" and bundle.evaluation.model_metadata is not None:
            framework = bundle.evaluation.model_metadata.framework.value
    elif bundle.generalization is not None:
        task_type = bundle.generalization.task_type.value
        framework = bundle.generalization.model_metadata.framework.value
        if audit_ts is None:
            audit_ts = bundle.generalization.analyzed_at
    elif bundle.data_quality is not None and audit_ts is None:
        audit_ts = bundle.data_quality.audited_at
    elif bundle.universal is not None:
        if audit_ts is None:
            audit_ts = bundle.universal.audited_at
        if task_type == "unknown" and bundle.universal.task_type is not None:
            task_type = bundle.universal.task_type.value
        if framework == "unknown":
            framework = bundle.universal.framework

    return {
        "audit_id": audit_id,
        "audit_timestamp": audit_ts,
        "framework": framework,
        "task_type": task_type,
        "domain": (bundle.universal.domain.value if bundle.universal is not None else "tabular"),
        "model_name": bundle.model_name or "Unnamed Model",
    }


def _build_health_section(health: ModelHealthResult) -> dict[str, Any]:
    dims: dict[str, dict[str, Any]] = {}
    for key, dim in health.dimension_scores.items():
        dims[key] = {
            "dimension": key,
            "available": dim.available,
            "score": dim.score,
            "status": dim.status.value,
            "configured_weight": dim.configured_weight,
            "effective_weight": dim.effective_weight,
            "weighted_contribution": dim.weighted_contribution,
            "evidence": list(dim.evidence),
            "explanation": dim.explanation,
            "normalization_method": dim.normalization_method,
            "unavailable_reason": dim.unavailable_reason,
        }
    return {
        "available": True,
        "overall_score": health.overall_score,
        "status": health.status.value,
        "evaluated_dimension_count": health.evaluated_dimension_count,
        "total_dimension_count": health.total_dimension_count,
        "score_coverage": health.score_coverage,
        "dimension_weights": health.dimension_weights.normalized(),
        "effective_weights": dict(health.effective_weights),
        "dimensions": dims,
        "missing_dimensions": dict(health.missing_dimensions),
        "main_concerns": list(health.main_concerns),
        "top_recommendations": list(health.top_recommendations),
        "explanation": health.explanation,
        "methodology": health.methodology,
        "warnings": list(health.warnings),
    }


def _build_performance_section(
    ev: EvaluationResult | None,
    execution_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = execution_metadata if isinstance(execution_metadata, dict) else {}
    inf_diag = meta.get("inference_diagnostics")
    if not isinstance(inf_diag, dict):
        inf_diag = None
    audit_mode = str(meta.get("audit_mode") or ("labelled" if ev is not None else "unlabelled"))
    target_col = meta.get("target_column")

    if ev is None:
        unavail_map = (
            dict(inf_diag.get("unavailable_supervised_metrics") or {})
            if isinstance(inf_diag, dict)
            else {}
        )
        return {
            "available": False,
            "audit_mode": audit_mode,
            "target_column": target_col,
            "reason": (
                "Unlabelled audit mode: accuracy, precision, recall, F1, ROC-AUC, and "
                "confusion matrix require ground-truth target labels."
                if isinstance(inf_diag, dict) and inf_diag.get("available")
                else "EvaluationResult was not supplied in the audit payload."
            ),
            "metrics": {},
            "undefined_metrics": unavail_map,
            "unavailable_metrics": unavail_map,
            "inference_diagnostics": inf_diag,
        }

    is_regression = ev.task_type == TaskType.REGRESSION
    preferred_order = _REGRESSION_METRIC_ORDER if is_regression else _CLASSIFICATION_METRIC_ORDER
    ordered_metrics: dict[str, float] = {}
    for mid in preferred_order:
        val = ev.metrics.get(mid)
        if val is not None:
            ordered_metrics[mid] = float(val)
    for mid, val in ev.metrics.items():
        if val is not None and mid not in ordered_metrics:
            ordered_metrics[mid] = float(val)

    cm_block: dict[str, Any] | None = None
    if ev.confusion_matrix is not None:
        cm_block = {
            "labels": list(ev.confusion_matrix.labels),
            "matrix": [list(row) for row in ev.confusion_matrix.matrix],
            "normalized_matrix": ev.confusion_matrix.normalized_matrix,
            "normalization": ev.confusion_matrix.normalization,
        }

    prob_block: dict[str, Any] | None = None
    if ev.probability_summary is not None:
        ps = ev.probability_summary
        prob_block = {
            "available": ps.available,
            "n_classes": ps.n_classes,
            "brier_score": ps.brier_score,
            "log_loss": ps.log_loss,
            "expected_calibration_error": ps.expected_calibration_error,
            "has_calibration_curve": ps.calibration_curve is not None,
            "has_roc_curve": ps.roc_curve is not None,
            "has_pr_curve": ps.pr_curve is not None,
            "roc_curve": ps.roc_curve.model_dump(mode="json") if ps.roc_curve else None,
            "pr_curve": ps.pr_curve.model_dump(mode="json") if ps.pr_curve else None,
            "calibration_curve": (
                ps.calibration_curve.model_dump(mode="json") if ps.calibration_curve else None
            ),
            "unavailable_reason": ps.unavailable_reason,
            "warnings": list(ps.warnings),
        }

    return {
        "available": True,
        "audit_mode": audit_mode,
        "target_column": target_col,
        "task_type": ev.task_type.value,
        "sample_count": ev.sample_count,
        "excluded_sample_count": ev.excluded_sample_count,
        "metrics": ordered_metrics,
        "undefined_metrics": dict(ev.undefined_metrics),
        "unavailable_metrics": dict(ev.undefined_metrics),
        "class_labels": list(ev.class_labels),
        "confusion_matrix": cm_block,
        "probability_summary": prob_block,
        "inference_diagnostics": inf_diag,
        "warnings": list(ev.warnings),
    }


def _build_data_quality_section(dq: DataQualityResult | None) -> dict[str, Any]:
    if dq is None:
        return {
            "available": False,
            "reason": "DataQualityResult was not supplied in the audit payload.",
        }

    constant_cols = sorted(
        set(dq.profile.constant_columns)
        | set(dq.feature_analysis.constant_and_near_constant_features)
    )
    dtype_notes = [
        f"{col.name}: inferred={col.inferred_dtype.value}, raw={col.raw_dtype}"
        for col in dq.profile.columns
        if col.raw_dtype != col.inferred_dtype.value
    ]
    invalid_or_suspect = [
        {
            "category": f.category,
            "severity": f.severity.value,
            "title": f.title,
            "affected_columns": list(f.affected_columns),
            "description": f.description,
        }
        for f in dq.findings
    ]
    leakage_findings = [
        {
            "leakage_type": f.leakage_type.value,
            "severity": f.severity.value,
            "confirmed": f.confirmed,
            "title": f.title,
            "affected_columns": list(f.affected_columns),
            "reason": f.reason,
            "recommended_action": f.recommended_action,
        }
        for f in dq.leakage.findings
    ]
    per_col_missing = [
        {
            "column": col.column,
            "missing_count": col.total_missing_count,
            "missing_pct": col.missing_pct,
            "excessive": col.exceeds_excessive_threshold,
            "critical": col.exceeds_critical_threshold,
        }
        for col in dq.missing_values.columns
        if col.total_missing_count > 0
    ]

    feature_distributions = [
        {
            "name": col.name,
            "inferred_dtype": col.inferred_dtype.value,
            "missing_count": col.missing_count,
            "missing_pct": col.missing_pct,
            "unique_count": col.unique_count,
            "infinite_value_count": col.infinite_value_count,
            "invalid_numeric_count": col.invalid_numeric_count,
            "numeric_stats": (
                col.numeric_stats.model_dump(mode="json")
                if col.numeric_stats is not None
                else None
            ),
            "top_categories": (
                dict(col.categorical_distribution.top_values)
                if col.categorical_distribution is not None
                else None
            ),
        }
        for col in dq.profile.columns[:25]
    ]

    return {
        "available": True,
        "overall_score": dq.score.overall_score,
        "row_count": dq.profile.row_count,
        "column_count": dq.profile.column_count,
        "invalid_values": {
            "infinite_value_count": dq.profile.infinite_value_count,
            "invalid_numeric_count": dq.profile.invalid_numeric_count,
        },
        "feature_distributions": feature_distributions,
        "score_components": {
            k: {
                "available": comp.available,
                "raw_score": comp.raw_score,
                "effective_weight": comp.effective_weight,
                "explanation": comp.explanation,
            }
            for k, comp in dq.score.components.items()
        },
        "missing_values": {
            "overall_missing_pct": dq.missing_values.overall_missing_pct,
            "total_missing_cells": dq.missing_values.total_missing_cells,
            "rows_with_missing_count": dq.missing_values.rows_with_missing_count,
            "rows_with_missing_pct": dq.missing_values.rows_with_missing_pct,
            "excessive_missing_columns": list(dq.missing_values.excessive_missing_columns),
            "per_column": per_col_missing,
        },
        "duplicates": {
            "duplicate_row_count": dq.duplicates.duplicate_row_count,
            "duplicate_row_pct": dq.duplicates.duplicate_row_pct,
            "duplicate_column_groups": [list(g) for g in dq.duplicates.duplicate_column_groups],
        },
        "outliers": {
            "method": dq.outliers.method.value,
            "total_outlier_count": dq.outliers.total_outlier_count,
            "overall_outlier_pct": dq.outliers.overall_outlier_pct,
            "affected_columns": list(dq.outliers.affected_columns),
        },
        "class_imbalance": {
            "applicable": dq.class_imbalance.applicable,
            "majority_to_minority_ratio": dq.class_imbalance.majority_to_minority_ratio,
            "minority_pct": dq.class_imbalance.minority_pct,
            "severity": dq.class_imbalance.severity.value if dq.class_imbalance.severity else None,
            "class_percentages": dict(dq.class_imbalance.class_percentages),
            "unavailable_reason": dq.class_imbalance.unavailable_reason,
        },
        "constant_columns": constant_cols,
        "high_correlation_pairs": [
            {
                "feature_a": p.feature_a,
                "feature_b": p.feature_b,
                "correlation": p.correlation,
            }
            for p in dq.feature_analysis.highly_correlated_pairs
        ],
        "dtype_discrepancies": dtype_notes,
        "findings": invalid_or_suspect,
        "leakage": {
            "finding_count": len(leakage_findings),
            "confirmed_count": sum(1 for item in leakage_findings if item["confirmed"]),
            "train_test_overlap_count": dq.leakage.train_test_overlap_count,
            "temporal_violations_count": dq.leakage.temporal_violations_count,
            "findings": leakage_findings,
        },
        "skipped_checks": dict(dq.skipped_checks),
        "warnings": list(dq.warnings),
    }


def _build_data_preparation_section(
    prep_outcome: Any | None,
    compat_report: Any | None,
) -> dict[str, Any]:
    if prep_outcome is None and compat_report is None:
        return {
            "available": False,
            "reason": "No data preparation or pre-check record was attached to this audit.",
        }
    if prep_outcome is not None and isinstance(prep_outcome, dict):
        return {"available": True, **prep_outcome}
    if prep_outcome is not None:
        dumped = prep_outcome.model_dump(mode="json")
        if compat_report is not None and not dumped.get("compatibility_after"):
            dumped["compatibility_after"] = (
                compat_report
                if isinstance(compat_report, dict)
                else compat_report.model_dump(mode="json")
            )
        return {"available": True, **dumped}
    assert compat_report is not None
    compat_dump = (
        compat_report if isinstance(compat_report, dict) else compat_report.model_dump(mode="json")
    )
    return {
        "available": True,
        "compatibility_after": compat_dump,
        "approved_step_ids": [],
        "rejected_step_ids": [],
        "operations": [],
        "warnings": [],
    }


def _build_generalization_section(gen: GeneralizationResult | None) -> dict[str, Any]:
    if gen is None:
        return {
            "available": False,
            "reason": (
                "GeneralizationResult was not supplied (requires training and validation splits)."
            ),
        }
    gap_info = gen.generalization_gap
    lc = gen.learning_curve
    return {
        "available": True,
        "diagnosis": gen.diagnosis.value,
        "severity": gen.severity.value,
        "confidence": gen.diagnosis_confidence.value,
        "rationale": gen.diagnosis_rationale,
        "primary_metric": gen.primary_metric,
        "training_score": gen.training_score,
        "validation_score": gen.validation_score,
        "generalization_gap": gap_info.generalization_gap if gap_info else None,
        "relative_gap": gap_info.relative_gap if gap_info else None,
        "significant_gap": gap_info.significant_gap if gap_info else False,
        "additional_metric_gaps": {
            k: {
                "train_score": g.train_score,
                "validation_score": g.validation_score,
                "generalization_gap": g.generalization_gap,
                "significant_gap": g.significant_gap,
            }
            for k, g in gen.additional_metric_gaps.items()
        },
        "learning_curve": (
            {
                "supported": lc.supported,
                "executed": lc.executed,
                "reason": lc.reason,
                "metric_id": lc.metric_id,
                "train_trend": lc.train_trend,
                "validation_trend": lc.validation_trend,
                "gap_trend": lc.gap_trend,
                "validation_score_std": lc.validation_score_std,
                "points": [
                    {
                        "train_size": pt.train_size,
                        "train_score": pt.train_score,
                        "validation_score": pt.validation_score,
                        "train_std": pt.train_std,
                        "validation_std": pt.validation_std,
                    }
                    for pt in lc.points
                ],
            }
            if lc is not None
            else {"supported": False, "executed": False, "points": []}
        ),
        "possible_causes": [
            {
                "title": c.title,
                "explanation": c.explanation,
                "evidence_strength": c.evidence_strength.value,
                "is_directly_measured": c.is_directly_measured,
            }
            for c in gen.possible_causes
        ],
        "unsupported_capabilities": dict(gen.unsupported_capabilities),
        "warnings": list(gen.warnings),
    }


def _build_robustness_section(
    rob: RobustnessResult | None,
    pert: PerturbationAnalysisReport | None,
) -> dict[str, Any]:
    if rob is None and pert is None:
        return {
            "available": False,
            "reason": "Neither RobustnessResult nor PerturbationAnalysisReport was supplied.",
        }
    scenarios: list[dict[str, Any]] = []
    if rob is not None:
        for sc in rob.scenarios:
            scenarios.append(
                {
                    "strategy": sc.strategy.value,
                    "intensity": sc.intensity,
                    "applied": sc.applied,
                    "baseline_metric_value": sc.baseline_metric_value,
                    "perturbed_metric_value": sc.perturbed_metric_value,
                    "relative_degradation_pct": sc.relative_degradation_pct,
                    "prediction_consistency": sc.prediction_consistency,
                    "label_flip_rate": sc.label_flip_rate,
                    "scenario_score": sc.scenario_score,
                    "skipped_reason": sc.skipped_reason,
                }
            )
    active_pert = pert or (rob.perturbation_report if rob is not None else None)
    feature_sens: list[dict[str, Any]] = []
    if active_pert is not None:
        feature_sens = [
            {
                "feature": fs.feature,
                "sensitivity_score": fs.sensitivity_score,
                "mean_prediction_consistency": fs.mean_prediction_consistency,
                "max_label_flip_rate": fs.max_label_flip_rate,
                "highly_sensitive": fs.highly_sensitive,
            }
            for fs in active_pert.feature_sensitivities
        ]

    return {
        "available": True,
        "robustness_score": rob.score.overall_score if rob is not None else None,
        "prediction_stability_score": (
            active_pert.prediction_stability_score
            if active_pert is not None
            else (rob.score.prediction_consistency_score if rob is not None else None)
        ),
        "mean_label_flip_rate": active_pert.mean_label_flip_rate if active_pert else None,
        "mean_relative_degradation_pct": (
            rob.score.mean_relative_degradation_pct if rob is not None else None
        ),
        "most_sensitive_features": list(active_pert.most_sensitive_features) if active_pert else [],
        "scenarios": scenarios,
        "feature_sensitivities": feature_sens,
        "skipped_scenarios": (
            dict(rob.skipped_scenarios)
            if rob is not None
            else (dict(active_pert.skipped_scenarios) if active_pert else {})
        ),
        "warnings": (
            list(rob.warnings)
            if rob is not None
            else (list(active_pert.warnings) if active_pert else [])
        ),
    }


def _build_drift_section(drift: DriftResult | None) -> dict[str, Any]:
    if drift is None:
        return {
            "available": False,
            "reason": "DriftResult was not supplied (requires reference and current datasets).",
        }
    return {
        "available": True,
        "drift_severity_score": drift.score.drift_severity_score,
        "stability_score": drift.score.stability_score,
        "dataset_drifted": drift.data_drift.dataset_drifted,
        "tested_feature_count": drift.data_drift.tested_feature_count,
        "drifted_feature_count": drift.data_drift.drifted_feature_count,
        "drifted_feature_share": drift.data_drift.drifted_feature_share,
        "drifted_features": list(drift.data_drift.drifted_features),
        "overall_psi_mean": drift.data_drift.overall_psi_mean,
        "feature_results": [
            {
                "feature": f.feature,
                "dtype": f.dtype,
                "psi": f.psi,
                "js_divergence": f.js_divergence,
                "ks_statistic": f.ks_statistic,
                "chi2_statistic": f.chi2_statistic,
                "p_value": f.p_value,
                "adjusted_p_value": f.adjusted_p_value,
                "drifted": f.drifted,
                "severity": f.severity.value,
                "missing_rate_delta": f.missing_rate_delta,
                "drift_reasons": list(f.drift_reasons),
            }
            for f in drift.data_drift.feature_results
        ],
        "prediction_drift": {
            "available": drift.prediction_drift.available,
            "drifted": drift.prediction_drift.drifted,
            "psi": drift.prediction_drift.psi,
            "ks_statistic": drift.prediction_drift.ks_statistic,
            "p_value": drift.prediction_drift.p_value,
            "class_distribution_reference": dict(
                drift.prediction_drift.class_distribution_reference
            ),
            "class_distribution_current": dict(drift.prediction_drift.class_distribution_current),
            "unavailable_reason": drift.prediction_drift.unavailable_reason,
        },
        "concept_drift": {
            "available": drift.concept_drift.available,
            "concept_drift_suspected": drift.concept_drift.concept_drift_suspected,
            "primary_metric": drift.concept_drift.primary_metric,
            "reference_metric": drift.concept_drift.reference_metric,
            "current_metric": drift.concept_drift.current_metric,
            "performance_degradation": drift.concept_drift.performance_degradation,
            "relative_degradation_pct": drift.concept_drift.relative_degradation_pct,
            "severity": drift.concept_drift.severity.value,
            "unavailable_reason": drift.concept_drift.unavailable_reason,
        },
        "statistical_limitations": list(drift.statistical_limitations),
        "warnings": list(drift.warnings),
    }


def _build_explainability_section(xai: ExplainabilityResult | None) -> dict[str, Any]:
    if xai is None:
        return {
            "available": False,
            "reason": "ExplainabilityResult was not supplied in the audit payload.",
        }
    cap = xai.capability_report
    primary_method = cap.methods_executed[0] if cap.methods_executed else "unavailable"
    primary_origin = (
        cap.method_origins[primary_method].value
        if primary_method in cap.method_origins
        else "unknown"
    )
    return {
        "available": True,
        "methods_executed": list(cap.methods_executed),
        "method_origins": {k: v.value for k, v in cap.method_origins.items()},
        "primary_method": primary_method,
        "primary_origin": primary_origin,
        "shap_available": cap.shap_available,
        "shap_requested": cap.shap_requested,
        "native_feature_importance_supported": cap.native_feature_importance_supported,
        "behavior_summary": xai.behavior_summary,
        "global_importances": [
            {
                "rank": item.rank,
                "feature": item.feature,
                "importance": item.importance,
                "std": item.std,
                "method": item.method,
                "origin": item.origin.value,
            }
            for item in xai.global_importances
        ],
        "local_explanations": [
            {
                "sample_index": loc.sample_index,
                "predicted_value": loc.predicted_value,
                "predicted_probability": loc.predicted_probability,
                "method": loc.method,
                "origin": loc.origin.value,
                "summary": loc.summary,
                "contributions": [
                    {
                        "feature": c.feature,
                        "contribution": c.contribution,
                        "abs_contribution": c.abs_contribution,
                        "origin": c.origin.value,
                    }
                    for c in loc.contributions[:10]
                ],
            }
            for loc in xai.local_explanations[:10]
        ],
        "unsupported_methods": dict(cap.unsupported_methods),
        "limitations": list(xai.limitations),
        "warnings": list(xai.warnings),
    }


def _build_advisor_section(advisor: AdvisorResult) -> dict[str, Any]:
    return {
        "available": True,
        "analyzed_sources": list(advisor.analyzed_sources),
        "provider_used": advisor.provider_used,
        "issues": [
            {
                "issue_id": iss.issue_id,
                "category": iss.category.value,
                "title": iss.title,
                "description": iss.description,
                "severity": iss.severity.value,
                "evidence_strength": iss.evidence_strength.value,
                "source_engine": iss.source_engine,
                "related_metric_or_finding": iss.related_metric_or_finding,
                "observed_evidence": [ev.model_dump(mode="json") for ev in iss.observed_evidence],
                "possible_explanations": list(iss.possible_explanations),
            }
            for iss in advisor.issues
        ],
        "root_causes": [
            {
                "cause_id": rc.cause_id,
                "title": rc.title,
                "description": rc.description,
                "is_confirmed": rc.is_confirmed,
                "evidence_strength": rc.evidence_strength.value,
                "supporting_evidence": list(rc.supporting_evidence),
            }
            for rc in advisor.root_causes
        ],
        "recommendations": [
            {
                "recommendation_id": rec.recommendation_id,
                "rule_id": rec.rule_id,
                "title": rec.title,
                "description": rec.description,
                "category": rec.category.value,
                "priority": rec.priority.value,
                "severity": rec.severity.value,
                "priority_explanation": rec.priority_explanation,
                "why_recommended": rec.why_recommended,
                "supporting_evidence": list(rec.supporting_evidence),
                "suggested_action": rec.suggested_action,
                "expected_benefit": rec.expected_benefit,
                "implementation_difficulty": rec.implementation_difficulty.value,
                "source_engine": rec.source_engine,
            }
            for rec in advisor.recommendations
        ],
        "warnings": list(advisor.warnings),
    }


def _build_deployment_section(
    bundle: AuditBundle,
    *,
    deployment_assessment: DeploymentAssessmentResult | None = None,
) -> dict[str, Any]:
    if deployment_assessment is not None:
        dep_res = deployment_assessment
        ss = dep_res.latency.single_sample
        bs = dep_res.latency.batch
        res = dep_res.resources
        mean_lat = ss.mean_ms if ss is not None else (bs.mean_ms if bs is not None else None)
        p95_lat = (
            ss.p95_ms
            if ss is not None and ss.p95_ms is not None
            else (bs.p95_ms if bs is not None else None)
        )
        p99_lat = (
            bs.p99_ms
            if bs is not None and bs.p99_ms is not None
            else (ss.p99_ms if ss is not None else None)
        )
        mem_val = res.memory.peak_rss_mb or res.memory.rss_after_mb
        if mem_val is None and res.memory.tracemalloc_peak_kb is not None:
            mem_val = round(float(res.memory.tracemalloc_peak_kb) / 1024.0, 3)
        throughput_val = (
            dep_res.throughput.batch_samples_per_sec
            if dep_res.throughput.batch_samples_per_sec is not None
            else dep_res.throughput.single_samples_per_sec
        )
        return {
            "available": True,
            "source": "phase_13_deployment_assessment",
            "model_name": dep_res.model_name,
            "framework": dep_res.framework,
            "readiness_score": dep_res.readiness_score,
            "readiness_status": dep_res.readiness_status.value,
            "score_coverage": dep_res.score_coverage,
            "evaluated_dimension_count": dep_res.evaluated_dimension_count,
            "total_dimension_count": dep_res.total_dimension_count,
            "diagnosis_rationale": dep_res.diagnosis_rationale,
            "mean_latency_ms": mean_lat,
            "p95_latency_ms": p95_lat,
            "p99_latency_ms": p99_lat,
            "throughput_samples_per_sec": throughput_val,
            "memory_mb": mem_val,
            "artifact_size_mb": dep_res.artifact.size_mb,
            "batch_size": bs.sample_count if bs is not None else 0,
            "dataset_sample_count": (
                dep_res.throughput.batch_sample_count or dep_res.throughput.single_sample_count or 0
            ),
            "single_sample_latency": ss.model_dump(mode="json") if ss else None,
            "batch_latency": bs.model_dump(mode="json") if bs else None,
            "cold_start_ms": dep_res.latency.cold_start_ms,
            "single_throughput_samples_per_sec": dep_res.throughput.single_samples_per_sec,
            "batch_throughput_samples_per_sec": dep_res.throughput.batch_samples_per_sec,
            "batch_sweep": dep_res.batch_sweep.model_dump(mode="json"),
            "concurrency": dep_res.concurrency.model_dump(mode="json"),
            "artifact": dep_res.artifact.model_dump(mode="json"),
            "compatibility": dep_res.environment.model_dump(mode="json"),
            "constraint_results": [c.model_dump(mode="json") for c in dep_res.constraint_results],
            "soft_preference_results": [
                c.model_dump(mode="json") for c in dep_res.soft_preference_results
            ],
            "dimension_scores": {
                k: v.model_dump(mode="json") for k, v in dep_res.dimension_scores.items()
            },
            "bottleneck_findings": [b.model_dump(mode="json") for b in dep_res.bottleneck_findings],
            "recommendations": [r.model_dump(mode="json") for r in dep_res.recommendations],
            "resources": {
                "process_rss_mb": res.memory.peak_rss_mb or res.memory.rss_after_mb,
                "rss_delta_mb": res.memory.rss_delta_mb,
                "tracemalloc_peak_kb": res.memory.tracemalloc_peak_kb,
                "memory_measurement_method": res.memory.measurement_method,
                "cpu_utilization_pct": res.cpu.cpu_utilization_pct,
                "cpu_count": res.cpu.cpu_count,
                "gpu_available": res.gpu.gpu_available,
                "gpu_used_by_model": res.gpu.gpu_used_by_model,
                "gpu_measured": res.gpu.gpu_measured,
                "gpu_device_name": res.gpu.device_name,
                "artifact_size_mb": dep_res.artifact.size_mb,
            },
            "environment": dep_res.environment.environment.model_dump(mode="json"),
            "limitations": list(dep_res.latency.limitations)
            + list(res.memory.limitations)
            + list(res.gpu.limitations),
            "warnings": list(dep_res.warnings),
        }

    bench = bundle.benchmark
    if bench is None or not bench.executed:
        return {
            "available": False,
            "reason": "ModelBenchmarkResult was not executed or supplied in the audit payload.",
        }
    ss = bench.single_sample_latency
    bs = bench.batch_latency
    bench_res = bench.resources
    mean_lat = ss.mean_ms if ss is not None else (bs.mean_ms if bs is not None else None)
    p95_lat = (
        ss.p95_ms
        if ss is not None and ss.p95_ms is not None
        else (bs.p95_ms if bs is not None else None)
    )
    p99_lat = bs.p99_ms if bs is not None and bs.p99_ms is not None else (ss.p99_ms if ss else None)
    mem_val = bench_res.process_rss_mb
    if mem_val is None and bench_res.tracemalloc_peak_kb is not None:
        mem_val = round(float(bench_res.tracemalloc_peak_kb) / 1024.0, 3)
    throughput_val = (
        bench.batch_throughput_samples_per_sec
        if bench.batch_throughput_samples_per_sec is not None
        else bench.single_throughput_samples_per_sec
    )
    return {
        "available": True,
        "model_name": bench.model_name,
        "framework": bench.framework,
        "readiness_status": "inconclusive",
        "readiness_score": None,
        "diagnosis_rationale": (
            "Benchmark latencies measured; full constraint readiness checks were not enabled."
        ),
        "mean_latency_ms": mean_lat,
        "p95_latency_ms": p95_lat,
        "p99_latency_ms": p99_lat,
        "throughput_samples_per_sec": throughput_val,
        "memory_mb": mem_val,
        "artifact_size_mb": bench_res.artifact_size_mb,
        "batch_size": bench.batch_size,
        "dataset_sample_count": bench.dataset_sample_count,
        "single_sample_latency": ss.model_dump(mode="json") if ss else None,
        "batch_latency": bs.model_dump(mode="json") if bs else None,
        "single_throughput_samples_per_sec": bench.single_throughput_samples_per_sec,
        "batch_throughput_samples_per_sec": bench.batch_throughput_samples_per_sec,
        "resources": bench_res.model_dump(mode="json"),
        "environment": bench.environment.model_dump(mode="json"),
        "limitations": list(bench.limitations),
        "warnings": list(bench.warnings),
    }


def _build_limitations_section(
    bundle: AuditBundle,
    advisor: AdvisorResult,
    health: ModelHealthResult,
    perf: dict[str, Any],
    dq: dict[str, Any],
    gen: dict[str, Any],
    rob: dict[str, Any],
    drift: dict[str, Any],
    xai: dict[str, Any],
    deploy: dict[str, Any],
) -> dict[str, Any]:
    missing_inputs: dict[str, str] = {}
    for name, sec in (
        ("evaluation", perf),
        ("data_quality", dq),
        ("generalization", gen),
        ("robustness", rob),
        ("drift", drift),
        ("explainability", xai),
        ("deployment_benchmark", deploy),
    ):
        if not sec.get("available"):
            missing_inputs[name] = str(sec.get("reason") or "Not supplied.")

    inconclusive: list[str] = []
    if health.overall_score is None:
        inconclusive.append(health.explanation)
    if gen.get("available") and gen.get("diagnosis") == "inconclusive":
        inconclusive.append(
            str(gen.get("rationale") or "Generalization diagnosis is inconclusive.")
        )

    warnings: list[str] = []
    for src_w in (
        health.warnings,
        advisor.warnings,
        perf.get("warnings", []),
        dq.get("warnings", []),
        gen.get("warnings", []),
        rob.get("warnings", []),
        drift.get("warnings", []),
        xai.get("warnings", []),
        deploy.get("warnings", []),
    ):
        if isinstance(src_w, list):
            for w in src_w:
                if w not in warnings:
                    warnings.append(str(w))

    framework_limits: list[str] = []
    for item in (
        *(xai.get("limitations", []) if isinstance(xai.get("limitations"), list) else []),
        *(
            drift.get("statistical_limitations", [])
            if isinstance(drift.get("statistical_limitations"), list)
            else []
        ),
        *(deploy.get("limitations", []) if isinstance(deploy.get("limitations"), list) else []),
    ):
        if item not in framework_limits:
            framework_limits.append(str(item))

    xai_unsup = xai.get("unsupported_methods")
    gen_unsup = gen.get("unsupported_capabilities")
    return {
        "missing_inputs": missing_inputs,
        "skipped_checks": dict(bundle.skipped_checks),
        "unsupported_tests": {
            **dict(bundle.unsupported_checks),
            **(xai_unsup if isinstance(xai_unsup, dict) else {}),
            **(gen_unsup if isinstance(gen_unsup, dict) else {}),
        },
        "failed_checks": dict(bundle.failed_checks),
        "framework_limitations": framework_limits,
        "inconclusive_findings": inconclusive,
        "warnings": warnings,
    }


def _build_audit_charts(
    *,
    health: ModelHealthResult,
    perf: dict[str, Any],
    dq: dict[str, Any],
    gen: dict[str, Any],
    rob: dict[str, Any],
    drift: dict[str, Any],
    xai: dict[str, Any],
    deploy: dict[str, Any],
    advisor: AdvisorResult,
) -> list[ChartSpec]:
    charts: list[ChartSpec] = []

    # 1. Health Score Gauge
    if health.overall_score is not None:
        charts.append(
            ChartSpec(
                chart_id="health_gauge",
                chart_type="gauge",
                title="Overall Model Health Score",
                section_id="health",
                value=float(health.overall_score),
                min_value=0.0,
                max_value=100.0,
                thresholds={"poor": 30.0, "moderate": 50.0, "good": 70.0, "excellent": 85.0},
                explanation=health.explanation,
                metadata={
                    "status": health.status.value,
                    "coverage_pct": round(health.score_coverage * 100.0, 1),
                },
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="health_gauge",
                chart_type="gauge",
                title="Overall Model Health Score",
                section_id="health",
                reason=health.explanation,
            )
        )

    # 2. Health Dimension Bars
    dim_labels: list[str] = []
    dim_vals: list[float | None] = []
    dim_statuses: list[str] = []
    for k, dim in health.dimension_scores.items():
        dim_labels.append(k.replace("_", " ").title())
        dim_vals.append(float(dim.score) if dim.available and dim.score is not None else None)
        dim_statuses.append(dim.status.value if dim.available else "unavailable")
    if any(v is not None for v in dim_vals):
        charts.append(
            ChartSpec(
                chart_id="health_dimensions",
                chart_type="bar",
                title="Model Health Dimensions (0-100)",
                section_id="health",
                x_label="Dimension",
                y_label="Score (0-100)",
                min_value=0.0,
                max_value=100.0,
                labels=dim_labels,
                series=[
                    {
                        "name": "Dimension Score",
                        "values": dim_vals,
                        "statuses": dim_statuses,
                    }
                ],
                legend=["Evaluated dimensions (unavailable dimensions omitted cleanly)"],
                explanation=(
                    "Missing dimensions are explicitly labeled unavailable rather than zero."
                ),
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="health_dimensions",
                chart_type="bar",
                title="Model Health Dimensions (0-100)",
                section_id="health",
                reason="No health dimensions were measurable from supplied payload.",
            )
        )

    # 3. Confusion Matrix Heatmap
    cm = perf.get("confusion_matrix") if perf.get("available") else None
    if isinstance(cm, dict) and cm.get("matrix") and cm.get("labels"):
        charts.append(
            ChartSpec(
                chart_id="confusion_matrix",
                chart_type="heatmap",
                title="Confusion Matrix",
                section_id="performance",
                x_label="Predicted Label",
                y_label="True Label",
                matrix=[[float(cell) for cell in row] for row in cm["matrix"]],
                matrix_labels=[str(lbl) for lbl in cm["labels"]],
                explanation="Cell counts comparing true class labels against predicted labels.",
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="confusion_matrix",
                chart_type="heatmap",
                title="Confusion Matrix",
                section_id="performance",
                reason="Confusion matrix unavailable for this task or evaluation payload.",
            )
        )

    # 4 & 5. ROC Curve & Precision-Recall Curve
    prob = perf.get("probability_summary") if perf.get("available") else None
    roc = prob.get("roc_curve") if isinstance(prob, dict) else None
    if isinstance(roc, dict) and roc.get("x_values") and roc.get("y_values"):
        auc_v = roc.get("area_under_curve")
        charts.append(
            ChartSpec(
                chart_id="roc_curve",
                chart_type="line",
                title=f"ROC Curve (AUC = {auc_v:.3f})" if isinstance(auc_v, float) else "ROC Curve",
                section_id="performance",
                x_label="False Positive Rate",
                y_label="True Positive Rate",
                min_value=0.0,
                max_value=1.0,
                series=[
                    {
                        "name": "ROC Curve",
                        "x": roc["x_values"],
                        "y": roc["y_values"],
                    },
                    {"name": "Random Baseline", "x": [0.0, 1.0], "y": [0.0, 1.0], "dashed": True},
                ],
                legend=["Model ROC", "Random Baseline"],
                explanation=(
                    "True Positive Rate vs False Positive Rate across probability thresholds."
                ),
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="roc_curve",
                chart_type="line",
                title="ROC Curve",
                section_id="performance",
                reason=(
                    "ROC curve unavailable: requires binary probability predictions "
                    "across both classes."
                ),
            )
        )

    pr = prob.get("pr_curve") if isinstance(prob, dict) else None
    if isinstance(pr, dict) and pr.get("x_values") and pr.get("y_values"):
        ap_v = pr.get("area_under_curve")
        charts.append(
            ChartSpec(
                chart_id="pr_curve",
                chart_type="line",
                title=(
                    f"Precision-Recall Curve (AP = {ap_v:.3f})"
                    if isinstance(ap_v, float)
                    else "Precision-Recall Curve"
                ),
                section_id="performance",
                x_label="Recall",
                y_label="Precision",
                min_value=0.0,
                max_value=1.0,
                series=[{"name": "Precision-Recall", "x": pr["x_values"], "y": pr["y_values"]}],
                legend=["Precision-Recall Curve"],
                explanation="Precision vs Recall trade-off across probability thresholds.",
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="pr_curve",
                chart_type="line",
                title="Precision-Recall Curve",
                section_id="performance",
                reason=(
                    "Precision-Recall curve unavailable: requires binary probability predictions."
                ),
            )
        )

    # 6. Train vs Validation Performance
    if (
        gen.get("available")
        and _is_finite_number(gen.get("training_score"))
        and _is_finite_number(gen.get("validation_score"))
    ):
        metric_name = str(gen.get("primary_metric") or "score")
        charts.append(
            ChartSpec(
                chart_id="train_vs_validation",
                chart_type="grouped_bar",
                title=f"Training vs Validation Performance ({metric_name})",
                section_id="generalization",
                x_label="Split",
                y_label=metric_name,
                labels=[metric_name],
                series=[
                    {"name": "Training", "values": [float(gen["training_score"])]},
                    {"name": "Validation / Test", "values": [float(gen["validation_score"])]},
                ],
                legend=["Training", "Validation / Test"],
                explanation=(
                    f"Diagnosis: {gen.get('diagnosis')} | Gap: {gen.get('generalization_gap')}"
                ),
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="train_vs_validation",
                chart_type="grouped_bar",
                title="Training vs Validation Performance",
                section_id="generalization",
                reason=(
                    "Requires GeneralizationResult with measured training and validation scores."
                ),
            )
        )

    # 7. Learning Curves
    lc = gen.get("learning_curve") if gen.get("available") else None
    pts = lc.get("points", []) if isinstance(lc, dict) and lc.get("executed") else []
    valid_pts = [
        p
        for p in pts
        if _is_finite_number(p.get("train_score")) and _is_finite_number(p.get("validation_score"))
    ]
    if isinstance(lc, dict) and valid_pts:
        charts.append(
            ChartSpec(
                chart_id="learning_curves",
                chart_type="line",
                title=f"Learning Curve ({lc.get('metric_id', 'score')})",
                section_id="generalization",
                x_label="Training Subset Size",
                y_label=str(lc.get("metric_id", "Score")),
                series=[
                    {
                        "name": "Training Score",
                        "x": [int(p["train_size"]) for p in valid_pts],
                        "y": [float(p["train_score"]) for p in valid_pts],
                    },
                    {
                        "name": "Validation Score",
                        "x": [int(p["train_size"]) for p in valid_pts],
                        "y": [float(p["validation_score"]) for p in valid_pts],
                    },
                ],
                legend=["Training Score", "Validation Score"],
                explanation=(
                    f"Train trend: {lc.get('train_trend')} | "
                    f"Validation trend: {lc.get('validation_trend')}"
                ),
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="learning_curves",
                chart_type="line",
                title="Learning Curves",
                section_id="generalization",
                reason="Learning curve points were not computed or supported for this model.",
            )
        )

    # 8. Data Quality Component Scores & Issue Distribution
    if dq.get("available") and isinstance(dq.get("score_components"), dict):
        comps: dict[str, float] = {}
        for k, comp in dq["score_components"].items():
            if not isinstance(comp, dict) or not comp.get("available"):
                continue
            raw_sc = comp.get("raw_score")
            if raw_sc is not None and _is_finite_number(raw_sc):
                comps[str(k)] = float(raw_sc)
        if comps:
            charts.append(
                ChartSpec(
                    chart_id="data_quality_issues",
                    chart_type="bar",
                    title="Data Quality Sub-Scores (0-100)",
                    section_id="data_quality",
                    x_label="Quality Dimension",
                    y_label="Score (0-100)",
                    min_value=0.0,
                    max_value=100.0,
                    labels=[k.replace("_", " ").title() for k in comps],
                    series=[
                        {"name": "Component Score", "values": [float(v) for v in comps.values()]}
                    ],
                    legend=["Data quality dimensions"],
                    explanation=f"Overall Data Quality Score: {dq.get('overall_score')}/100.",
                )
            )
        else:
            charts.append(
                _unavail_chart(
                    chart_id="data_quality_issues",
                    chart_type="bar",
                    title="Data Quality Sub-Scores",
                    section_id="data_quality",
                    reason="No finite data quality component scores available.",
                )
            )
    else:
        charts.append(
            _unavail_chart(
                chart_id="data_quality_issues",
                chart_type="bar",
                title="Data Quality Sub-Scores",
                section_id="data_quality",
                reason="DataQualityResult was not supplied.",
            )
        )

    # 9. Missing Values Visualization
    miss_cols = dq.get("missing_values", {}).get("per_column", []) if dq.get("available") else []
    if miss_cols:
        top_miss = sorted(miss_cols, key=lambda c: float(c.get("missing_pct", 0.0)), reverse=True)[
            :15
        ]
        charts.append(
            ChartSpec(
                chart_id="missing_values",
                chart_type="bar",
                title="Missing Value Share by Column (%)",
                section_id="data_quality",
                x_label="Column",
                y_label="Missing %",
                min_value=0.0,
                max_value=100.0,
                labels=[str(c["column"]) for c in top_miss],
                series=[
                    {
                        "name": "Missing %",
                        "values": [round(float(c["missing_pct"]) * 100.0, 2) for c in top_miss],
                    }
                ],
                legend=["Column missing percentage"],
                explanation="Columns with non-zero missing cells ordered by highest missingness.",
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="missing_values",
                chart_type="bar",
                title="Missing Value Share by Column (%)",
                section_id="data_quality",
                reason=(
                    "Dataset has zero missing values across all columns."
                    if dq.get("available")
                    else "DataQualityResult was not supplied."
                ),
            )
        )

    # 10. Feature Importance Chart (honest method labeling!)
    imp_entries = xai.get("global_importances", []) if xai.get("available") else []
    if imp_entries:
        top_imp = imp_entries[:15]
        method_lbl = str(xai.get("primary_method", "importance"))
        charts.append(
            ChartSpec(
                chart_id="feature_importance",
                chart_type="bar",
                title=f"Top Feature Importances ({method_lbl})",
                section_id="explainability",
                x_label="Feature",
                y_label="Importance Score",
                labels=[str(item["feature"]) for item in top_imp],
                series=[
                    {"name": method_lbl, "values": [float(item["importance"]) for item in top_imp]}
                ],
                legend=[f"Method: {method_lbl} ({xai.get('primary_origin')})"],
                explanation=f"Computed via {method_lbl} ({xai.get('primary_origin')}).",
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="feature_importance",
                chart_type="bar",
                title="Top Feature Importances",
                section_id="explainability",
                reason="ExplainabilityResult or global importances unavailable.",
            )
        )

    # 11. Drift Distribution Comparison
    f_drift = drift.get("feature_results", []) if drift.get("available") else []
    psi_items = [item for item in f_drift if _is_finite_number(item.get("psi"))]
    if psi_items:
        top_psi = sorted(psi_items, key=lambda r: float(r["psi"]), reverse=True)[:15]
        charts.append(
            ChartSpec(
                chart_id="drift_distribution",
                chart_type="bar",
                title="Feature Drift Severity (PSI)",
                section_id="drift",
                x_label="Feature",
                y_label="PSI",
                labels=[str(item["feature"]) for item in top_psi],
                series=[
                    {
                        "name": "Population Stability Index (PSI)",
                        "values": [float(item["psi"]) for item in top_psi],
                    }
                ],
                legend=["Feature PSI (higher indicates larger shift vs reference)"],
                explanation=(
                    f"Dataset drifted={drift.get('dataset_drifted')}; "
                    f"drifted features={drift.get('drifted_feature_count')}/"
                    f"{drift.get('tested_feature_count')}."
                ),
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="drift_distribution",
                chart_type="bar",
                title="Feature Drift Severity (PSI)",
                section_id="drift",
                reason="Requires DriftResult with PSI feature drift statistics.",
            )
        )

    # 12. Robustness Under Perturbation
    scenarios = rob.get("scenarios", []) if rob.get("available") else []
    applied_sc = [
        s for s in scenarios if s.get("applied") and _is_finite_number(s.get("scenario_score"))
    ]
    if applied_sc:
        charts.append(
            ChartSpec(
                chart_id="robustness_perturbation",
                chart_type="bar",
                title="Robustness Scenario Scores (0-100)",
                section_id="robustness",
                x_label="Perturbation Scenario",
                y_label="Scenario Score (0-100)",
                min_value=0.0,
                max_value=100.0,
                labels=[f"{s['strategy']} ({s['intensity']})" for s in applied_sc[:15]],
                series=[
                    {
                        "name": "Scenario Score",
                        "values": [float(s["scenario_score"]) for s in applied_sc[:15]],
                    }
                ],
                legend=["Higher score indicates greater resistance to perturbation"],
                explanation=f"Overall robustness score: {rob.get('robustness_score')}/100.",
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="robustness_perturbation",
                chart_type="bar",
                title="Robustness Scenario Scores (0-100)",
                section_id="robustness",
                reason="No applied robustness scenario scores available.",
            )
        )

    # 13. Prediction Latency
    if deploy.get("available"):
        lat_labels: list[str] = []
        lat_vals: list[float] = []
        for tag, blk in (
            ("Single Mean", (deploy.get("single_sample_latency") or {}).get("mean_ms")),
            ("Single P95", (deploy.get("single_sample_latency") or {}).get("p95_ms")),
            ("Batch Mean", (deploy.get("batch_latency") or {}).get("mean_ms")),
            ("Batch P95", (deploy.get("batch_latency") or {}).get("p95_ms")),
            ("Batch P99", (deploy.get("batch_latency") or {}).get("p99_ms")),
        ):
            if blk is not None and _is_finite_number(blk):
                lat_labels.append(tag)
                lat_vals.append(float(blk))
        if lat_vals:
            charts.append(
                ChartSpec(
                    chart_id="prediction_latency",
                    chart_type="bar",
                    title="Inference Latency Profile (ms)",
                    section_id="deployment",
                    x_label="Measurement",
                    y_label="Latency (ms)",
                    min_value=0.0,
                    labels=lat_labels,
                    series=[{"name": "Latency (ms)", "values": lat_vals}],
                    legend=["Lower latency indicates faster inference"],
                    explanation="Measured monotonic inference latencies across single/batch runs.",
                )
            )
        else:
            charts.append(
                _unavail_chart(
                    chart_id="prediction_latency",
                    chart_type="bar",
                    title="Inference Latency Profile (ms)",
                    section_id="deployment",
                    reason="Benchmark executed without finite latency measurements.",
                )
            )
    else:
        charts.append(
            _unavail_chart(
                chart_id="prediction_latency",
                chart_type="bar",
                title="Inference Latency Profile (ms)",
                section_id="deployment",
                reason="Deployment benchmark was not executed.",
            )
        )

    # 13b. Phase 13 Batch Sweep & Deployment Readiness Dimensions (when supplied)
    sweep_blk = deploy.get("batch_sweep") or {}
    sweep_entries = [
        e
        for e in (sweep_blk.get("entries") or [])
        if isinstance(e, dict)
        and e.get("succeeded")
        and _is_finite_number(e.get("samples_per_sec"))
    ]
    if sweep_entries:
        charts.append(
            ChartSpec(
                chart_id="batch_sweep_throughput",
                chart_type="line",
                title="Batch Size Scaling — Throughput (samples/s)",
                section_id="deployment",
                x_label="Batch Size",
                y_label="Throughput (samples/s)",
                min_value=0.0,
                labels=[str(e["effective_batch_size"]) for e in sweep_entries],
                series=[
                    {
                        "name": "Samples/sec",
                        "values": [float(e["samples_per_sec"]) for e in sweep_entries],
                    }
                ],
                legend=[f"Optimal batch size: {sweep_blk.get('optimal_throughput_batch_size')}"],
                explanation="Measured inference throughput scaling across tested batch sizes.",
            )
        )

    dep_dims = deploy.get("dimension_scores") or {}
    avail_dep_dims = [
        (k, d)
        for k, d in dep_dims.items()
        if isinstance(d, dict) and d.get("available") and _is_finite_number(d.get("score"))
    ]
    if avail_dep_dims:
        charts.append(
            ChartSpec(
                chart_id="deployment_readiness_dimensions",
                chart_type="bar",
                title="Deployment Readiness Dimension Scores (0-100)",
                section_id="deployment",
                x_label="Readiness Dimension",
                y_label="Score (0-100)",
                min_value=0.0,
                max_value=100.0,
                labels=[k.replace("_", " ").title() for k, _ in avail_dep_dims],
                series=[
                    {
                        "name": "Readiness Dimension Score",
                        "values": [float(d["score"]) for _, d in avail_dep_dims],
                    }
                ],
                legend=["Normalized operational readiness sub-scores"],
                explanation=(
                    f"Overall Readiness Score: {deploy.get('readiness_score')} "
                    f"({deploy.get('readiness_status')})."
                ),
            )
        )

    # 14. Recommendation Priority Distribution
    prio_counts: Counter[str] = Counter(r.priority.value for r in advisor.recommendations)
    if advisor.recommendations:
        tiers = ["critical", "high", "medium", "low", "informational"]
        charts.append(
            ChartSpec(
                chart_id="recommendation_priority",
                chart_type="bar",
                title="Recommendations by Priority Tier",
                section_id="advisor",
                x_label="Priority",
                y_label="Count",
                min_value=0.0,
                labels=[t.upper() for t in tiers],
                series=[
                    {
                        "name": "Recommendation Count",
                        "values": [float(prio_counts.get(t, 0)) for t in tiers],
                    }
                ],
                legend=["Actionable recommendation counts"],
                explanation=f"Total prioritized recommendations: {len(advisor.recommendations)}.",
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="recommendation_priority",
                chart_type="bar",
                title="Recommendations by Priority Tier",
                section_id="advisor",
                reason="Zero actionable recommendations were generated.",
            )
        )

    # 15. Metrics Comparison (actual evaluated metrics)
    eval_metrics = perf.get("metrics") if perf.get("available") else None
    if isinstance(eval_metrics, dict) and eval_metrics:
        finite_items = [
            (str(k), float(v))
            for k, v in eval_metrics.items()
            if _is_finite_number(v)
        ][:12]
        if finite_items:
            all_unit = all(0.0 <= val <= 1.0 for _, val in finite_items)
            charts.append(
                ChartSpec(
                    chart_id="metrics_comparison",
                    chart_type="bar",
                    title="Metrics Comparison",
                    section_id="performance",
                    x_label="Metric",
                    y_label="Score" if not all_unit else "Score (0-1)",
                    min_value=0.0 if all_unit else None,
                    max_value=1.0 if all_unit else None,
                    labels=[k for k, _ in finite_items],
                    series=[{"name": "Evaluated Score", "values": [v for _, v in finite_items]}],
                    legend=["Measured evaluation metrics"],
                    explanation=(
                        "Side-by-side comparison of computed supervised evaluation metrics."
                    ),
                )
            )
        else:
            charts.append(
                _unavail_chart(
                    chart_id="metrics_comparison",
                    chart_type="bar",
                    title="Metrics Comparison",
                    section_id="performance",
                    reason="No finite evaluation metrics available.",
                )
            )
    else:
        charts.append(
            _unavail_chart(
                chart_id="metrics_comparison",
                chart_type="bar",
                title="Metrics Comparison",
                section_id="performance",
                reason=(
                    "Unavailable in unlabelled audit mode: requires ground-truth target labels."
                    if perf.get("audit_mode") == "unlabelled"
                    else "Evaluation metrics unavailable."
                ),
            )
        )

    # 16. Prediction Distribution (Mode A & Mode B)
    inf_diag = perf.get("inference_diagnostics")
    pred_dist = inf_diag.get("prediction_distribution") if isinstance(inf_diag, dict) else None
    if (
        isinstance(pred_dist, dict)
        and pred_dist.get("kind") == "discrete"
        and pred_dist.get("counts")
    ):
        cnts = list(pred_dist["counts"])[:20]
        sample_cnt = inf_diag.get("sample_count", 0) if isinstance(inf_diag, dict) else 0
        charts.append(
            ChartSpec(
                chart_id="prediction_distribution",
                chart_type="bar",
                title="Prediction Class Distribution",
                section_id="performance",
                x_label="Predicted Class",
                y_label="Sample Count",
                min_value=0.0,
                labels=[str(c["label"]) for c in cnts],
                series=[
                    {
                        "name": "Predicted Count",
                        "values": [float(c["count"]) for c in cnts],
                    }
                ],
                legend=["Predicted class frequency"],
                explanation=f"Distribution of predicted classes across {sample_cnt} samples.",
                metadata={
                    "kind": "discrete",
                    "proportions": [float(c["proportion"]) for c in cnts],
                },
            )
        )
    elif (
        isinstance(pred_dist, dict)
        and pred_dist.get("kind") == "continuous"
        and pred_dist.get("bins")
    ):
        bins = list(pred_dist["bins"])
        sample_cnt = inf_diag.get("sample_count", 0) if isinstance(inf_diag, dict) else 0
        charts.append(
            ChartSpec(
                chart_id="prediction_distribution",
                chart_type="bar",
                title="Prediction Value Distribution",
                section_id="performance",
                x_label="Predicted Value Range",
                y_label="Sample Count",
                min_value=0.0,
                labels=[str(b["range"]) for b in bins],
                series=[{"name": "Predicted Count", "values": [float(b["count"]) for b in bins]}],
                legend=["Binned model output distribution"],
                explanation=f"Histogram of numeric model predictions across {sample_cnt} samples.",
                metadata={"kind": "continuous", "summary": pred_dist.get("summary") or {}},
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="prediction_distribution",
                chart_type="bar",
                title="Prediction Distribution",
                section_id="performance",
                reason="Model prediction distribution was not recorded for this audit.",
            )
        )

    # 17. Confidence Distribution (Mode A & Mode B when predict_proba is available)
    conf_dist = inf_diag.get("confidence_distribution") if isinstance(inf_diag, dict) else None
    if isinstance(conf_dist, dict) and conf_dist.get("available") and conf_dist.get("bins"):
        cbins = list(conf_dist["bins"])
        charts.append(
            ChartSpec(
                chart_id="confidence_distribution",
                chart_type="bar",
                title="Prediction Confidence Distribution",
                section_id="performance",
                x_label="Max Probability Bin",
                y_label="Sample Count",
                min_value=0.0,
                labels=[str(b["range"]) for b in cbins],
                series=[{"name": "Samples", "values": [float(b["count"]) for b in cbins]}],
                legend=["Maximum predicted class probability"],
                explanation=(
                    f"Mean confidence: {float(conf_dist.get('mean_confidence') or 0.0) * 100:.1f}% "
                    f"(median: {float(conf_dist.get('median_confidence') or 0.0) * 100:.1f}%)."
                ),
                metadata={
                    "mean_confidence": conf_dist.get("mean_confidence"),
                    "median_confidence": conf_dist.get("median_confidence"),
                    "low_confidence_share": conf_dist.get("low_confidence_share"),
                },
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="confidence_distribution",
                chart_type="bar",
                title="Prediction Confidence Distribution",
                section_id="performance",
                reason=(
                    str(conf_dist.get("reason"))
                    if isinstance(conf_dist, dict) and conf_dist.get("reason")
                    else "Confidence distribution unavailable (requires probability estimates)."
                ),
            )
        )

    # 18. Data Quality Overview (Missing, Duplicates, Outliers, Invalid, Data Health)
    if dq.get("available"):
        miss_pct = float((dq.get("missing_values") or {}).get("overall_missing_pct") or 0.0) * 100.0
        dup_pct = float((dq.get("duplicates") or {}).get("duplicate_row_pct") or 0.0) * 100.0
        out_pct = float((dq.get("outliers") or {}).get("overall_outlier_pct") or 0.0) * 100.0
        inv_blk = dq.get("invalid_values") or {}
        tot_rows = max(1, int(dq.get("row_count") or 1))
        tot_cols = max(1, int(dq.get("column_count") or 1))
        inv_cnt = int(inv_blk.get("infinite_value_count") or 0) + int(
            inv_blk.get("invalid_numeric_count") or 0
        )
        inv_pct = min(100.0, (inv_cnt / (tot_rows * tot_cols)) * 100.0)
        charts.append(
            ChartSpec(
                chart_id="data_quality_overview",
                chart_type="bar",
                title="Data Quality Anomaly Rates (%)",
                section_id="data_quality",
                x_label="Quality Indicator",
                y_label="Share (%)",
                min_value=0.0,
                max_value=100.0,
                labels=["Missing Cells %", "Duplicate Rows %", "Outlier Rate %", "Invalid / Inf %"],
                series=[
                    {
                        "name": "Observed Rate (%)",
                        "values": [
                            round(miss_pct, 2),
                            round(dup_pct, 2),
                            round(out_pct, 2),
                            round(inv_pct, 2),
                        ],
                    }
                ],
                legend=["Measured dataset anomaly rates (lower is cleaner)"],
                explanation=f"Overall Data Health Score: {dq.get('overall_score')}/100.",
                metadata={"data_health_score": dq.get("overall_score")},
            )
        )
    else:
        charts.append(
            _unavail_chart(
                chart_id="data_quality_overview",
                chart_type="bar",
                title="Data Quality Anomaly Rates (%)",
                section_id="data_quality",
                reason="DataQualityResult was not supplied.",
            )
        )

    return charts


def _derive_readiness(health: ModelHealthResult, advisor: AdvisorResult) -> tuple[str, str]:
    critical_issues = [i for i in advisor.issues if i.severity == SeverityLevel.CRITICAL]
    high_issues = [i for i in advisor.issues if i.severity == SeverityLevel.HIGH]

    if health.overall_score is None:
        return (
            "Inconclusive — insufficient audit coverage",
            "Only partial audit signals were available; run additional checks before deployment.",
        )
    if critical_issues or health.status.value == "critical":
        return (
            "Not Ready - critical risks detected",
            f"Overall health is {health.overall_score:.1f}/100 ({health.status.value}) "
            f"with {len(critical_issues)} critical issue(s) requiring resolution before release.",
        )
    if high_issues or health.status.value == "poor":
        return (
            "Caution - resolve high-severity findings before release",
            f"Overall health is {health.overall_score:.1f}/100 ({health.status.value}); "
            f"address {len(high_issues)} high-severity finding(s) prior to production.",
        )
    if health.status.value in {"excellent", "good"}:
        return (
            "Candidate Ready - monitored deployment recommended",
            f"Overall health is {health.overall_score:.1f}/100 ({health.status.value}) "
            f"across {health.evaluated_dimension_count}/{health.total_dimension_count} "
            "measured dimensions.",
        )
    return (
        "Conditional - review moderate findings",
        f"Overall health is {health.overall_score:.1f}/100 ({health.status.value}); "
        "review medium-priority recommendations before rollout.",
    )


class ReportBuilder:
    """Converts existing MetrivaAI audit or comparison outputs into structured reports."""

    def __init__(
        self,
        *,
        advisor_engine: ImprovementAdvisorEngine | None = None,
        health_engine: ModelHealthEngine | None = None,
    ) -> None:
        self.advisor_engine = advisor_engine or ImprovementAdvisorEngine()
        self.health_engine = health_engine or ModelHealthEngine(self.advisor_engine)

    def build_audit_report(
        self,
        payload: Any = None,
        *,
        evaluation: EvaluationResult | None = None,
        data_quality: DataQualityResult | None = None,
        generalization: GeneralizationResult | None = None,
        robustness: RobustnessResult | None = None,
        perturbation: PerturbationAnalysisReport | None = None,
        drift: DriftResult | None = None,
        explainability: ExplainabilityResult | None = None,
        benchmark: Any = None,
        deployment: DeploymentAssessmentResult | None = None,
        universal: UniversalDomainResult | None = None,
        advisor: AdvisorResult | None = None,
        health: ModelHealthResult | None = None,
        config: ReportConfig | None = None,
    ) -> StructuredAuditReport:
        """Build a complete Phase 12 StructuredAuditReport without re-running upstream engines."""
        cfg = config or ReportConfig()
        if isinstance(payload, StructuredAuditReport):
            return payload
        if isinstance(payload, dict) and (
            "executive_summary" in payload and "visualizations" in payload and "metadata" in payload
        ):
            return StructuredAuditReport.model_validate(payload)

        # Pull pre-attached components off ModelAuditReport when present to avoid duplicating work
        pre_gen = (
            generalization
            if generalization is not None
            else getattr(payload, "generalization", None)
        )
        pre_bench = benchmark if benchmark is not None else getattr(payload, "benchmark", None)
        pre_dep: DeploymentAssessmentResult | None = (
            deployment
            if deployment is not None
            else getattr(payload, "deployment_assessment", None)
        )
        pre_univ: UniversalDomainResult | None = (
            universal
            if universal is not None
            else (
                payload
                if isinstance(payload, UniversalDomainResult)
                else getattr(payload, "universal_domain", None)
            )
        )
        pre_adv: AdvisorResult | None = advisor or getattr(payload, "advisor", None)
        pre_health: ModelHealthResult | None = health or getattr(payload, "health", None)
        pre_prep: Any = (
            payload.get("preparation_outcome")
            if isinstance(payload, dict)
            else getattr(payload, "preparation_outcome", None)
        )
        pre_compat: Any = (
            payload.get("compatibility_report")
            if isinstance(payload, dict)
            else getattr(payload, "compatibility_report", None)
        )

        if isinstance(payload, DeploymentAssessmentResult) and pre_dep is None:
            pre_dep = payload
            payload_arg: Any = None
        elif isinstance(payload, UniversalDomainResult):
            payload_arg = payload
        elif isinstance(payload, AdvisorResult) and pre_adv is None:
            pre_adv = payload
            payload_arg = None
        elif isinstance(payload, ModelHealthResult) and pre_health is None:
            pre_health = payload
            payload_arg = None
        elif (
            isinstance(payload, dict)
            and "readiness_status" in payload
            and "dimension_scores" in payload
            and "batch_sweep" in payload
        ):
            pre_dep = DeploymentAssessmentResult.model_validate(payload)
            payload_arg = None
        elif (
            isinstance(payload, dict)
            and "issues" in payload
            and "recommendations" in payload
            and "analyzed_sources" in payload
        ):
            pre_adv = AdvisorResult.model_validate(payload)
            payload_arg = None
        elif (
            isinstance(payload, dict)
            and "overall_score" in payload
            and "dimension_scores" in payload
            and "score_coverage" in payload
        ):
            pre_health = ModelHealthResult.model_validate(payload)
            payload_arg = None
        else:
            payload_arg = payload

        bundle: AuditBundle | None = None
        try:
            bundle = normalize_audit_bundle(
                report=payload_arg,
                evaluation=evaluation,
                data_quality=data_quality,
                generalization=pre_gen,
                robustness=robustness,
                perturbation=perturbation,
                drift=drift,
                explainability=explainability,
                benchmark=pre_bench,
                universal=pre_univ,
            )
        except Exception:
            if pre_dep is not None and payload_arg is None:
                bundle = AuditBundle(
                    model_name=pre_dep.model_name,
                    analyzed_sources=["deployment_assessment"],
                )
            elif isinstance(payload_arg, dict):
                return self._build_partial_dict_report(payload_arg, config=cfg)
            else:
                raise

        # Resolve precomputed advisor/health or run fast rule-based synthesis on existing inputs
        if (
            pre_adv is None
            and pre_dep is not None
            and bundle.analyzed_sources == ["deployment_assessment"]
        ):
            resolved_advisor = AdvisorResult(
                analyzed_sources=["deployment_assessment"],
                model_name=pre_dep.model_name,
                warnings=list(pre_dep.warnings),
                generated_at=pre_dep.assessed_at,
            )
        else:
            resolved_advisor = pre_adv or self.advisor_engine.advise(
                report=payload_arg,
                evaluation=bundle.evaluation,
                data_quality=bundle.data_quality,
                generalization=bundle.generalization,
                robustness=bundle.robustness,
                perturbation=bundle.perturbation,
                drift=bundle.drift,
                explainability=bundle.explainability,
                benchmark=bundle.benchmark,
                advanced_testing=bundle.advanced_testing,
                universal=bundle.universal,
            )

        if (
            pre_health is None
            and pre_dep is not None
            and bundle.analyzed_sources == ["deployment_assessment"]
        ):
            resolved_health = self.health_engine.calculate(
                advisor_result=resolved_advisor,
            )
        else:
            resolved_health = pre_health or self.health_engine.calculate(
                report=payload_arg,
                evaluation=bundle.evaluation,
                data_quality=bundle.data_quality,
                generalization=bundle.generalization,
                robustness=bundle.robustness,
                perturbation=bundle.perturbation,
                drift=bundle.drift,
                explainability=bundle.explainability,
                benchmark=bundle.benchmark,
                advanced_testing=bundle.advanced_testing,
                universal=bundle.universal,
                advisor_result=resolved_advisor,
            )

        meta_scalars = _extract_meta_scalars(payload, bundle)
        if pre_dep is not None and meta_scalars["framework"] == "unknown":
            meta_scalars["framework"] = pre_dep.framework
        if pre_dep is not None and isinstance(payload, DeploymentAssessmentResult):
            meta_scalars["audit_id"] = pre_dep.audit_id
            meta_scalars["audit_timestamp"] = pre_dep.assessed_at
        readiness, plain_summary = _derive_readiness(resolved_health, resolved_advisor)
        if pre_dep is not None:
            dep_sc = (
                f"{pre_dep.readiness_score:.1f}/100"
                if pre_dep.readiness_score is not None
                else "INCONCLUSIVE"
            )
            readiness = f"{pre_dep.readiness_status.value.upper()} ({dep_sc})"
            if bundle.analyzed_sources == ["deployment_assessment"]:
                plain_summary = pre_dep.diagnosis_rationale
        crit_cnt = sum(1 for i in resolved_advisor.issues if i.severity == SeverityLevel.CRITICAL)
        high_cnt = sum(1 for i in resolved_advisor.issues if i.severity == SeverityLevel.HIGH)

        highlights = list(resolved_health.evidence[:5])
        risks = list(resolved_health.main_concerns[:6])

        exec_block = ExecutiveSummaryBlock(
            model_name=meta_scalars["model_name"],
            audit_id=meta_scalars["audit_id"],
            audit_timestamp=meta_scalars["audit_timestamp"],
            task_type=meta_scalars["task_type"],
            domain=meta_scalars["domain"],
            framework=meta_scalars["framework"],
            overall_health_score=resolved_health.overall_score,
            health_status=resolved_health.status.value,
            score_coverage=resolved_health.score_coverage,
            evaluated_dimension_count=resolved_health.evaluated_dimension_count,
            total_dimension_count=resolved_health.total_dimension_count,
            critical_findings_count=crit_cnt,
            high_findings_count=high_cnt,
            total_findings_count=len(resolved_advisor.issues),
            recommendation_count=len(resolved_advisor.recommendations),
            deployment_readiness=readiness,
            plain_language_summary=plain_summary,
            key_highlights=highlights,
            key_risks=risks,
        )

        exec_meta = (
            payload.get("execution_metadata")
            if isinstance(payload, dict)
            else getattr(payload, "execution_metadata", None)
        )
        health_sec = _build_health_section(resolved_health)
        perf_sec = _build_performance_section(
            bundle.evaluation,
            execution_metadata=exec_meta if isinstance(exec_meta, dict) else None,
        )
        dq_sec = _build_data_quality_section(bundle.data_quality)
        gen_sec = _build_generalization_section(bundle.generalization)
        rob_sec = _build_robustness_section(bundle.robustness, bundle.perturbation)
        drift_sec = _build_drift_section(bundle.drift)
        xai_sec = _build_explainability_section(bundle.explainability)
        adv_sec = _build_advisor_section(resolved_advisor)
        dep_sec = _build_deployment_section(bundle, deployment_assessment=pre_dep)
        prep_sec = _build_data_preparation_section(pre_prep, pre_compat)
        lim_sec = _build_limitations_section(
            bundle,
            resolved_advisor,
            resolved_health,
            perf_sec,
            dq_sec,
            gen_sec,
            rob_sec,
            drift_sec,
            xai_sec,
            dep_sec,
        )
        charts = _build_audit_charts(
            health=resolved_health,
            perf=perf_sec,
            dq=dq_sec,
            gen=gen_sec,
            rob=rob_sec,
            drift=drift_sec,
            xai=xai_sec,
            deploy=dep_sec,
            advisor=resolved_advisor,
        )

        raw_source = (
            payload_to_dict(payload)
            if payload is not None
            else {"analyzed_sources": bundle.analyzed_sources}
        )
        safe_source = (
            redact_sensitive_data(raw_source) if cfg.redact_sensitive_metadata else raw_source
        )

        return StructuredAuditReport(
            metadata=ReportMetadata(
                schema_version=REPORT_SCHEMA_VERSION,
                report_kind="audit",
                title=cfg.title or f"MetrivaAI Model Audit Report — {meta_scalars['model_name']}",
                generated_at=datetime.now(timezone.utc),
                redacted=cfg.redact_sensitive_metadata,
                source_types=list(bundle.analyzed_sources),
            ),
            executive_summary=exec_block,
            health=health_sec,
            performance=perf_sec,
            data_quality=dq_sec,
            generalization=gen_sec,
            robustness=rob_sec,
            drift=drift_sec,
            explainability=xai_sec,
            advisor=adv_sec,
            deployment=dep_sec,
            data_preparation=prep_sec,
            universal=(
                pre_univ.model_dump(mode="json")
                if pre_univ is not None
                else (
                    bundle.universal.model_dump(mode="json") if bundle.universal is not None else {}
                )
            ),
            limitations=lim_sec,
            visualizations=charts,
            source_payload=safe_source,
        )

    def _build_partial_dict_report(
        self,
        raw: dict[str, Any],
        *,
        config: ReportConfig,
    ) -> StructuredAuditReport:
        """Build a transparent partial report from custom/incomplete JSON dictionaries."""
        safe_raw = redact_sensitive_data(raw) if config.redact_sensitive_metadata else dict(raw)
        raw_metrics_obj = raw.get("metrics")
        raw_metrics: dict[str, Any] = raw_metrics_obj if isinstance(raw_metrics_obj, dict) else {}
        metrics_clean: dict[str, float] = {
            str(k): float(v)
            for k, v in raw_metrics.items()
            if v is not None and _is_finite_number(v)
        }
        raw_findings_obj = raw.get("findings")
        raw_findings: list[Any] = raw_findings_obj if isinstance(raw_findings_obj, list) else []
        raw_warnings_obj = raw.get("warnings")
        raw_warnings: list[Any] = raw_warnings_obj if isinstance(raw_warnings_obj, list) else []
        raw_recs_obj = raw.get("recommendations")
        raw_recs: list[Any] = raw_recs_obj if isinstance(raw_recs_obj, list) else []

        perf_sec: dict[str, Any] = (
            {
                "available": True,
                "task_type": str(raw.get("task_type") or "unknown"),
                "sample_count": int(raw.get("sample_count") or 0),
                "metrics": metrics_clean,
                "undefined_metrics": {},
                "warnings": [str(w) for w in raw_warnings],
            }
            if metrics_clean
            else {
                "available": False,
                "reason": "No complete EvaluationResult or metric dictionary found.",
                "metrics": {},
            }
        )
        health_res = self.health_engine.calculate(report=None)
        adv_issues = [
            {
                "issue_id": f"RAW_FINDING_{idx}",
                "category": "reliability",
                "title": str(item.get("title", "Finding")),
                "description": str(item.get("description", item.get("reason", ""))),
                "severity": str(item.get("severity", "medium")).lower(),
                "evidence_strength": "low",
                "source_engine": "raw_payload",
            }
            for idx, item in enumerate(raw_findings, start=1)
            if isinstance(item, dict)
        ]
        adv_recs = [
            {
                "recommendation_id": f"RAW_REC_{idx}",
                "rule_id": f"RAW_REC_{idx}",
                "title": str(item.get("title", "Recommendation")),
                "description": str(item.get("description", item.get("suggested_action", ""))),
                "category": "reliability",
                "priority": str(item.get("priority", item.get("severity", "medium"))).lower(),
                "severity": str(item.get("severity", "medium")).lower(),
                "suggested_action": str(item.get("suggested_action", item.get("title", ""))),
                "expected_benefit": str(item.get("expected_impact", "")),
                "why_recommended": "Imported from input report payload.",
                "priority_explanation": "Preserved from input payload.",
                "implementation_difficulty": "unknown",
                "source_engine": "raw_payload",
            }
            for idx, item in enumerate(raw_recs, start=1)
            if isinstance(item, dict)
        ]
        model_name = str(raw.get("model_name") or "Partial JSON Payload")
        exec_block = ExecutiveSummaryBlock(
            model_name=model_name,
            audit_id=str(raw.get("audit_id") or uuid4()),
            task_type=str(raw.get("task_type") or "unknown"),
            framework=str(raw.get("framework") or "unknown"),
            overall_health_score=None,
            health_status="inconclusive",
            score_coverage=0.0,
            evaluated_dimension_count=0,
            total_dimension_count=6,
            critical_findings_count=sum(1 for i in adv_issues if i.get("severity") == "critical"),
            high_findings_count=sum(1 for i in adv_issues if i.get("severity") == "high"),
            total_findings_count=len(adv_issues),
            recommendation_count=len(adv_recs),
            deployment_readiness="Inconclusive - partial payload supplied",
            plain_language_summary=(
                "Partial JSON report loaded cleanly; unmeasured dimensions remain unavailable."
            ),
        )
        return StructuredAuditReport(
            metadata=ReportMetadata(
                schema_version=REPORT_SCHEMA_VERSION,
                report_kind="audit",
                title=config.title or f"MetrivaAI Report - {model_name}",
                generated_at=datetime.now(timezone.utc),
                redacted=config.redact_sensitive_metadata,
                source_types=["partial_json"],
            ),
            executive_summary=exec_block,
            health=_build_health_section(health_res),
            performance=perf_sec,
            data_quality={"available": False, "reason": "DataQualityResult not included."},
            generalization={"available": False, "reason": "GeneralizationResult not included."},
            robustness={"available": False, "reason": "RobustnessResult not included."},
            drift={"available": False, "reason": "DriftResult not included."},
            explainability={"available": False, "reason": "ExplainabilityResult not included."},
            advisor={
                "available": True,
                "analyzed_sources": ["partial_json"],
                "provider_used": "payload_passthrough",
                "issues": adv_issues,
                "root_causes": [],
                "recommendations": adv_recs,
                "warnings": [str(w) for w in raw_warnings],
            },
            deployment={"available": False, "reason": "ModelBenchmarkResult not included."},
            data_preparation=_build_data_preparation_section(
                raw.get("data_preparation") or raw.get("preparation_outcome"),
                raw.get("compatibility_report"),
            ),
            limitations={
                "missing_inputs": {
                    "partial_payload": "Source JSON contains partial report fields."
                },
                "warnings": [str(w) for w in raw_warnings],
            },
            visualizations=[],
            source_payload=safe_raw,
        )

    def build_comparison_report(
        self,
        comparison: ModelComparisonResult | dict[str, Any] | StructuredComparisonReport,
        *,
        config: ReportConfig | None = None,
    ) -> StructuredComparisonReport:
        """Build a structured Model Comparison report cleanly from ModelComparisonResult."""
        cfg = config or ReportConfig()
        if isinstance(comparison, StructuredComparisonReport):
            return comparison
        if isinstance(comparison, dict) and (
            "metadata" in comparison and "ranking" in comparison and "visualizations" in comparison
        ):
            return StructuredComparisonReport.model_validate(comparison)

        comp = (
            comparison
            if isinstance(comparison, ModelComparisonResult)
            else ModelComparisonResult.model_validate(comparison)
        )

        gen_rows: list[dict[str, Any]] = []
        rob_rows: list[dict[str, Any]] = []
        bench_rows: list[dict[str, Any]] = []
        for name in comp.model_names:
            rec = comp.models.get(name)
            if rec is None:
                continue
            if rec.generalization is not None:
                g = rec.generalization
                gen_rows.append(
                    {
                        "model_name": name,
                        "diagnosis": g.diagnosis.value,
                        "training_score": g.training_score,
                        "validation_score": g.validation_score,
                        "generalization_gap": (
                            g.generalization_gap.generalization_gap
                            if g.generalization_gap
                            else None
                        ),
                    }
                )
            if rec.robustness is not None:
                r = rec.robustness
                rob_rows.append(
                    {
                        "model_name": name,
                        "overall_score": r.score.overall_score,
                        "mean_degradation_pct": r.score.mean_relative_degradation_pct,
                    }
                )
            if rec.benchmark is not None and rec.benchmark.executed:
                b = rec.benchmark
                lat_ms = (
                    b.batch_latency.mean_ms
                    if b.batch_latency is not None
                    else (b.single_sample_latency.mean_ms if b.single_sample_latency else None)
                )
                bench_rows.append(
                    {
                        "model_name": name,
                        "latency_mean_ms": lat_ms,
                        "throughput_sps": (
                            b.batch_throughput_samples_per_sec
                            or b.single_throughput_samples_per_sec
                        ),
                        "artifact_size_mb": b.resources.artifact_size_mb,
                        "memory_mb": b.resources.process_rss_mb,
                    }
                )

        # Charts for comparison report
        charts: list[ChartSpec] = []
        rank_models = [entry.model_name for entry in comp.ranking]
        rank_scores = [entry.overall_score for entry in comp.ranking]
        if any(s is not None for s in rank_scores):
            charts.append(
                ChartSpec(
                    chart_id="comparison_ranking",
                    chart_type="bar",
                    title="Overall Model Comparison Ranking Scores (0-100)",
                    section_id="ranking",
                    x_label="Model",
                    y_label="Composite Score",
                    min_value=0.0,
                    max_value=100.0,
                    labels=rank_models,
                    series=[
                        {
                            "name": "Overall Score",
                            "values": rank_scores,
                            "eligible": [entry.eligible for entry in comp.ranking],
                        }
                    ],
                    legend=["Composite score across evaluated dimensions"],
                    explanation=(
                        f"Ranking mode: {comp.ranking_mode}; winner: "
                        f"{comp.recommendation.overall_winner or 'none'}."
                    ),
                )
            )
        else:
            charts.append(
                _unavail_chart(
                    chart_id="comparison_ranking",
                    chart_type="bar",
                    title="Overall Model Comparison Ranking Scores",
                    section_id="ranking",
                    reason="No overall ranking scores available.",
                )
            )

        lat_rows = [row for row in bench_rows if _is_finite_number(row.get("latency_mean_ms"))]
        if lat_rows:
            charts.append(
                ChartSpec(
                    chart_id="prediction_latency_comparison",
                    chart_type="bar",
                    title="Model Inference Latency Comparison (ms)",
                    section_id="benchmarking",
                    x_label="Model",
                    y_label="Mean Latency (ms)",
                    min_value=0.0,
                    labels=[str(r["model_name"]) for r in lat_rows],
                    series=[
                        {
                            "name": "Mean Latency (ms)",
                            "values": [float(r["latency_mean_ms"]) for r in lat_rows],
                        }
                    ],
                    legend=["Lower latency indicates faster inference"],
                    explanation="Measured benchmark prediction latencies across candidate models.",
                )
            )
        else:
            charts.append(
                _unavail_chart(
                    chart_id="prediction_latency_comparison",
                    chart_type="bar",
                    title="Model Inference Latency Comparison (ms)",
                    section_id="benchmarking",
                    reason="Latency benchmarking was disabled or unavailable.",
                )
            )

        raw_source = payload_to_dict(comp)
        safe_source = (
            redact_sensitive_data(raw_source) if cfg.redact_sensitive_metadata else raw_source
        )

        return StructuredComparisonReport(
            metadata=ReportMetadata(
                schema_version=REPORT_SCHEMA_VERSION,
                report_kind="comparison",
                title=cfg.title or f"MetrivaAI Model Comparison Report ({comp.task_type.value})",
                generated_at=datetime.now(timezone.utc),
                redacted=cfg.redact_sensitive_metadata,
                source_types=["comparison"],
            ),
            comparison_id=comp.comparison_id,
            compared_at=comp.compared_at,
            task_type=comp.task_type.value,
            primary_metric=comp.primary_metric,
            ranking_mode=comp.ranking_mode,
            model_names=list(comp.model_names),
            ranking_weights=comp.ranking_weights.normalized_dimensions(),
            effective_weights=dict(comp.effective_weights),
            ranking=[entry.model_dump(mode="json") for entry in comp.ranking],
            metric_table=[row.model_dump(mode="json") for row in comp.metric_table],
            generalization_rows=gen_rows,
            robustness_rows=rob_rows,
            benchmark_rows=bench_rows,
            constraint_results={
                k: v.model_dump(mode="json") for k, v in comp.constraint_results.items()
            },
            recommendation=comp.recommendation.model_dump(mode="json"),
            tradeoffs=list(comp.recommendation.tradeoffs),
            unsupported_capabilities={k: list(v) for k, v in comp.unsupported_capabilities.items()},
            limitations=list(comp.warnings),
            visualizations=charts,
            source_payload=safe_source,
        )

    def build(
        self,
        payload: Any = None,
        *,
        config: ReportConfig | None = None,
        **kwargs: Any,
    ) -> StructuredAuditReport | StructuredComparisonReport:
        """Auto-detect audit vs comparison payload and build the matching structured report."""
        if isinstance(payload, (StructuredComparisonReport, ModelComparisonResult)):
            return self.build_comparison_report(payload, config=config)
        if isinstance(payload, dict) and (
            ("comparison_id" in payload and "ranking" in payload and "recommendation" in payload)
            or (
                isinstance(payload.get("metadata"), dict)
                and payload["metadata"].get("report_kind") == "comparison"
            )
        ):
            return self.build_comparison_report(payload, config=config)
        if payload is None and not kwargs:
            raise ReportingError(
                "ReportBuilder requires at least one MetrivaAI result contract or dictionary.",
            )
        return self.build_audit_report(payload, config=config, **kwargs)


__all__ = ["ReportBuilder"]
