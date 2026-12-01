"""Structured result normalization across ModelAuditReport, standalone results, and JSON reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from metriva.advanced_testing.results import AdvancedTestingResult, CheckStatus
from metriva.ai.exceptions import AdvisorError
from metriva.benchmarking.results import ModelBenchmarkResult
from metriva.comparison.results import ModelComparisonResult, ModelExecutionStatus
from metriva.core.enums import AuditStatus
from metriva.core.models import AuditResult
from metriva.data_quality.results import DataQualityResult
from metriva.drift.results import DriftResult
from metriva.evaluation.results import EvaluationResult
from metriva.explainability.results import ExplainabilityResult
from metriva.generalization.results import GeneralizationResult
from metriva.robustness.results import PerturbationAnalysisReport, RobustnessResult
from metriva.universal.results import UniversalDomainResult


@dataclass(frozen=True)
class AuditBundle:
    """Normalized view of all available MetrivaAI audit sub-results (non-mutating)."""

    model_name: str | None = None
    audit_status: AuditStatus | None = None
    evaluation: EvaluationResult | None = None
    data_quality: DataQualityResult | None = None
    generalization: GeneralizationResult | None = None
    robustness: RobustnessResult | None = None
    perturbation: PerturbationAnalysisReport | None = None
    drift: DriftResult | None = None
    explainability: ExplainabilityResult | None = None
    benchmark: ModelBenchmarkResult | None = None
    comparison: ModelComparisonResult | None = None
    universal: UniversalDomainResult | None = None
    advanced_testing: AdvancedTestingResult | None = None
    check_statuses: dict[str, CheckStatus] = field(default_factory=dict)
    failed_checks: dict[str, str] = field(default_factory=dict)
    skipped_checks: dict[str, str] = field(default_factory=dict)
    unsupported_checks: dict[str, str] = field(default_factory=dict)
    analyzed_sources: list[str] = field(default_factory=list)
    unavailable_sources: dict[str, str] = field(default_factory=dict)


def _coerce_typed_payload(payload: dict[str, Any]) -> Any:
    """Rehydrate a MetrivaAI JSON report dictionary into its typed domain contract."""
    if "audit_result" in payload and "advanced_testing" in payload:
        from metriva.sdk.results import ModelAuditReport

        return ModelAuditReport.model_validate(payload)
    if "testing_id" in payload and "check_statuses" in payload:
        return AdvancedTestingResult.model_validate(payload)
    if "comparison_id" in payload and "ranking" in payload and "recommendation" in payload:
        return ModelComparisonResult.model_validate(payload)
    if "diagnosis" in payload and "generalization_gap" in payload:
        return GeneralizationResult.model_validate(payload)
    if "score" in payload and "leakage" in payload and "profile" in payload:
        return DataQualityResult.model_validate(payload)
    if "data_drift" in payload and "prediction_drift" in payload:
        return DriftResult.model_validate(payload)
    if "perturbation_report" in payload and "scenarios" in payload:
        return RobustnessResult.model_validate(payload)
    if "global_importances" in payload and "capability_report" in payload:
        return ExplainabilityResult.model_validate(payload)
    if "executed" in payload and "resources" in payload and "benchmark_condition_id" in payload:
        return ModelBenchmarkResult.model_validate(payload)
    if "metrics" in payload and "task_type" in payload and "sample_count" in payload:
        return EvaluationResult.model_validate(payload)
    if "experiments" in payload and "most_sensitive_features" in payload:
        return PerturbationAnalysisReport.model_validate(payload)
    if "status" in payload and "metrics" in payload and "model" in payload:
        return AuditResult.model_validate(payload)
    raise AdvisorError(
        "Unrecognized report dictionary structure; expected a serialized MetrivaAI result "
        "(ModelAuditReport, EvaluationResult, GeneralizationResult, etc.).",
        context={"keys": sorted(payload.keys())[:20]},
    )


def normalize_audit_bundle(
    *,
    report: Any = None,
    evaluation: EvaluationResult | dict[str, Any] | None = None,
    data_quality: DataQualityResult | dict[str, Any] | None = None,
    generalization: GeneralizationResult | dict[str, Any] | None = None,
    robustness: RobustnessResult | dict[str, Any] | None = None,
    perturbation: PerturbationAnalysisReport | dict[str, Any] | None = None,
    drift: DriftResult | dict[str, Any] | None = None,
    explainability: ExplainabilityResult | dict[str, Any] | None = None,
    benchmark: ModelBenchmarkResult | dict[str, Any] | None = None,
    comparison: ModelComparisonResult | dict[str, Any] | None = None,
    universal: UniversalDomainResult | dict[str, Any] | None = None,
    advanced_testing: AdvancedTestingResult | dict[str, Any] | None = None,
) -> AuditBundle:
    """Consolidate any combination of MetrivaAI report objects without duplicating work."""
    if isinstance(report, dict):
        report = _coerce_typed_payload(report)

    def _opt_model(val: Any, cls: type[Any]) -> Any:
        if val is None:
            return None
        if isinstance(val, cls):
            return val
        if isinstance(val, dict):
            return cls.model_validate(val)
        raise AdvisorError(
            f"Expected {cls.__name__} or dict, got {type(val).__name__}.",
            context={"expected": cls.__name__, "actual": type(val).__name__},
        )

    adv: AdvancedTestingResult | None = _opt_model(advanced_testing, AdvancedTestingResult)
    eval_res: EvaluationResult | None = _opt_model(evaluation, EvaluationResult)
    dq_res: DataQualityResult | None = _opt_model(data_quality, DataQualityResult)
    gen_res: GeneralizationResult | None = _opt_model(generalization, GeneralizationResult)
    rob_res: RobustnessResult | None = _opt_model(robustness, RobustnessResult)
    pert_res: PerturbationAnalysisReport | None = _opt_model(
        perturbation, PerturbationAnalysisReport
    )
    drift_res: DriftResult | None = _opt_model(drift, DriftResult)
    xai_res: ExplainabilityResult | None = _opt_model(explainability, ExplainabilityResult)
    bench_res: ModelBenchmarkResult | None = _opt_model(benchmark, ModelBenchmarkResult)
    comp_res: ModelComparisonResult | None = _opt_model(comparison, ModelComparisonResult)
    univ_res: UniversalDomainResult | None = _opt_model(universal, UniversalDomainResult)

    model_name: str | None = None
    audit_status: AuditStatus | None = None
    check_statuses: dict[str, CheckStatus] = {}
    failed_checks: dict[str, str] = {}
    skipped_checks: dict[str, str] = {}
    unsupported_checks: dict[str, str] = {}

    if report is not None:
        if hasattr(report, "audit_result") and hasattr(report, "model_metadata"):
            # ModelAuditReport
            model_name = getattr(report.model_metadata, "model_name", None)
            audit_status = getattr(report.audit_result, "status", None)
            if eval_res is None:
                eval_res = getattr(report, "evaluation", None)
            if dq_res is None:
                dq_res = getattr(report, "data_quality", None)
            if adv is None:
                adv = getattr(report, "advanced_testing", None)
            if univ_res is None:
                univ_res = getattr(report, "universal_domain", None)
        elif isinstance(report, UniversalDomainResult):
            univ_res = univ_res or report
            model_name = report.model_name
            if eval_res is None:
                eval_res = report.evaluation
        elif isinstance(report, AdvancedTestingResult):
            adv = adv or report
        elif isinstance(report, ModelComparisonResult):
            comp_res = comp_res or report
        elif isinstance(report, EvaluationResult):
            eval_res = eval_res or report
        elif isinstance(report, DataQualityResult):
            dq_res = dq_res or report
        elif isinstance(report, GeneralizationResult):
            gen_res = gen_res or report
        elif isinstance(report, RobustnessResult):
            rob_res = rob_res or report
        elif isinstance(report, PerturbationAnalysisReport):
            pert_res = pert_res or report
        elif isinstance(report, DriftResult):
            drift_res = drift_res or report
        elif isinstance(report, ExplainabilityResult):
            xai_res = xai_res or report
        elif isinstance(report, ModelBenchmarkResult):
            bench_res = bench_res or report
        elif isinstance(report, AuditResult):
            model_name = report.model.model_name
            audit_status = report.status
        else:
            raise AdvisorError(
                f"Unsupported report type '{type(report).__name__}'.",
                context={"report_type": type(report).__name__},
            )

    if adv is not None:
        if model_name is None:
            model_name = adv.model_metadata.model_name
        if eval_res is None:
            eval_res = adv.baseline_evaluation
        if dq_res is None:
            dq_res = adv.data_quality_result
        if rob_res is None:
            rob_res = adv.robustness_result
        if pert_res is None:
            pert_res = adv.perturbation_report
        if drift_res is None:
            drift_res = adv.drift_result
        if xai_res is None:
            xai_res = adv.explainability_result
        check_statuses.update(adv.check_statuses)
        failed_checks.update(adv.failed_checks)
        skipped_checks.update(adv.skipped_checks)
        unsupported_checks.update(adv.unsupported_checks)

    # Pull focal candidate sub-results if comparison provided without explicit single-model results
    if comp_res is not None:
        focal_name = comp_res.recommendation.overall_winner
        if focal_name is None and comp_res.ranking:
            focal_name = comp_res.ranking[0].model_name
        focal_rec = comp_res.models.get(focal_name) if focal_name else None
        if focal_rec is None:
            for candidate in comp_res.models.values():
                if candidate.status == ModelExecutionStatus.SUCCEEDED:
                    focal_rec = candidate
                    focal_name = candidate.model_name
                    break
        if model_name is None:
            model_name = focal_name
        if focal_rec is not None:
            eval_res = eval_res or focal_rec.evaluation
            gen_res = gen_res or focal_rec.generalization
            rob_res = rob_res or focal_rec.robustness
            bench_res = bench_res or focal_rec.benchmark

    if pert_res is None and rob_res is not None:
        pert_res = rob_res.perturbation_report

    if model_name is None:
        if gen_res is not None:
            model_name = gen_res.model_metadata.model_name
        elif rob_res is not None:
            model_name = rob_res.model_metadata.model_name
        elif xai_res is not None:
            model_name = xai_res.model_metadata.model_name
        elif bench_res is not None:
            model_name = bench_res.model_name
        elif eval_res is not None and eval_res.model_metadata is not None:
            model_name = eval_res.model_metadata.model_name

    analyzed_sources: list[str] = []
    unavailable_sources: dict[str, str] = {}
    source_slots: list[tuple[str, Any, str]] = [
        ("evaluation", eval_res, "No EvaluationResult supplied or labels unavailable."),
        ("data_quality", dq_res, "No DataQualityResult supplied."),
        ("generalization", gen_res, "No GeneralizationResult supplied (requires train/test)."),
        ("robustness", rob_res, "No RobustnessResult supplied."),
        ("perturbation", pert_res, "No PerturbationAnalysisReport supplied."),
        ("drift", drift_res, "No DriftResult supplied (requires reference/current split)."),
        ("explainability", xai_res, "No ExplainabilityResult supplied."),
        ("benchmark", bench_res, "No ModelBenchmarkResult supplied."),
        ("comparison", comp_res, "No ModelComparisonResult supplied."),
        ("universal", univ_res, "No UniversalDomainResult supplied."),
    ]
    for src_name, src_obj, miss_reason in source_slots:
        if src_obj is not None:
            analyzed_sources.append(src_name)
        else:
            unavailable_sources[src_name] = skipped_checks.get(src_name, miss_reason)

    return AuditBundle(
        model_name=model_name,
        audit_status=audit_status,
        evaluation=eval_res,
        data_quality=dq_res,
        generalization=gen_res,
        robustness=rob_res,
        perturbation=pert_res,
        drift=drift_res,
        explainability=xai_res,
        benchmark=bench_res,
        comparison=comp_res,
        universal=univ_res,
        advanced_testing=adv,
        check_statuses=check_statuses,
        failed_checks=failed_checks,
        skipped_checks=skipped_checks,
        unsupported_checks=unsupported_checks,
        analyzed_sources=analyzed_sources,
        unavailable_sources=unavailable_sources,
    )


__all__ = ["AuditBundle", "normalize_audit_bundle"]
