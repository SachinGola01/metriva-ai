"""Unified Advanced Model Testing Engine & reusable SDK/CLI/Web service helpers."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from metriva.advanced_testing.config import AdvancedTestingConfig
from metriva.advanced_testing.results import (
    AdvancedTestingResult,
    AdvancedTestingScores,
    CheckStatus,
)
from metriva.core.enums import AuditModule, SeverityLevel
from metriva.core.exceptions import EvaluationError, MetrivaError
from metriva.core.logging import get_logger
from metriva.core.models import (
    DatasetMetadata,
    EvaluationConfig,
    ModelMetadata,
    Recommendation,
)
from metriva.data_quality import DataQualityConfig, DataQualityEngine
from metriva.data_quality.results import DataQualityResult
from metriva.drift import DriftConfig, DriftDetectionEngine, DriftResult
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.results import EvaluationResult
from metriva.explainability import ExplainabilityConfig, ExplainabilityEngine, ExplainabilityResult
from metriva.robustness import (
    ModelTestFinding,
    PerturbationAnalysisReport,
    PerturbationAnalyzer,
    PerturbationConfig,
    RobustnessConfig,
    RobustnessEngine,
    RobustnessResult,
)
from metriva.robustness.perturbation import resolve_adapter

_LOGGER = get_logger("metriva.advanced_testing")


class AdvancedTestingError(EvaluationError):
    """Raised when unified advanced model testing encounters a fatal error."""

    default_code = "METRIVA_ADVANCED_TESTING_ERROR"


class AdvancedTestingEngine:
    """Unified Core Engine coordinating robustness, perturbation, drift, and explainability."""

    def __init__(
        self,
        *,
        evaluation_engine: EvaluationEngine | None = None,
        data_quality_engine: DataQualityEngine | None = None,
        robustness_engine: RobustnessEngine | None = None,
        perturbation_analyzer: PerturbationAnalyzer | None = None,
        drift_engine: DriftDetectionEngine | None = None,
        explainability_engine: ExplainabilityEngine | None = None,
    ) -> None:
        self.evaluation_engine = evaluation_engine or EvaluationEngine()
        self.data_quality_engine = data_quality_engine or DataQualityEngine()
        self.robustness_engine = robustness_engine or RobustnessEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.perturbation_analyzer = perturbation_analyzer or PerturbationAnalyzer()
        self.drift_engine = drift_engine or DriftDetectionEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.explainability_engine = explainability_engine or ExplainabilityEngine(
            evaluation_engine=self.evaluation_engine
        )

    def run(
        self,
        model: Any,
        *,
        X: Any = None,
        y: Any = None,
        X_reference: Any = None,
        y_reference: Any = None,
        X_current: Any = None,
        y_current: Any = None,
        evaluation_config: EvaluationConfig | None = None,
        feature_names: Sequence[str] | None = None,
        config: AdvancedTestingConfig | None = None,
        dataset_metadata: DatasetMetadata | None = None,
        reference_dataset_metadata: DatasetMetadata | None = None,
    ) -> AdvancedTestingResult:
        """Execute coordinated model robustness, perturbation, drift, and explainability tests."""
        cfg = config or AdvancedTestingConfig()
        start_perf = time.perf_counter()
        tested_at = datetime.now(timezone.utc)

        try:
            adapter = resolve_adapter(model)
            model_meta: ModelMetadata = adapter.inspect_metadata()

            # Resolve evaluation/perturbation dataset (prefer X, else X_current/X_reference)
            eval_X = (
                X if X is not None else (X_current if X_current is not None else X_reference)
            )
            eval_y = (
                y if y is not None else (y_current if y_current is not None else y_reference)
            )

            findings: list[ModelTestFinding] = []
            recommendations: list[Recommendation] = []
            warnings: list[str] = []
            check_statuses: dict[str, CheckStatus] = {}
            skipped_checks: dict[str, str] = {}
            unsupported_checks: dict[str, str] = {}
            failed_checks: dict[str, str] = {}

            dq_res: DataQualityResult | None = None
            base_eval: EvaluationResult | None = None
            rob_res: RobustnessResult | None = None
            pert_res: PerturbationAnalysisReport | None = None
            drift_res: DriftResult | None = None
            exp_res: ExplainabilityResult | None = None

            # 1. Data quality audit (if enabled and dataset provided)
            if not cfg.run_data_quality:
                check_statuses["data_quality"] = CheckStatus.SKIPPED
                skipped_checks["data_quality"] = "Disabled by configuration."
            elif eval_X is None:
                check_statuses["data_quality"] = CheckStatus.SKIPPED
                skipped_checks["data_quality"] = "No dataset supplied."
            else:
                try:
                    dq_res = self.data_quality_engine.audit(
                        eval_X,
                        target=eval_y,
                        feature_names=feature_names,
                        config=cfg.data_quality,
                    )
                    check_statuses["data_quality"] = CheckStatus.COMPLETED
                    warnings.extend(dq_res.warnings)
                    recommendations.extend(dq_res.recommendations)
                except Exception as exc:
                    if cfg.fail_on_subcheck_error:
                        raise
                    check_statuses["data_quality"] = CheckStatus.FAILED
                    failed_checks["data_quality"] = str(exc)
                    warnings.append(f"Data quality check failed: {exc}")

            # 2. Shared baseline EvaluationEngine pass (when X, y, and evaluation_config exist)
            if eval_X is not None and eval_y is not None and evaluation_config is not None:
                try:
                    base_eval = self.evaluation_engine.evaluate(
                        adapter=adapter,
                        X_test=eval_X,
                        y_test=eval_y,
                        config=evaluation_config,
                        model_metadata=model_meta,
                        dataset_metadata=dataset_metadata,
                    )
                except Exception as exc:
                    warnings.append(f"Shared baseline evaluation skipped: {exc}")

            # 3. Robustness Testing Engine (includes perturbation report)
            if not cfg.run_robustness:
                check_statuses["robustness"] = CheckStatus.SKIPPED
                skipped_checks["robustness"] = "Disabled by configuration."
            elif eval_X is None or eval_y is None or evaluation_config is None:
                check_statuses["robustness"] = CheckStatus.SKIPPED
                skipped_checks["robustness"] = (
                    "Requires dataset X, targets y, and evaluation_config to measure "
                    "metric degradation."
                )
            else:
                try:
                    rob_cfg = cfg.robustness.model_copy(
                        update={"random_seed": cfg.robustness.random_seed or cfg.random_seed}
                    )
                    rob_res = self.robustness_engine.test(
                        adapter,
                        eval_X,
                        eval_y,
                        evaluation_config=evaluation_config,
                        config=rob_cfg,
                        feature_names=feature_names,
                        dataset_metadata=dataset_metadata,
                        baseline_evaluation=base_eval,
                    )
                    pert_res = rob_res.perturbation_report
                    check_statuses["robustness"] = CheckStatus.COMPLETED
                    findings.extend(rob_res.findings)
                    recommendations.extend(rob_res.recommendations)
                    warnings.extend(rob_res.warnings)
                except Exception as exc:
                    if cfg.fail_on_subcheck_error:
                        raise
                    check_statuses["robustness"] = CheckStatus.FAILED
                    failed_checks["robustness"] = str(exc)
                    warnings.append(f"Robustness testing failed: {exc}")

            # 4. Perturbation Analysis Engine (reuse from robustness or run standalone)
            if not cfg.run_perturbation:
                check_statuses["perturbation"] = CheckStatus.SKIPPED
                skipped_checks["perturbation"] = "Disabled by configuration."
            elif pert_res is not None:
                check_statuses["perturbation"] = CheckStatus.COMPLETED
            elif eval_X is None:
                check_statuses["perturbation"] = CheckStatus.SKIPPED
                skipped_checks["perturbation"] = "No dataset X supplied."
            else:
                try:
                    pert_res = self.perturbation_analyzer.analyze(
                        adapter,
                        eval_X,
                        task_type=(
                            evaluation_config.task_type
                            if evaluation_config is not None
                            else model_meta.task_type
                        ),
                        feature_names=feature_names,
                        config=cfg.perturbation,
                        dataset_metadata=dataset_metadata,
                    )
                    check_statuses["perturbation"] = CheckStatus.COMPLETED
                    warnings.extend(pert_res.warnings)
                except Exception as exc:
                    if cfg.fail_on_subcheck_error:
                        raise
                    check_statuses["perturbation"] = CheckStatus.FAILED
                    failed_checks["perturbation"] = str(exc)
                    warnings.append(f"Perturbation analysis failed: {exc}")

            # 5. Model Drift Detection Engine
            ref_X = X_reference if X_reference is not None else X
            cur_X = X_current
            if not cfg.run_drift:
                check_statuses["drift"] = CheckStatus.SKIPPED
                skipped_checks["drift"] = "Disabled by configuration."
            elif ref_X is None or cur_X is None:
                check_statuses["drift"] = CheckStatus.SKIPPED
                skipped_checks["drift"] = (
                    "Requires both reference and current datasets (X_reference/X and X_current)."
                )
            else:
                try:
                    drift_res = self.drift_engine.detect(
                        ref_X,
                        cur_X,
                        model=adapter,
                        y_reference=y_reference if y_reference is not None else y,
                        y_current=y_current,
                        evaluation_config=evaluation_config,
                        feature_names=feature_names,
                        config=cfg.drift,
                        reference_metadata=reference_dataset_metadata,
                        current_metadata=dataset_metadata,
                    )
                    check_statuses["drift"] = CheckStatus.COMPLETED
                    findings.extend(drift_res.findings)
                    recommendations.extend(drift_res.recommendations)
                    warnings.extend(drift_res.warnings)
                except Exception as exc:
                    if cfg.fail_on_subcheck_error:
                        raise
                    check_statuses["drift"] = CheckStatus.FAILED
                    failed_checks["drift"] = str(exc)
                    warnings.append(f"Drift detection failed: {exc}")

            # 6. Model Explainability Engine
            if not cfg.run_explainability:
                check_statuses["explainability"] = CheckStatus.SKIPPED
                skipped_checks["explainability"] = "Disabled by configuration."
            elif eval_X is None:
                check_statuses["explainability"] = CheckStatus.SKIPPED
                skipped_checks["explainability"] = "No dataset X supplied."
            else:
                try:
                    exp_res = self.explainability_engine.explain(
                        adapter,
                        eval_X,
                        y=eval_y,
                        evaluation_config=evaluation_config,
                        feature_names=feature_names,
                        config=cfg.explainability,
                        dataset_metadata=dataset_metadata,
                        baseline_evaluation=base_eval,
                    )
                    check_statuses["explainability"] = CheckStatus.COMPLETED
                    unsupported_map = exp_res.capability_report.unsupported_methods
                    for method_name, reason in unsupported_map.items():
                        unsupported_checks[f"explainability.{method_name}"] = reason
                    findings.extend(exp_res.findings)
                    recommendations.extend(exp_res.recommendations)
                    warnings.extend(exp_res.warnings)
                except Exception as exc:
                    if cfg.fail_on_subcheck_error:
                        raise
                    check_statuses["explainability"] = CheckStatus.FAILED
                    failed_checks["explainability"] = str(exc)
                    warnings.append(f"Explainability analysis failed: {exc}")

            scores = self._build_summary_scores(
                dq_res=dq_res,
                rob_res=rob_res,
                pert_res=pert_res,
                drift_res=drift_res,
            )

            _LOGGER.info(
                "Completed Phase 6 advanced model testing",
                extra={"context": {"model": model_meta.model_name, "checks": len(check_statuses)}},
            )

            return AdvancedTestingResult(
                model_metadata=model_meta,
                dataset_metadata=dataset_metadata,
                reference_dataset_metadata=reference_dataset_metadata,
                evaluation_config=evaluation_config,
                config=cfg.model_dump(mode="json"),
                data_quality_result=dq_res,
                baseline_evaluation=base_eval,
                robustness_result=rob_res,
                perturbation_report=pert_res,
                drift_result=drift_res,
                explainability_result=exp_res,
                scores=scores,
                findings=findings,
                recommendations=recommendations,
                warnings=list(dict.fromkeys(warnings)),
                check_statuses=check_statuses,
                skipped_checks=skipped_checks,
                unsupported_checks=unsupported_checks,
                failed_checks=failed_checks,
                execution_metadata={
                    "local_first": True,
                    "completed_checks": [
                        k for k, v in check_statuses.items() if v == CheckStatus.COMPLETED
                    ],
                },
                duration_seconds=max(0.0, time.perf_counter() - start_perf),
                tested_at=tested_at,
            )

        except MetrivaError:
            raise
        except Exception as exc:
            raise AdvancedTestingError(
                f"Unified advanced model testing failed: {exc}",
                cause=exc,
            ) from exc

    def _build_summary_scores(
        self,
        *,
        dq_res: DataQualityResult | None,
        rob_res: RobustnessResult | None,
        pert_res: PerturbationAnalysisReport | None,
        drift_res: DriftResult | None,
    ) -> AdvancedTestingScores:
        rob_score = rob_res.score.overall_score if rob_res is not None else None
        stab_score = (
            pert_res.prediction_stability_score if pert_res is not None else None
        )
        drift_sev = drift_res.score.drift_severity_score if drift_res is not None else None
        drift_stab = drift_res.score.stability_score if drift_res is not None else None
        dq_score = dq_res.score.overall_score if dq_res is not None else None

        degs = (
            [
                s.relative_degradation_pct
                for s in rob_res.scenarios
                if s.applied and s.relative_degradation_pct is not None
            ]
            if rob_res is not None
            else []
        )
        mean_deg = (
            float(sum(degs) / len(degs))
            if degs
            else None
        )
        worst_deg = float(max(degs)) if degs else None

        notes = [
            "MetrivaAI intentionally keeps robustness, prediction stability, and drift scores "
            "separate rather than collapsing orthogonal failure modes into an arbitrary "
            "global score.",
        ]
        if rob_score is not None:
            notes.append(f"Robustness score = {rob_score:.2f}/100.")
        if stab_score is not None:
            notes.append(f"Prediction stability score = {stab_score:.2f}/100.")
        if drift_sev is not None:
            notes.append(
                f"Drift severity score = {drift_sev:.2f}/100 (stability = {drift_stab:.2f}/100)."
            )

        return AdvancedTestingScores(
            robustness_score=rob_score,
            prediction_stability_score=stab_score,
            data_drift_severity_score=drift_sev,
            drift_stability_score=drift_stab,
            mean_performance_degradation_pct=mean_deg,
            worst_performance_degradation_pct=worst_deg,
            data_quality_score=dq_score,
            scoring_notes=notes,
            limitations=[
                "Scores are bounded heuristic summaries dependent on configured perturbation "
                "intensities, sample subsets, and drift bins; inspect per-scenario and per-feature "
                "evidence before deployment decisions.",
            ],
        )


def run_robustness_test(
    model: Any,
    X: Any,
    y: Any,
    *,
    evaluation_config: EvaluationConfig,
    config: RobustnessConfig | None = None,
    feature_names: Sequence[str] | None = None,
    dataset_metadata: DatasetMetadata | None = None,
) -> RobustnessResult:
    """Reusable entry point for robustness testing across CLI, SDK, and Web."""
    return RobustnessEngine().test(
        model,
        X,
        y,
        evaluation_config=evaluation_config,
        config=config,
        feature_names=feature_names,
        dataset_metadata=dataset_metadata,
    )


def run_perturbation_analysis(
    model: Any,
    X: Any,
    *,
    feature_names: Sequence[str] | None = None,
    config: PerturbationConfig | None = None,
    dataset_metadata: DatasetMetadata | None = None,
) -> PerturbationAnalysisReport:
    """Reusable entry point for perturbation analysis across CLI, SDK, and Web."""
    return PerturbationAnalyzer().analyze(
        model,
        X,
        feature_names=feature_names,
        config=config,
        dataset_metadata=dataset_metadata,
    )


def detect_model_drift(
    reference_data: Any,
    current_data: Any,
    *,
    model: Any = None,
    y_reference: Any = None,
    y_current: Any = None,
    reference_predictions: Any = None,
    current_predictions: Any = None,
    evaluation_config: EvaluationConfig | None = None,
    feature_names: Sequence[str] | None = None,
    config: DriftConfig | None = None,
) -> DriftResult:
    """Reusable entry point for drift detection across CLI, SDK, and Web."""
    return DriftDetectionEngine().detect(
        reference_data,
        current_data,
        model=model,
        y_reference=y_reference,
        y_current=y_current,
        reference_predictions=reference_predictions,
        current_predictions=current_predictions,
        evaluation_config=evaluation_config,
        feature_names=feature_names,
        config=config,
    )


def explain_model(
    model: Any,
    X: Any,
    *,
    y: Any = None,
    evaluation_config: EvaluationConfig | None = None,
    feature_names: Sequence[str] | None = None,
    config: ExplainabilityConfig | None = None,
    dataset_metadata: DatasetMetadata | None = None,
) -> ExplainabilityResult:
    """Reusable entry point for model explainability across CLI, SDK, and Web."""
    return ExplainabilityEngine().explain(
        model,
        X,
        y=y,
        evaluation_config=evaluation_config,
        feature_names=feature_names,
        config=config,
        dataset_metadata=dataset_metadata,
    )


def run_advanced_testing(
    model: Any,
    *,
    X: Any = None,
    y: Any = None,
    X_reference: Any = None,
    y_reference: Any = None,
    X_current: Any = None,
    y_current: Any = None,
    evaluation_config: EvaluationConfig | None = None,
    feature_names: Sequence[str] | None = None,
    config: AdvancedTestingConfig | None = None,
    dataset_metadata: DatasetMetadata | None = None,
    reference_dataset_metadata: DatasetMetadata | None = None,
) -> AdvancedTestingResult:
    """Unified Phase 6 SDK/CLI/Web entry point coordinating all advanced model tests."""
    return AdvancedTestingEngine().run(
        model,
        X=X,
        y=y,
        X_reference=X_reference,
        y_reference=y_reference,
        X_current=X_current,
        y_current=y_current,
        evaluation_config=evaluation_config,
        feature_names=feature_names,
        config=config,
        dataset_metadata=dataset_metadata,
        reference_dataset_metadata=reference_dataset_metadata,
    )


# Keep explicit symbol touchpoints referenced cleanly
_UNUSED_EXPORTS = (SeverityLevel, AuditModule, DataQualityConfig)

__all__ = [
    "AdvancedTestingEngine",
    "AdvancedTestingError",
    "detect_model_drift",
    "explain_model",
    "run_advanced_testing",
    "run_perturbation_analysis",
    "run_robustness_test",
]
