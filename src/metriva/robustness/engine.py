"""Model Robustness Testing Engine orchestrating baseline vs. perturbed evaluation."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np

from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import AuditModule, RecommendationCategory, SeverityLevel
from metriva.core.exceptions import MetrivaError
from metriva.core.models import DatasetMetadata, EvaluationConfig, ModelMetadata, Recommendation
from metriva.evaluation.classification import ClassificationContext
from metriva.evaluation.clustering import ClusteringContext
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.metrics import OptimizationDirection
from metriva.evaluation.predictions import run_normalized_predictions
from metriva.evaluation.regression import RegressionContext
from metriva.evaluation.results import EvaluationResult
from metriva.robustness._inputs import (
    clone_inputs_for_adapter,
    inspect_tabular_inputs,
    slice_inputs,
    subsample_indices,
)
from metriva.robustness.config import PerturbationStrategy, RobustnessConfig
from metriva.robustness.exceptions import RobustnessError
from metriva.robustness.perturbation import (
    PerturbationAnalyzer,
    _compare_predictions,
    _infer_task_kind,
    _try_predict_proba,
    build_perturbed_dataset,
    resolve_adapter,
)
from metriva.robustness.results import (
    ModelTestFinding,
    RobustnessResult,
    RobustnessScenarioResult,
    RobustnessScoreBreakdown,
)


def _compute_metric_degradation(
    *,
    baseline_val: float,
    perturbed_val: float,
    direction: OptimizationDirection,
) -> tuple[float, float]:
    """Return (degradation, relative_degradation_pct) respecting optimization direction."""
    if direction == OptimizationDirection.MINIMIZE:
        degradation = perturbed_val - baseline_val
    else:
        degradation = baseline_val - perturbed_val
    degradation = max(0.0, degradation)
    denom = max(abs(baseline_val), 1e-6)
    rel_pct = max(0.0, degradation / denom)
    return float(degradation), float(rel_pct)


class RobustnessEngine:
    """Shared Core Engine for model robustness testing across CLI, SDK, and Web."""

    def __init__(self, evaluation_engine: EvaluationEngine | None = None) -> None:
        self.evaluation_engine = evaluation_engine or EvaluationEngine()
        self.perturbation_analyzer = PerturbationAnalyzer()

    def test(
        self,
        model: Any,
        X: Any,
        y: Any,
        *,
        evaluation_config: EvaluationConfig,
        config: RobustnessConfig | None = None,
        feature_names: Sequence[str] | None = None,
        dataset_metadata: DatasetMetadata | None = None,
        baseline_evaluation: EvaluationResult | None = None,
    ) -> RobustnessResult:
        """Evaluate baseline vs. perturbed model performance without mutating caller data."""
        cfg = config or RobustnessConfig()
        start_perf = time.perf_counter()
        tested_at = datetime.now(timezone.utc)

        try:
            adapter = resolve_adapter(model)
            model_meta: ModelMetadata = adapter.inspect_metadata()
            resolved_names = feature_names or (
                model_meta.input_features if model_meta.input_features else None
            )
            full_tab = inspect_tabular_inputs(X, feature_names=resolved_names)
            chosen_idx = subsample_indices(
                full_tab.sample_count,
                cfg.sample_size,
                cfg.random_seed,
            )
            tabular, sliced_y = slice_inputs(full_tab, chosen_idx, y=y)
            if sliced_y is None:
                raise RobustnessError("Target values y are required for RobustnessEngine.test().")

            base_inputs = clone_inputs_for_adapter(tabular)
            base_eval = baseline_evaluation or self.evaluation_engine.evaluate(
                adapter=adapter,
                X_test=base_inputs,
                y_test=sliced_y,
                config=evaluation_config,
                model_metadata=model_meta,
                dataset_metadata=dataset_metadata,
            )

            primary_metric = evaluation_config.primary_metric
            baseline_primary = base_eval.metrics.get(primary_metric)
            metric_def = (
                self.evaluation_engine.metric_registry.get(primary_metric).definition
                if self.evaluation_engine.metric_registry.has(primary_metric)
                else None
            )
            opt_dir = (
                metric_def.optimization_direction
                if metric_def is not None
                else OptimizationDirection.MAXIMIZE
            )

            y_base_pred = np.asarray(adapter.predict(base_inputs))
            caps = adapter.get_capabilities()
            has_proba = caps.predict_proba is True
            proba_base = _try_predict_proba(adapter, base_inputs, has_proba)
            task_kind = _infer_task_kind(y_base_pred, evaluation_config.task_type)

            target_col_indices: list[int] | None = None
            if cfg.features is not None:
                name_to_idx = {name: i for i, name in enumerate(tabular.feature_names)}
                unknown = [f for f in cfg.features if f not in name_to_idx]
                if unknown:
                    raise RobustnessError(
                        f"Configured features not found in dataset: {unknown}",
                        context={"unknown_features": unknown},
                    )
                target_col_indices = [name_to_idx[f] for f in cfg.features]

            scenarios: list[RobustnessScenarioResult] = []
            warnings: list[str] = list(base_eval.warnings)
            skipped_scenarios: dict[str, str] = {}
            findings: list[ModelTestFinding] = []
            recommendations: list[Recommendation] = []

            scenario_seed = cfg.random_seed
            for strategy in cfg.scenarios:
                for intensity in cfg.intensities:
                    scenario_seed += 1
                    key = f"{strategy.value}@{intensity:.3g}"
                    pert_obj, _changed, skip_reason = build_perturbed_dataset(
                        tabular,
                        strategy=strategy,
                        intensity=intensity,
                        seed=scenario_seed,
                        target_indices=target_col_indices,
                    )
                    if pert_obj is None:
                        skipped_scenarios[key] = skip_reason or "Strategy not applicable."
                        scenarios.append(
                            RobustnessScenarioResult(
                                strategy=strategy,
                                intensity=intensity,
                                sample_count=tabular.sample_count,
                                applied=False,
                                skipped_reason=skipped_scenarios[key],
                                primary_metric=primary_metric,
                            )
                        )
                        continue

                    try:
                        if strategy == PerturbationStrategy.MISSING_VALUE:
                            # Test adapter missing-value tolerance directly without dropping rows.
                            preds = run_normalized_predictions(
                                adapter,
                                pert_obj,
                                task_type=evaluation_config.task_type,
                                expected_samples=tabular.sample_count,
                                y_true=sliced_y,
                                need_probabilities=has_proba,
                                need_decision_scores=False,
                                model_metadata=model_meta,
                            )
                            y_pert_pred = preds.y_pred
                            proba_pert = (
                                preds.y_proba.astype(float)
                                if preds.has_probabilities and preds.y_proba is not None
                                else None
                            )
                            pert_metric_val = self._score_predictions_directly(
                                primary_metric=primary_metric,
                                evaluation_config=evaluation_config,
                                X_arr=tabular.array_values,
                                y_true=sliced_y,
                                y_pred=y_pert_pred,
                                y_proba=proba_pert,
                            )
                        else:
                            pert_eval = self.evaluation_engine.evaluate(
                                adapter=adapter,
                                X_test=pert_obj,
                                y_test=sliced_y,
                                config=evaluation_config,
                                model_metadata=model_meta,
                                dataset_metadata=dataset_metadata,
                            )
                            y_pert_pred = np.asarray(adapter.predict(pert_obj))
                            proba_pert = _try_predict_proba(adapter, pert_obj, has_proba)
                            pert_metric_val = pert_eval.metrics.get(primary_metric)
                    except Exception as exc:
                        reason = f"Model rejected perturbed inputs ({exc})."
                        skipped_scenarios[key] = reason
                        warnings.append(f"{key}: {reason}")
                        if strategy == PerturbationStrategy.MISSING_VALUE:
                            findings.append(
                                ModelTestFinding(
                                    module=AuditModule.ROBUSTNESS,
                                    category="missing_value_tolerance",
                                    severity=SeverityLevel.MEDIUM,
                                    title="Model failed on missing-value perturbation",
                                    description=(
                                        f"Scenario '{key}' injected missing values and the model "
                                        f"raised an inference error: {exc}"
                                    ),
                                    evidence={"strategy": strategy.value, "intensity": intensity},
                                    recommended_action=(
                                        "Add explicit missing-value imputation inside the model "
                                        "pipeline if incomplete production records are expected."
                                    ),
                                )
                            )
                        scenarios.append(
                            RobustnessScenarioResult(
                                strategy=strategy,
                                intensity=intensity,
                                sample_count=tabular.sample_count,
                                applied=False,
                                skipped_reason=reason,
                                primary_metric=primary_metric,
                            )
                        )
                        continue

                    comp = _compare_predictions(
                        y_base=y_base_pred,
                        y_pert=y_pert_pred,
                        proba_base=proba_base,
                        proba_pert=proba_pert,
                        task_kind=task_kind,
                        regression_relative_tolerance=(
                            cfg.perturbation.regression_relative_tolerance
                        ),
                    )
                    degradation: float | None = None
                    rel_deg: float | None = None
                    if baseline_primary is not None and pert_metric_val is not None:
                        degradation, rel_deg = _compute_metric_degradation(
                            baseline_val=baseline_primary,
                            perturbed_val=pert_metric_val,
                            direction=opt_dir,
                        )

                    ret_score = (
                        max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, rel_deg))))
                        if rel_deg is not None
                        else 100.0
                    )
                    cons_score = 100.0 * float(comp["prediction_consistency"])
                    prob_score = (
                        100.0 * max(0.0, 1.0 - min(1.0, float(comp["mean_probability_shift"])))
                        if comp["mean_probability_shift"] is not None
                        else None
                    )
                    scenario_score = self._combine_weighted_score(
                        retention=ret_score,
                        consistency=cons_score,
                        prob_stability=prob_score,
                        cfg=cfg,
                    )

                    scenarios.append(
                        RobustnessScenarioResult(
                            strategy=strategy,
                            intensity=intensity,
                            sample_count=tabular.sample_count,
                            applied=True,
                            primary_metric=primary_metric,
                            baseline_metric_value=baseline_primary,
                            perturbed_metric_value=pert_metric_val,
                            metric_degradation=degradation,
                            relative_degradation_pct=rel_deg,
                            prediction_consistency=comp["prediction_consistency"],
                            label_flip_rate=comp["label_flip_rate"],
                            mean_probability_shift=comp["mean_probability_shift"],
                            scenario_score=scenario_score,
                        )
                    )

            pert_cfg = cfg.perturbation.model_copy(
                update={
                    "sample_size": cfg.sample_size or cfg.perturbation.sample_size,
                    "random_seed": cfg.random_seed,
                    "features": (
                        cfg.features if cfg.features is not None else cfg.perturbation.features
                    ),
                }
            )
            pert_report = self.perturbation_analyzer.analyze(
                adapter,
                tabular.raw_df if tabular.raw_df is not None else tabular.array_values,
                task_type=evaluation_config.task_type,
                feature_names=tabular.feature_names,
                config=pert_cfg,
                dataset_metadata=dataset_metadata,
            )
            warnings.extend(pert_report.warnings)

            score_breakdown = self._compute_overall_score(scenarios, cfg)
            self._populate_findings_and_recommendations(
                scenarios=scenarios,
                score=score_breakdown,
                most_sensitive=pert_report.most_sensitive_features,
                cfg=cfg,
                findings=findings,
                recommendations=recommendations,
            )

            return RobustnessResult(
                model_metadata=model_meta,
                dataset_metadata=dataset_metadata,
                config=cfg,
                baseline_evaluation=base_eval,
                scenarios=scenarios,
                perturbation_report=pert_report,
                score=score_breakdown,
                findings=findings,
                recommendations=recommendations,
                warnings=list(dict.fromkeys(warnings)),
                skipped_scenarios=skipped_scenarios,
                execution_metadata={
                    "primary_metric": primary_metric,
                    "optimization_direction": opt_dir.value,
                    "original_sample_count": full_tab.sample_count,
                    "tested_sample_count": tabular.sample_count,
                    "random_seed": cfg.random_seed,
                },
                duration_seconds=max(0.0, time.perf_counter() - start_perf),
                tested_at=tested_at,
            )

        except MetrivaError:
            raise
        except Exception as exc:
            raise RobustnessError(
                f"Robustness testing failed: {exc}",
                cause=exc,
            ) from exc

    def _score_predictions_directly(
        self,
        *,
        primary_metric: str,
        evaluation_config: EvaluationConfig,
        X_arr: Any,
        y_true: Any,
        y_pred: Any,
        y_proba: Any,
    ) -> float | None:
        if not self.evaluation_engine.metric_registry.has(primary_metric):
            return None
        entry = self.evaluation_engine.metric_registry.get(primary_metric)
        warnings_list: list[str] = []
        undef: dict[str, str] = {}
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)

        if evaluation_config.task_type in CLASSIFICATION_TASKS:
            cls_ctx = ClassificationContext(
                task_type=evaluation_config.task_type,
                y_true=y_true_arr,
                y_pred=y_pred_arr,
                y_proba=y_proba,
                decision_scores=None,
                class_labels=list(np.unique(np.concatenate([y_true_arr, y_pred_arr])).tolist()),
                positive_label=evaluation_config.positive_label,
                probability_summary=None,
                options=evaluation_config.evaluation_options,
                warnings=warnings_list,
                undefined_reasons=undef,
            )
            return entry.calculator(cls_ctx)

        if evaluation_config.task_type.value == "regression":
            reg_ctx = RegressionContext(
                y_true=y_true_arr,
                y_pred=y_pred_arr,
                options=evaluation_config.evaluation_options,
                warnings=warnings_list,
                undefined_reasons=undef,
            )
            return entry.calculator(reg_ctx)

        clust_ctx = ClusteringContext(
            X_features=np.asarray(X_arr),
            labels_pred=y_pred_arr,
            labels_true=y_true_arr,
            options=evaluation_config.evaluation_options,
            warnings=warnings_list,
            undefined_reasons=undef,
        )
        return entry.calculator(clust_ctx)

    def _combine_weighted_score(
        self,
        *,
        retention: float | None,
        consistency: float | None,
        prob_stability: float | None,
        cfg: RobustnessConfig,
    ) -> float:
        w = cfg.weights
        pairs = [
            (retention, w.performance_retention),
            (consistency, w.prediction_consistency),
            (prob_stability, w.probability_stability),
        ]
        active = [(val, weight) for val, weight in pairs if val is not None and weight > 0.0]
        if not active:
            return 100.0
        total_w = sum(weight for _, weight in active)
        weighted = sum(val * weight for val, weight in active) / total_w
        return float(max(0.0, min(100.0, weighted)))

    def _compute_overall_score(
        self,
        scenarios: list[RobustnessScenarioResult],
        cfg: RobustnessConfig,
    ) -> RobustnessScoreBreakdown:
        applied = [s for s in scenarios if s.applied]
        if not applied:
            return RobustnessScoreBreakdown(
                overall_score=0.0,
                weights_used={},
                methodology_explanation=(
                    "No perturbation scenarios succeeded against this model; robustness score "
                    "defaults to 0.0."
                ),
                limitations=[
                    "All configured perturbation scenarios were either skipped or rejected by "
                    "the model."
                ],
            )

        rels = [
            s.relative_degradation_pct for s in applied if s.relative_degradation_pct is not None
        ]
        mean_rel = float(np.mean(rels)) if rels else None
        ret_score = (
            float(max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, mean_rel)))))
            if mean_rel is not None
            else None
        )
        cons_vals = [
            s.prediction_consistency for s in applied if s.prediction_consistency is not None
        ]
        cons_score = (
            float(max(0.0, min(100.0, 100.0 * float(np.mean(cons_vals)))))
            if cons_vals
            else None
        )
        prob_vals = [
            s.mean_probability_shift for s in applied if s.mean_probability_shift is not None
        ]
        prob_score = (
            float(max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, float(np.mean(prob_vals)))))))
            if prob_vals
            else None
        )

        overall = self._combine_weighted_score(
            retention=ret_score,
            consistency=cons_score,
            prob_stability=prob_score,
            cfg=cfg,
        )
        w = cfg.weights
        raw_weights = {
            "performance_retention": w.performance_retention if ret_score is not None else 0.0,
            "prediction_consistency": w.prediction_consistency if cons_score is not None else 0.0,
            "probability_stability": w.probability_stability if prob_score is not None else 0.0,
        }
        total_w = sum(raw_weights.values()) or 1.0
        norm_weights = {k: float(v / total_w) for k, v in raw_weights.items()}

        return RobustnessScoreBreakdown(
            overall_score=overall,
            performance_retention_score=ret_score,
            prediction_consistency_score=cons_score,
            probability_stability_score=prob_score,
            weights_used=norm_weights,
            mean_relative_degradation_pct=mean_rel,
            methodology_explanation=(
                "Weighted average over available robustness components: performance retention "
                "(100 * (1 - min(1, mean_relative_degradation))), prediction consistency "
                "(100 * mean_consistency), and probability stability "
                "(100 * (1 - min(1, mean_probability_shift)))."
            ),
            limitations=[
                "Heuristic 0-100 summary depends on chosen perturbation intensities and feature "
                "scales; inspect individual scenarios and degradation values directly.",
            ],
        )

    def _populate_findings_and_recommendations(
        self,
        *,
        scenarios: list[RobustnessScenarioResult],
        score: RobustnessScoreBreakdown,
        most_sensitive: list[str],
        cfg: RobustnessConfig,
        findings: list[ModelTestFinding],
        recommendations: list[Recommendation],
    ) -> None:
        applied = [s for s in scenarios if s.applied]
        high_deg = [
            s
            for s in applied
            if s.relative_degradation_pct is not None
            and s.relative_degradation_pct >= cfg.max_acceptable_degradation_pct
        ]
        if high_deg:
            worst = max(high_deg, key=lambda s: s.relative_degradation_pct or 0.0)
            sev = (
                SeverityLevel.CRITICAL
                if (worst.relative_degradation_pct or 0.0) >= 0.35
                else SeverityLevel.HIGH
            )
            findings.append(
                ModelTestFinding(
                    module=AuditModule.ROBUSTNESS,
                    category="performance_degradation",
                    severity=sev,
                    title="Significant metric degradation under input perturbations",
                    description=(
                        f"{len(high_deg)} perturbation scenario(s) degraded "
                        f"'{worst.primary_metric}' by at least "
                        f"{cfg.max_acceptable_degradation_pct:.0%} (worst: "
                        f"{worst.strategy.value}@{worst.intensity:.3g} = "
                        f"{(worst.relative_degradation_pct or 0.0):.2%})."
                    ),
                    affected_features=most_sensitive,
                    evidence={
                        "worst_strategy": worst.strategy.value,
                        "worst_intensity": worst.intensity,
                        "worst_relative_degradation": worst.relative_degradation_pct,
                    },
                    recommended_action=(
                        "Evaluate feature regularization, input validation/clipping, or data "
                        "augmentation targeting the most sensitive features."
                    ),
                )
            )
            recommendations.append(
                Recommendation(
                    title="Harden model against perturbation sensitivity",
                    description=(
                        f"Model performance degraded up to "
                        f"{(worst.relative_degradation_pct or 0.0):.2%} under "
                        f"'{worst.strategy.value}' perturbations."
                    ),
                    category=RecommendationCategory.ROBUSTNESS,
                    severity=sev,
                    evidence={"overall_robustness_score": score.overall_score},
                    suggested_action=(
                        "Investigate feature scaling, regularization, or noise-augmented training "
                        "for sensitive inputs."
                    ),
                    confidence=0.80,
                )
            )

        high_flip = [
            s
            for s in applied
            if s.label_flip_rate is not None
            and s.label_flip_rate >= cfg.high_sensitivity_flip_threshold
        ]
        if high_flip:
            worst_flip = max(high_flip, key=lambda s: s.label_flip_rate or 0.0)
            findings.append(
                ModelTestFinding(
                    module=AuditModule.ROBUSTNESS,
                    category="prediction_instability",
                    severity=SeverityLevel.HIGH,
                    title="High prediction flip rate under perturbations",
                    description=(
                        f"Worst label flip rate reached {(worst_flip.label_flip_rate or 0.0):.2%} "
                        f"under {worst_flip.strategy.value}@{worst_flip.intensity:.3g}."
                    ),
                    affected_features=most_sensitive,
                    evidence={
                        "worst_flip_rate": worst_flip.label_flip_rate,
                        "strategy": worst_flip.strategy.value,
                    },
                    recommended_action=(
                        "Review decision boundary smoothness and threshold margins on sensitive "
                        "features."
                    ),
                )
            )


__all__ = ["RobustnessEngine"]
