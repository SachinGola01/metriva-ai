"""Core GeneralizationEngine orchestrating overfitting & underfitting detection."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from metriva.adapters.base import BaseModelAdapter
from metriva.core.enums import AuditStatus
from metriva.core.exceptions import MetrivaError
from metriva.core.logging import get_logger
from metriva.core.models import ModelMetadata
from metriva.evaluation.engine import EvaluationEngine
from metriva.generalization.analyzer import evaluate_train_and_validation
from metriva.generalization.config import GeneralizationConfig, GeneralizationDiagnosis
from metriva.generalization.diagnosis import synthesize_diagnosis
from metriva.generalization.exceptions import GeneralizationError
from metriva.generalization.gap import compute_metric_gap, resolve_metric_thresholds
from metriva.generalization.learning_curves import generate_learning_curves
from metriva.generalization.recommendations import generate_recommendations
from metriva.generalization.results import GeneralizationResult, MetricGapSummary

_LOGGER = get_logger("metriva.generalization")


class GeneralizationEngine:
    """Shared Core Engine for overfitting, underfitting, gap, and learning-curve analysis."""

    def __init__(self, evaluation_engine: EvaluationEngine | None = None) -> None:
        self.evaluation_engine = evaluation_engine or EvaluationEngine()

    def analyze(
        self,
        adapter: BaseModelAdapter,
        *,
        X_train: Any = None,
        y_train: Any = None,
        X_test: Any = None,
        y_test: Any = None,
        config: GeneralizationConfig | None = None,
        model_metadata: ModelMetadata | None = None,
        positive_label: str | int | float | bool | None = None,
    ) -> GeneralizationResult:
        """Analyze training vs validation/test performance and learning curves safely.

        Never mutates user models or input datasets.
        """
        start = time.perf_counter()
        analyzed_at = datetime.now(timezone.utc)
        cfg = config or GeneralizationConfig()

        try:
            adapter.validate_model()
            split_pair = evaluate_train_and_validation(
                adapter,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                config=cfg,
                evaluation_engine=self.evaluation_engine,
                model_metadata=model_metadata,
                positive_label=positive_label,
            )

            registry = self.evaluation_engine.metric_registry
            primary_id = split_pair.primary_metric
            primary_dir = registry.get(primary_id).definition.optimization_direction
            primary_thresholds = resolve_metric_thresholds(
                primary_id, split_pair.task_type, cfg, is_primary=True
            )

            tr_score = (
                split_pair.train_result.metrics.get(primary_id)
                if split_pair.train_result is not None
                else None
            )
            va_score = (
                split_pair.validation_result.metrics.get(primary_id)
                if split_pair.validation_result is not None
                else None
            )
            primary_gap = compute_metric_gap(
                primary_id, tr_score, va_score, primary_dir, primary_thresholds
            )

            additional_gaps: dict[str, MetricGapSummary] = {}
            for mid in split_pair.metrics_evaluated:
                if mid == primary_id:
                    continue
                comp_dir = registry.get(mid).definition.optimization_direction
                comp_thresh = resolve_metric_thresholds(
                    mid, split_pair.task_type, cfg, is_primary=False
                )
                c_tr = (
                    split_pair.train_result.metrics.get(mid)
                    if split_pair.train_result is not None
                    else None
                )
                c_va = (
                    split_pair.validation_result.metrics.get(mid)
                    if split_pair.validation_result is not None
                    else None
                )
                additional_gaps[mid] = compute_metric_gap(
                    mid, c_tr, c_va, comp_dir, comp_thresh
                )

            lc_seed = (
                cfg.learning_curve.random_seed
                if "random_seed" in cfg.learning_curve.model_fields_set
                else cfg.random_seed
            )
            learning_curve = generate_learning_curves(
                adapter,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                task_type=split_pair.task_type,
                primary_metric=primary_id,
                direction=primary_dir,
                config=cfg.learning_curve,
                evaluation_engine=self.evaluation_engine,
                positive_label=positive_label,
                seed=lc_seed,
            )

            outcome = synthesize_diagnosis(
                split_pair=split_pair,
                primary_gap=primary_gap,
                additional_gaps=additional_gaps,
                thresholds=primary_thresholds,
                learning_curve=learning_curve,
                config=cfg,
            )
            recommendations = generate_recommendations(
                outcome=outcome,
                split_pair=split_pair,
                primary_gap=primary_gap,
                learning_curve=learning_curve,
            )

            unsupported_caps: dict[str, str] = {}
            if not learning_curve.supported and learning_curve.reason:
                unsupported_caps["learning_curves"] = learning_curve.reason

            all_warnings = [
                *split_pair.warnings,
                *(learning_curve.warnings if learning_curve is not None else []),
                *outcome.warnings,
            ]
            if (
                split_pair.train_result is not None
                and split_pair.validation_result is not None
                and primary_gap.train_score is not None
                and primary_gap.validation_score is not None
                and not learning_curve.supported
                and cfg.learning_curve.enabled
                and learning_curve.reason
            ):
                all_warnings.append(learning_curve.reason)

            # Deduplicate warnings cleanly preserving order
            dedup_warnings = list(dict.fromkeys(all_warnings))

            status = (
                AuditStatus.COMPLETED_WITH_WARNINGS
                if dedup_warnings
                or outcome.diagnosis == GeneralizationDiagnosis.INCONCLUSIVE
                else AuditStatus.COMPLETED
            )

            duration = max(0.0, time.perf_counter() - start)
            _LOGGER.info(
                "Completed generalization analysis",
                extra={
                    "context": {
                        "task_type": split_pair.task_type.value,
                        "primary_metric": primary_id,
                        "diagnosis": outcome.diagnosis.value,
                        "duration_seconds": round(duration, 4),
                    }
                },
            )

            return GeneralizationResult(
                status=status,
                model_metadata=split_pair.model_metadata,
                task_type=split_pair.task_type,
                primary_metric=primary_id,
                metrics_evaluated=split_pair.metrics_evaluated,
                training_evaluation=split_pair.train_result,
                validation_evaluation=split_pair.validation_result,
                training_score=tr_score,
                validation_score=va_score,
                generalization_gap=primary_gap,
                additional_metric_gaps=additional_gaps,
                diagnosis=outcome.diagnosis,
                diagnosis_confidence=outcome.confidence,
                diagnosis_rationale=outcome.rationale,
                severity=outcome.severity,
                learning_curve=learning_curve,
                observed_evidence=outcome.observed_evidence,
                possible_causes=outcome.possible_causes,
                recommendations=recommendations,
                warnings=dedup_warnings,
                unsupported_capabilities=unsupported_caps,
                execution_metadata={
                    "engine": "GeneralizationEngine",
                    "framework": adapter.framework.value,
                    "adapter": adapter.adapter_name,
                    "random_seed": cfg.random_seed,
                    "train_samples": split_pair.train_sample_count,
                    "validation_samples": split_pair.validation_sample_count,
                    "learning_curve_executed": bool(
                        learning_curve is not None and learning_curve.executed
                    ),
                },
                duration_seconds=duration,
                analyzed_at=analyzed_at,
            )
        except MetrivaError:
            raise
        except Exception as exc:
            raise GeneralizationError(
                f"Generalization analysis failed: {exc}",
                cause=exc,
            ) from exc


__all__ = ["GeneralizationEngine"]
