"""Central EvaluationEngine orchestrating validation, inference, and metric scoring."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import numpy as np

from metriva.adapters.base import BaseModelAdapter
from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import TaskType
from metriva.core.exceptions import MetrivaError
from metriva.core.models import DatasetMetadata, EvaluationConfig, ModelMetadata
from metriva.evaluation.calibration import evaluate_probabilities
from metriva.evaluation.classification import (
    ClassificationContext,
    build_confusion_matrix,
    resolve_classification_labels,
)
from metriva.evaluation.clustering import ClusteringContext
from metriva.evaluation.exceptions import EvaluationError, ValidationError
from metriva.evaluation.metrics import (
    MetricRegistry,
    PredictionType,
    get_default_metric_registry,
)
from metriva.evaluation.predictions import NormalizedPredictions, run_normalized_predictions
from metriva.evaluation.regression import RegressionContext
from metriva.evaluation.results import (
    ConfusionMatrixResult,
    EvaluationResult,
    MetricMetadataEntry,
    MetricStatus,
    PredictionSummary,
    ProbabilityEvaluationSummary,
    to_python_scalar,
)
from metriva.evaluation.validation import (
    MissingValuePolicy,
    PreparedInputs,
    prepare_evaluation_inputs,
)


def _build_prediction_summary(
    *,
    task_type: TaskType,
    prepared: PreparedInputs,
    predictions: NormalizedPredictions,
) -> PredictionSummary:
    """Build a compact, JSON-safe PredictionSummary without copying large inputs."""
    unique_labels: list[Any] = []
    summary_stats: dict[str, float] = {}

    if task_type in CLASSIFICATION_TASKS or task_type == TaskType.CLUSTERING:
        if task_type != TaskType.MULTILABEL_CLASSIFICATION:
            uniques = np.unique(predictions.y_pred)
            summary_stats["n_unique_predicted"] = float(len(uniques))
            unique_labels = [to_python_scalar(val) for val in uniques[:100]]
    elif task_type in (TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING):
        arr = predictions.y_pred.astype(float, copy=False)
        summary_stats = {
            "pred_min": float(np.min(arr)),
            "pred_max": float(np.max(arr)),
            "pred_mean": float(np.mean(arr)),
            "pred_std": float(np.std(arr)),
        }

    return PredictionSummary(
        sample_count=prepared.sample_count,
        prediction_shape=list(predictions.y_pred.shape),
        target_shape=list(prepared.y_true.shape) if prepared.y_true is not None else None,
        has_probabilities=predictions.has_probabilities,
        has_decision_scores=predictions.has_decision_scores,
        unique_predicted_labels=unique_labels,
        summary_stats=summary_stats,
    )


class EvaluationEngine:
    """Universal ML Evaluation Engine shared across CLI, Python SDK, and Web/Local Agent."""

    def __init__(self, metric_registry: MetricRegistry | None = None) -> None:
        self.metric_registry = metric_registry or get_default_metric_registry()

    def _requested_metrics(self, config: EvaluationConfig) -> list[str]:
        return [config.primary_metric, *config.additional_metrics]

    def _resolve_missing_value_policy(self, config: EvaluationConfig) -> MissingValuePolicy:
        raw = config.evaluation_options.get("missing_value_policy", MissingValuePolicy.RAISE.value)
        try:
            return MissingValuePolicy(str(raw).strip().lower())
        except ValueError as exc:
            raise ValidationError(
                f"Invalid missing_value_policy {raw!r}. Expected 'raise' or 'drop_explicit'.",
                context={"missing_value_policy": str(raw)},
                cause=exc,
            ) from exc

    def _needs_probabilities(
        self,
        metric_ids: list[str],
        config: EvaluationConfig,
    ) -> tuple[bool, bool]:
        """Return (need_probabilities, need_decision_scores)."""
        need_proba = False
        need_scores = False
        for metric_id in metric_ids:
            if self.metric_registry.has(metric_id):
                defn = self.metric_registry.get(metric_id).definition
                if defn.required_prediction_type == PredictionType.PROBABILITIES:
                    need_proba = True
                    if metric_id in {"roc_auc", "pr_auc", "average_precision"}:
                        need_scores = True
                elif defn.required_prediction_type == PredictionType.DECISION_SCORES:
                    need_scores = True

        if config.task_type in (
            TaskType.BINARY_CLASSIFICATION,
            TaskType.MULTICLASS_CLASSIFICATION,
            TaskType.IMAGE_CLASSIFICATION,
            TaskType.TEXT_CLASSIFICATION,
            TaskType.SENTIMENT_ANALYSIS,
        ) and config.evaluation_options.get("include_probability_summary", True):
            need_proba = True

        return need_proba, need_scores

    def _evaluate_metrics_list(
        self,
        *,
        metric_ids: list[str],
        task_type: TaskType,
        context: Any,
        undefined_reasons: dict[str, str],
        warnings: list[str],
    ) -> tuple[dict[str, float | None], dict[str, MetricMetadataEntry]]:
        values: dict[str, float | None] = {}
        metadata: dict[str, MetricMetadataEntry] = {}

        for metric_id in metric_ids:
            if not self.metric_registry.has(metric_id):
                skip_reason = (
                    f"Metric '{metric_id}' has no registered calculator in MetricRegistry."
                )
                values[metric_id] = None
                undefined_reasons[metric_id] = skip_reason
                warnings.append(f"{metric_id}: {skip_reason}")
                metadata[metric_id] = MetricMetadataEntry(
                    metric_id=metric_id,
                    display_name=metric_id,
                    description="Custom unregistered metric.",
                    optimization_direction="none",
                    required_prediction_type="predictions",
                    status=MetricStatus.SKIPPED,
                    reason=skip_reason,
                )
                continue

            entry = self.metric_registry.get(metric_id)
            defn = entry.definition
            if task_type not in defn.supported_tasks:
                raise ValidationError(
                    f"Metric '{metric_id}' is incompatible with task type '{task_type.value}'.",
                    context={"metric_id": metric_id, "task_type": task_type.value},
                )

            reason: str | None = None
            score = entry.calculator(context)
            if score is None:
                reason = undefined_reasons.get(
                    metric_id, f"Metric '{metric_id}' is undefined for the provided inputs."
                )
                undefined_reasons[metric_id] = reason
                values[metric_id] = None
                status = MetricStatus.UNDEFINED
            else:
                if not np.isfinite(score):
                    reason = f"Metric '{metric_id}' evaluated to non-finite value {score!r}."
                    undefined_reasons[metric_id] = reason
                    warnings.append(f"{metric_id}: {reason}")
                    values[metric_id] = None
                    status = MetricStatus.UNDEFINED
                else:
                    values[metric_id] = float(score)
                    status = MetricStatus.COMPUTED

            metadata[metric_id] = MetricMetadataEntry(
                metric_id=defn.metric_id,
                display_name=defn.display_name,
                description=defn.description,
                optimization_direction=defn.optimization_direction.value,
                required_prediction_type=defn.required_prediction_type.value,
                status=status,
                reason=reason,
            )

        return values, metadata

    def evaluate(
        self,
        *,
        adapter: BaseModelAdapter,
        X_test: Any,
        y_test: Any = None,
        config: EvaluationConfig,
        model_metadata: ModelMetadata | None = None,
        dataset_metadata: DatasetMetadata | None = None,
    ) -> EvaluationResult:
        """Run end-to-end model evaluation through a Phase 3 Model Adapter."""
        if not isinstance(adapter, BaseModelAdapter):
            raise ValidationError(
                "adapter must be an instance of BaseModelAdapter.",
                context={"adapter_type": type(adapter).__name__},
            )
        if not isinstance(config, EvaluationConfig):
            raise ValidationError(
                "config must be an EvaluationConfig instance.",
                context={"config_type": type(config).__name__},
            )

        start_perf = time.perf_counter()
        evaluated_at = datetime.now(timezone.utc)

        try:
            inspected_model_meta = model_metadata or adapter.inspect_metadata()
            if (
                inspected_model_meta.task_type is not None
                and inspected_model_meta.task_type != config.task_type
            ):
                reg_compatible = (
                    inspected_model_meta.task_type == TaskType.REGRESSION
                    and config.task_type == TaskType.TIME_SERIES_FORECASTING
                )
                cls_compatible = inspected_model_meta.task_type in {
                    TaskType.BINARY_CLASSIFICATION,
                    TaskType.MULTICLASS_CLASSIFICATION,
                } and config.task_type in {
                    TaskType.IMAGE_CLASSIFICATION,
                    TaskType.TEXT_CLASSIFICATION,
                    TaskType.SENTIMENT_ANALYSIS,
                    TaskType.TIME_SERIES_ANOMALY_DETECTION,
                }
                if not (reg_compatible or cls_compatible):
                    raise ValidationError(
                        f"Model task_type '{inspected_model_meta.task_type.value}' does not match "
                        f"EvaluationConfig task_type '{config.task_type.value}'.",
                        context={
                            "model_task": inspected_model_meta.task_type.value,
                            "config_task": config.task_type.value,
                        },
                    )

            policy = self._resolve_missing_value_policy(config)
            prepared = prepare_evaluation_inputs(
                X_test,
                y_test,
                task_type=config.task_type,
                missing_value_policy=policy,
            )

            metric_ids = self._requested_metrics(config)
            need_proba, need_scores = self._needs_probabilities(metric_ids, config)

            predictions = run_normalized_predictions(
                adapter,
                prepared.X_for_adapter,
                task_type=config.task_type,
                expected_samples=prepared.sample_count,
                y_true=prepared.y_true,
                need_probabilities=need_proba,
                need_decision_scores=need_scores,
                model_metadata=inspected_model_meta,
            )

            warnings: list[str] = [*prepared.warnings, *predictions.warnings]
            undefined_reasons: dict[str, str] = {}
            confusion_matrix: ConfusionMatrixResult | None = None
            class_labels: list[Any] = []
            probability_summary: ProbabilityEvaluationSummary | None = None

            if config.task_type in CLASSIFICATION_TASKS:
                assert prepared.y_true is not None
                class_labels = resolve_classification_labels(
                    prepared.y_true,
                    predictions.y_pred,
                    predictions.class_labels,
                    config,
                )

                if config.task_type in (
                    TaskType.BINARY_CLASSIFICATION,
                    TaskType.MULTICLASS_CLASSIFICATION,
                    TaskType.IMAGE_CLASSIFICATION,
                    TaskType.TEXT_CLASSIFICATION,
                    TaskType.SENTIMENT_ANALYSIS,
                ):
                    norm_opt = config.evaluation_options.get("normalize_confusion_matrix")
                    confusion_matrix = build_confusion_matrix(
                        prepared.y_true,
                        predictions.y_pred,
                        labels=class_labels,
                        normalize=str(norm_opt) if norm_opt is not None else None,
                    )

                if need_proba:
                    n_bins = int(config.evaluation_options.get("calibration_bins", 10))
                    strategy = str(config.evaluation_options.get("calibration_strategy", "uniform"))
                    probability_summary = evaluate_probabilities(
                        prepared.y_true,
                        predictions.y_proba,
                        task_type=config.task_type,
                        class_labels=class_labels,
                        positive_label=config.positive_label,
                        n_bins=n_bins,
                        strategy=strategy,
                        unavailable_reason=(
                            f"Adapter '{adapter.adapter_name}' does not support predict_proba()."
                            if not predictions.has_probabilities
                            else None
                        ),
                    )
                    warnings.extend(probability_summary.warnings)

                cls_ctx = ClassificationContext(
                    task_type=config.task_type,
                    y_true=prepared.y_true,
                    y_pred=predictions.y_pred,
                    y_proba=predictions.y_proba,
                    decision_scores=predictions.decision_scores,
                    class_labels=class_labels,
                    positive_label=config.positive_label,
                    probability_summary=probability_summary,
                    options=config.evaluation_options,
                    warnings=warnings,
                    undefined_reasons=undefined_reasons,
                )
                metrics, metric_meta = self._evaluate_metrics_list(
                    metric_ids=metric_ids,
                    task_type=config.task_type,
                    context=cls_ctx,
                    undefined_reasons=undefined_reasons,
                    warnings=warnings,
                )

            elif config.task_type in (TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING):
                assert prepared.y_true is not None
                reg_ctx = RegressionContext(
                    y_true=prepared.y_true,
                    y_pred=predictions.y_pred,
                    options=config.evaluation_options,
                    warnings=warnings,
                    undefined_reasons=undefined_reasons,
                )
                metrics, metric_meta = self._evaluate_metrics_list(
                    metric_ids=metric_ids,
                    task_type=config.task_type,
                    context=reg_ctx,
                    undefined_reasons=undefined_reasons,
                    warnings=warnings,
                )

            elif config.task_type == TaskType.CLUSTERING:
                clust_ctx = ClusteringContext(
                    X_features=prepared.X_array,
                    labels_pred=predictions.y_pred,
                    labels_true=prepared.y_true,
                    options=config.evaluation_options,
                    warnings=warnings,
                    undefined_reasons=undefined_reasons,
                )
                metrics, metric_meta = self._evaluate_metrics_list(
                    metric_ids=metric_ids,
                    task_type=config.task_type,
                    context=clust_ctx,
                    undefined_reasons=undefined_reasons,
                    warnings=warnings,
                )
            else:
                raise ValidationError(
                    f"Unsupported evaluation task type: {config.task_type.value}."
                )

            prediction_summary = _build_prediction_summary(
                task_type=config.task_type,
                prepared=prepared,
                predictions=predictions,
            )
            duration_seconds = max(0.0, time.perf_counter() - start_perf)

            return EvaluationResult(
                task_type=config.task_type,
                metrics=metrics,
                undefined_metrics=undefined_reasons,
                metric_metadata=metric_meta,
                confusion_matrix=confusion_matrix,
                class_labels=class_labels,
                prediction_summary=prediction_summary,
                sample_count=prepared.sample_count,
                excluded_sample_count=prepared.excluded_sample_count,
                probability_summary=probability_summary,
                warnings=warnings,
                duration_seconds=duration_seconds,
                evaluated_at=evaluated_at,
                model_metadata=inspected_model_meta,
                dataset_metadata=dataset_metadata,
            )

        except MetrivaError:
            raise
        except Exception as exc:
            raise EvaluationError(
                f"Evaluation execution failed: {exc}",
                context={"task_type": config.task_type.value},
                cause=exc,
            ) from exc


__all__ = ["EvaluationEngine"]
