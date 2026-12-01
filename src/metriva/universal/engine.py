"""UniversalAuditEngine orchestrating Vision, NLP, Time Series, and Adversarial auditing."""

from __future__ import annotations

import importlib
import importlib.util
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np

from metriva.adapters.base import BaseModelAdapter
from metriva.core.constants import DEFAULT_PRIMARY_METRIC_BY_TASK
from metriva.core.enums import ModelDomain, TaskType
from metriva.core.exceptions import MetrivaError
from metriva.core.models import DatasetMetadata, EvaluationConfig, ModelMetadata
from metriva.core.validation import (
    infer_domain_from_task,
    normalize_model_domain,
    normalize_task_type,
)
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.metrics import OptimizationDirection
from metriva.universal.adversarial import run_adversarial_test
from metriva.universal.config import UniversalAuditConfig
from metriva.universal.exceptions import DomainValidationError, UniversalDomainError
from metriva.universal.nlp import (
    analyze_sentiment_or_text_errors,
    audit_text_data_quality,
    test_text_robustness,
)
from metriva.universal.results import (
    AdversarialAssessmentReport,
    DomainPerturbationScenarioResult,
    ImageDataQualityReport,
    ObjectDetectionEvaluationReport,
    SentimentAnalysisReport,
    TextDataQualityReport,
    TimeSeriesAnomalyReport,
    TimeSeriesDataQualityReport,
    UniversalDomainResult,
)
from metriva.universal.time_series import (
    audit_time_series_quality,
    evaluate_time_series_anomaly,
    test_time_series_robustness,
)
from metriva.universal.vision import (
    audit_image_data_quality,
    evaluate_object_detection,
    test_image_robustness,
)


def _optional_deps_status() -> dict[str, bool]:
    return {
        "pillow": importlib.util.find_spec("PIL") is not None,
        "nltk": importlib.util.find_spec("nltk") is not None,
        "pandas": importlib.util.find_spec("pandas") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "tensorflow": importlib.util.find_spec("tensorflow") is not None,
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
    }


def _skm_metric_fn(metric_id: str) -> tuple[Any, OptimizationDirection]:
    skm = importlib.import_module("sklearn.metrics")
    if metric_id == "accuracy":
        return lambda yt, yp: float(skm.accuracy_score(yt, yp)), OptimizationDirection.MAXIMIZE
    if metric_id == "f1_macro":
        return (
            lambda yt, yp: float(skm.f1_score(yt, yp, average="macro", zero_division=0)),
            OptimizationDirection.MAXIMIZE,
        )
    if metric_id == "f1":
        return (
            lambda yt, yp: float(skm.f1_score(yt, yp, average="weighted", zero_division=0)),
            OptimizationDirection.MAXIMIZE,
        )
    if metric_id == "mae":
        return (
            lambda yt, yp: float(skm.mean_absolute_error(yt, yp)),
            OptimizationDirection.MINIMIZE,
        )
    return (
        lambda yt, yp: float(np.sqrt(skm.mean_squared_error(yt, yp))),
        OptimizationDirection.MINIMIZE,
    )


class UniversalAuditEngine:
    """Shared Core orchestrator for Vision, NLP, Time Series, and Defensive Adversarial checks."""

    def __init__(self, evaluation_engine: EvaluationEngine | None = None) -> None:
        self.evaluation_engine = evaluation_engine or EvaluationEngine()

    def audit(
        self,
        adapter: BaseModelAdapter | None,
        X: Any,
        y: Any = None,
        *,
        domain: ModelDomain | str | None = None,
        task_type: TaskType | str | None = None,
        primary_metric: str | None = None,
        additional_metrics: Sequence[str] | None = None,
        evaluation_config: EvaluationConfig | None = None,
        test_X: Any = None,
        test_y: Any = None,
        timestamp_column: str | None = None,
        timestamps: Sequence[Any] | None = None,
        test_timestamps: Sequence[Any] | None = None,
        annotations: Sequence[Any] | None = None,
        config: UniversalAuditConfig | None = None,
        model_metadata: ModelMetadata | None = None,
        dataset_metadata: DatasetMetadata | None = None,
    ) -> UniversalDomainResult:
        """Audit a model and/or dataset across Vision, NLP, or Time Series workflows."""
        start_perf = time.perf_counter()
        cfg = config or UniversalAuditConfig()

        resolved_task: TaskType | None = None
        if evaluation_config is not None:
            resolved_task = evaluation_config.task_type
        elif task_type is not None:
            resolved_task = normalize_task_type(task_type)

        if domain is not None:
            resolved_domain = normalize_model_domain(domain)
        elif resolved_task is not None:
            resolved_domain = infer_domain_from_task(resolved_task)
        else:
            raise DomainValidationError(
                "Either `domain` or `task_type` must be supplied to UniversalAuditEngine.audit()."
            )

        meta = model_metadata or (adapter.inspect_metadata() if adapter is not None else None)
        caps_used: dict[str, Any] = {}
        if adapter is not None:
            caps_used = adapter.get_capabilities().summary()

        eval_res = None
        det_res: ObjectDetectionEvaluationReport | None = None
        anom_res: TimeSeriesAnomalyReport | None = None
        sent_res: SentimentAnalysisReport | None = None
        img_q: ImageDataQualityReport | None = None
        txt_q: TextDataQualityReport | None = None
        ts_q: TimeSeriesDataQualityReport | None = None
        rob_scenarios: list[DomainPerturbationScenarioResult] = []
        adv_report: AdversarialAssessmentReport | None = None
        unsupported: dict[str, str] = {}
        warnings: list[str] = []
        limitations: list[str] = []

        try:
            # 1. Domain Data Quality
            if cfg.include_data_quality:
                if resolved_domain == ModelDomain.VISION:
                    img_q, _v_contract = audit_image_data_quality(
                        X,
                        y=y,
                        annotations=annotations,
                        config=cfg.vision,
                    )
                    warnings.extend(img_q.warnings)
                elif resolved_domain == ModelDomain.NLP:
                    txt_q, _n_contract = audit_text_data_quality(
                        X,
                        y=y,
                        test_X=test_X,
                        config=cfg.nlp,
                    )
                    warnings.extend(txt_q.warnings)
                elif resolved_domain == ModelDomain.TIME_SERIES:
                    ts_q = audit_time_series_quality(
                        X,
                        timestamp_column=timestamp_column,
                        timestamps=timestamps,
                        test_X=test_X,
                        test_timestamps=test_timestamps,
                        config=cfg.time_series,
                    )
                    warnings.extend(ts_q.warnings)

            # 2. Evaluation & Domain Robustness (when adapter & ground truth exist)
            if adapter is not None and resolved_task is not None and cfg.include_evaluation:
                if resolved_task == TaskType.OBJECT_DETECTION:
                    if annotations is None and y is None:
                        unsupported["object_detection"] = (
                            "Object detection evaluation requires ground-truth annotations/y."
                        )
                    else:
                        gt_ann = annotations if annotations is not None else y
                        pred_ann = adapter.predict(X)
                        det_res = evaluate_object_detection(
                            gt_ann,
                            pred_ann,
                            iou_threshold=cfg.vision.iou_threshold,
                        )
                        warnings.extend(det_res.warnings)
                elif resolved_task == TaskType.TIME_SERIES_ANOMALY_DETECTION:
                    if y is None:
                        unsupported["anomaly_detection"] = (
                            "Anomaly detection evaluation requires binary labels y."
                        )
                    else:
                        y_pred_raw = adapter.predict(X)
                        anom_res = evaluate_time_series_anomaly(y, y_pred_raw)
                        if cfg.include_robustness:
                            metric_fn = lambda yt, yp: evaluate_time_series_anomaly(yt, yp).f1  # noqa: E731
                            rob_scenarios = test_time_series_robustness(
                                adapter,
                                X,
                                y,
                                baseline_metric_value=anom_res.f1,
                                baseline_predictions=np.asarray(y_pred_raw),
                                metric_fn=metric_fn,
                                direction=OptimizationDirection.MAXIMIZE,
                                config=cfg.time_series,
                            )
                        if cfg.include_adversarial or cfg.adversarial.enabled:
                            adv_fn = lambda yt, yp: evaluate_time_series_anomaly(yt, yp).f1  # noqa: E731
                            adv_report = run_adversarial_test(
                                adapter,
                                X,
                                y,
                                domain=resolved_domain,
                                baseline_metric_value=anom_res.f1,
                                baseline_predictions=np.asarray(y_pred_raw),
                                metric_fn=adv_fn,
                                direction=OptimizationDirection.MAXIMIZE,
                                config=cfg.adversarial.model_copy(update={"enabled": True}),
                            )
                elif y is not None:
                    default_metric = DEFAULT_PRIMARY_METRIC_BY_TASK[resolved_task]
                    eff_primary = primary_metric or default_metric
                    if additional_metrics is not None:
                        eff_add = list(additional_metrics)
                    elif resolved_task == TaskType.TIME_SERIES_FORECASTING:
                        eff_add = [
                            m
                            for m in ("mae", "rmse", "r2", "forecast_bias")
                            if m != eff_primary
                        ]
                    elif resolved_task in {
                        TaskType.IMAGE_CLASSIFICATION,
                        TaskType.TEXT_CLASSIFICATION,
                        TaskType.SENTIMENT_ANALYSIS,
                    }:
                        eff_add = [
                            m
                            for m in ("accuracy", "f1_macro", "precision_macro", "recall_macro")
                            if m != eff_primary
                        ]
                    else:
                        eff_add = []
                    eff_eval_cfg = evaluation_config or EvaluationConfig(
                        task_type=resolved_task,
                        primary_metric=eff_primary,
                        additional_metrics=eff_add,
                        random_seed=cfg.random_seed,
                        evaluation_options=(
                            {"top_k": cfg.vision.top_k}
                            if resolved_domain == ModelDomain.VISION
                            else {}
                        ),
                    )
                    # Align inferred task metadata if adapter defaulted to generic tabular task
                    eval_model_meta = meta
                    if (
                        eval_model_meta is not None
                        and eval_model_meta.task_type is not None
                        and eval_model_meta.task_type != eff_eval_cfg.task_type
                    ):
                        eval_model_meta = eval_model_meta.model_copy(
                            update={"task_type": eff_eval_cfg.task_type}
                        )

                    eval_res = self.evaluation_engine.evaluate(
                        adapter=adapter,
                        X_test=X,
                        y_test=y,
                        config=eff_eval_cfg,
                        model_metadata=eval_model_meta,
                        dataset_metadata=dataset_metadata,
                    )
                    warnings.extend(eval_res.warnings)
                    base_pred = np.asarray(adapter.predict(X))
                    base_metric_val = eval_res.metrics.get(eff_eval_cfg.primary_metric)

                    if resolved_domain == ModelDomain.NLP and resolved_task in (
                        TaskType.SENTIMENT_ANALYSIS,
                        TaskType.TEXT_CLASSIFICATION,
                    ):
                        proba: Any = None
                        if adapter.get_capabilities().predict_proba is True:
                            try:
                                proba = np.asarray(adapter.predict_proba(X))
                            except Exception:
                                proba = None
                        sent_res = analyze_sentiment_or_text_errors(
                            np.asarray(y).ravel(),
                            base_pred.ravel(),
                            y_proba=proba,
                            low_confidence_threshold=cfg.nlp.low_confidence_threshold,
                        )
                        limitations.append(
                            "Simple text transformations measure surface sensitivity and do not "
                            "constitute complete semantic robustness certification."
                        )

                    if base_metric_val is not None:
                        m_fn, m_dir = _skm_metric_fn(eff_eval_cfg.primary_metric)
                        if cfg.include_robustness:
                            if resolved_domain == ModelDomain.VISION:
                                rob_scenarios = test_image_robustness(
                                    adapter,
                                    X,
                                    y,
                                    baseline_metric_value=base_metric_val,
                                    baseline_predictions=base_pred,
                                    metric_fn=m_fn,
                                    direction=m_dir,
                                    config=cfg.vision,
                                )
                            elif resolved_domain == ModelDomain.NLP:
                                rob_scenarios = test_text_robustness(
                                    adapter,
                                    X,
                                    y,
                                    baseline_metric_value=base_metric_val,
                                    baseline_predictions=base_pred,
                                    metric_fn=m_fn,
                                    direction=m_dir,
                                    config=cfg.nlp,
                                )
                            elif resolved_domain == ModelDomain.TIME_SERIES:
                                rob_scenarios = test_time_series_robustness(
                                    adapter,
                                    X,
                                    y,
                                    baseline_metric_value=base_metric_val,
                                    baseline_predictions=base_pred,
                                    metric_fn=m_fn,
                                    direction=m_dir,
                                    config=cfg.time_series,
                                )

                        if cfg.include_adversarial or cfg.adversarial.enabled:
                            adv_report = run_adversarial_test(
                                adapter,
                                X,
                                y,
                                domain=resolved_domain,
                                baseline_metric_value=base_metric_val,
                                baseline_predictions=base_pred,
                                metric_fn=m_fn,
                                direction=m_dir,
                                config=cfg.adversarial.model_copy(update={"enabled": True}),
                            )

            # Record any skipped/unsupported perturbations explicitly
            for sc in rob_scenarios:
                if not sc.executed and sc.unsupported_reason:
                    unsupported[sc.strategy] = sc.unsupported_reason

            if adv_report is not None:
                limitations.append(adv_report.certification_disclaimer)

            duration = max(0.0, time.perf_counter() - start_perf)
            return UniversalDomainResult(
                domain=resolved_domain,
                task_type=resolved_task,
                model_name=meta.model_name if meta is not None else None,
                framework=meta.framework.value if meta is not None else "data_only",
                evaluation=eval_res,
                object_detection=det_res,
                anomaly_evaluation=anom_res,
                sentiment_analysis=sent_res,
                image_quality=img_q,
                text_quality=txt_q,
                time_series_quality=ts_q,
                robustness_scenarios=rob_scenarios,
                adversarial=adv_report,
                capabilities_used=caps_used,
                unsupported_operations=unsupported,
                optional_dependencies=_optional_deps_status(),
                warnings=list(dict.fromkeys(warnings)),
                limitations=list(dict.fromkeys(limitations)),
                duration_seconds=round(duration, 6),
                audited_at=datetime.now(timezone.utc),
            )
        except MetrivaError:
            raise
        except Exception as exc:
            raise UniversalDomainError(
                f"Universal domain audit failed ({resolved_domain.value}): {exc}",
                context={"domain": resolved_domain.value},
                cause=exc,
            ) from exc


__all__ = ["UniversalAuditEngine"]
