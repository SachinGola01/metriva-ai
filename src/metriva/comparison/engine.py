"""Core ModelComparisonEngine orchestrating multi-model evaluation and ranking."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from metriva.adapters import AdapterRegistry, BaseModelAdapter, get_default_registry
from metriva.benchmarking.config import BenchmarkConfig
from metriva.benchmarking.engine import BenchmarkEngine
from metriva.benchmarking.profiler import clone_input_slice, infer_input_row_count
from metriva.comparison.config import ComparisonConfig
from metriva.comparison.constraints import (
    compute_expected_misclassification_cost,
    evaluate_business_constraints,
)
from metriva.comparison.exceptions import ComparisonError
from metriva.comparison.ranking import build_metric_comparison_table, rank_models
from metriva.comparison.recommendation import synthesize_recommendation
from metriva.comparison.results import (
    ModelCandidateRecord,
    ModelComparisonResult,
    ModelConstraintEvaluation,
    ModelExecutionStatus,
)
from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import EvaluationConfig, ModelMetadata
from metriva.core.validation import normalize_task_type
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.metrics import MetricRegistry
from metriva.generalization.config import GeneralizationConfig
from metriva.generalization.engine import GeneralizationEngine
from metriva.robustness.config import RobustnessConfig
from metriva.robustness.engine import RobustnessEngine


def _clone_target(y: Any) -> Any:
    if y is None:
        return None
    cls = type(y)
    if cls.__name__ == "Series" and cls.__module__.startswith("pandas"):
        return y.copy(deep=True)
    if cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas"):
        return y.copy(deep=True)
    if isinstance(y, np.ndarray):
        return np.array(y, copy=True)
    if isinstance(y, Sequence) and not isinstance(y, (str, bytes)):
        return list(y)
    return y


def _clone_features(X: Any) -> Any:
    n_rows = infer_input_row_count(X)
    if n_rows > 0:
        return clone_input_slice(X, 0, n_rows)
    return X


def _normalize_model_entries(
    models: Mapping[str, Any] | Sequence[Any],
) -> list[tuple[str, Any]]:
    entries: list[tuple[str, Any]] = []
    if isinstance(models, Mapping):
        for raw_name, obj in models.items():
            name = str(raw_name).strip()
            if not name:
                raise ComparisonError("Model identifiers in comparison mapping cannot be empty.")
            entries.append((name, obj))
    elif isinstance(models, Sequence) and not isinstance(models, (str, bytes)):
        for idx, item in enumerate(models, start=1):
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                name = item[0].strip()
                if not name:
                    raise ComparisonError(f"Empty model identifier at index {idx - 1}.")
                entries.append((name, item[1]))
            else:
                entries.append((f"model_{idx}", item))
    else:
        raise ComparisonError(
            "models must be a mapping {name: model} or sequence of models/(name, model)."
        )

    if len(entries) < 2:
        raise ComparisonError(
            f"At least 2 models are required for comparison (got {len(entries)}).",
            context={"model_count": len(entries)},
        )

    seen: set[str] = set()
    for name, _ in entries:
        if name in seen:
            raise ComparisonError(
                f"Duplicate model identifier '{name}' in comparison input.",
                context={"duplicate_name": name},
            )
        seen.add(name)
    return entries


def _infer_target_task(y_test: Any) -> TaskType | None:
    if y_test is None:
        return None
    arr = np.asarray(y_test)
    if arr.ndim == 2 and arr.shape[1] > 1:
        return TaskType.MULTILABEL_CLASSIFICATION
    flat = arr.ravel()
    if flat.size == 0:
        return None
    if flat.dtype.kind in {"U", "S", "O", "b", "T"}:
        n_uniq = len({str(v) for v in flat})
        return (
            TaskType.BINARY_CLASSIFICATION if n_uniq <= 2 else TaskType.MULTICLASS_CLASSIFICATION
        )
    if np.issubdtype(flat.dtype, np.integer):
        n_uniq = len(np.unique(flat))
        return (
            TaskType.BINARY_CLASSIFICATION if n_uniq <= 2 else TaskType.MULTICLASS_CLASSIFICATION
        )
    if np.issubdtype(flat.dtype, np.floating):
        return TaskType.REGRESSION
    return None


def _is_task_compatible(model_task: TaskType | None, target_task: TaskType) -> bool:
    if model_task is None:
        return True
    if model_task == target_task:
        return True
    if model_task in CLASSIFICATION_TASKS and target_task in CLASSIFICATION_TASKS:
        return (
            model_task != TaskType.MULTILABEL_CLASSIFICATION
            and target_task != TaskType.MULTILABEL_CLASSIFICATION
        )
    return False


def _default_comparison_metrics(
    task_type: TaskType,
    config: ComparisonConfig,
    metric_registry: MetricRegistry,
) -> tuple[str, list[str], list[str]]:
    warnings: list[str] = []
    if config.primary_metric is not None:
        primary = config.primary_metric.strip().lower()
    elif task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION):
        primary = "accuracy"
    elif task_type == TaskType.MULTILABEL_CLASSIFICATION:
        primary = "exact_match"
    elif task_type == TaskType.REGRESSION:
        primary = "rmse"
    else:
        primary = "silhouette"

    if not metric_registry.has(primary):
        raise ComparisonError(
            f"Unsupported primary metric '{primary}'.",
            context={"primary_metric": primary, "task_type": task_type.value},
        )
    if not metric_registry.is_compatible(primary, task_type):
        raise ComparisonError(
            f"Metric '{primary}' is incompatible with task type '{task_type.value}'.",
            context={"primary_metric": primary, "task_type": task_type.value},
        )

    if task_type == TaskType.BINARY_CLASSIFICATION:
        default_extra = [
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "specificity",
            "balanced_accuracy",
            "mcc",
        ]
    elif task_type == TaskType.MULTICLASS_CLASSIFICATION:
        default_extra = [
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "balanced_accuracy",
            "mcc",
            "roc_auc_ovr",
        ]
    elif task_type == TaskType.MULTILABEL_CLASSIFICATION:
        default_extra = ["f1_macro", "f1_micro", "jaccard_macro", "hamming_loss", "roc_auc"]
    elif task_type == TaskType.REGRESSION:
        default_extra = ["mae", "mse", "rmse", "r2", "mape", "explained_variance"]
    else:
        default_extra = ["calinski_harabasz", "davies_bouldin"]

    requested_extra: list[str] = []
    for mid in [*config.additional_metrics, *default_extra]:
        cleaned = mid.strip().lower()
        if cleaned == primary or cleaned in requested_extra:
            continue
        if not metric_registry.has(cleaned):
            if mid in config.additional_metrics:
                raise ComparisonError(
                    f"Unsupported additional metric '{cleaned}'.",
                    context={"metric": cleaned, "task_type": task_type.value},
                )
            continue
        if not metric_registry.is_compatible(cleaned, task_type):
            if mid in config.additional_metrics:
                warnings.append(
                    f"Metric '{cleaned}' is incompatible with task '{task_type.value}' "
                    "and was omitted."
                )
            continue
        requested_extra.append(cleaned)

    return primary, requested_extra, warnings


class ModelComparisonEngine:
    """Automatic multi-model comparison across quality, generalization, robustness, and compute."""

    def __init__(
        self,
        *,
        adapter_registry: AdapterRegistry | None = None,
        evaluation_engine: EvaluationEngine | None = None,
        generalization_engine: GeneralizationEngine | None = None,
        robustness_engine: RobustnessEngine | None = None,
        benchmark_engine: BenchmarkEngine | None = None,
    ) -> None:
        self.adapter_registry = adapter_registry or get_default_registry()
        self.evaluation_engine = evaluation_engine or EvaluationEngine()
        self.generalization_engine = generalization_engine or GeneralizationEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.robustness_engine = robustness_engine or RobustnessEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.benchmark_engine = benchmark_engine or BenchmarkEngine()

    def _resolve_adapter(
        self,
        obj: Any,
        *,
        framework: FrameworkType | str | None = None,
    ) -> BaseModelAdapter:
        if isinstance(obj, BaseModelAdapter):
            adapter = obj
        elif framework is not None:
            resolved_fw = (
                framework
                if isinstance(framework, FrameworkType)
                else FrameworkType(str(framework).strip().lower())
            )
            adapter = self.adapter_registry.get_adapter(obj, framework=resolved_fw)
        else:
            adapter = self.adapter_registry.get_adapter(obj)
        adapter.validate_model()
        return adapter

    def compare(
        self,
        models: Mapping[str, Any] | Sequence[Any],
        X_test: Any,
        y_test: Any = None,
        *,
        X_train: Any = None,
        y_train: Any = None,
        config: ComparisonConfig | None = None,
        artifact_paths: Mapping[str, Path | str] | None = None,
        training_times_seconds: Mapping[str, float] | None = None,
        model_load_times_ms: Mapping[str, float] | None = None,
        frameworks: Mapping[str, FrameworkType | str] | None = None,
    ) -> ModelComparisonResult:
        """Evaluate, benchmark, constrain, and rank two or more models under identical inputs."""
        start_perf = time.perf_counter()
        compared_at = datetime.now(timezone.utc)
        cfg = config or ComparisonConfig()

        raw_entries = _normalize_model_entries(models)
        if infer_input_row_count(X_test) <= 0:
            raise ComparisonError(
                "X_test must contain at least 1 sample row for model comparison."
            )

        global_warnings: list[str] = []
        resolved_adapters: dict[str, BaseModelAdapter] = {}
        resolved_metas: dict[str, ModelMetadata] = {}
        early_failures: dict[str, ModelCandidateRecord] = {}

        for name, raw_model in raw_entries:
            fw_hint = frameworks.get(name) if frameworks else None
            try:
                adapter = self._resolve_adapter(raw_model, framework=fw_hint)
                meta = adapter.inspect_metadata()
                resolved_adapters[name] = adapter
                resolved_metas[name] = meta
            except Exception as exc:
                if cfg.fail_fast:
                    raise
                early_failures[name] = ModelCandidateRecord(
                    model_name=name,
                    framework=str(fw_hint) if fw_hint else "unknown",
                    status=ModelExecutionStatus.FAILED,
                    failure_reason=str(exc),
                )

        # Determine canonical comparison TaskType
        resolved_task: TaskType | None = cfg.task_type
        if resolved_task is None:
            meta_tasks = [
                m.task_type
                for m in resolved_metas.values()
                if m.task_type is not None
            ]
            target_task = _infer_target_task(y_test)
            if target_task is not None:
                resolved_task = target_task
            elif meta_tasks:
                resolved_task = normalize_task_type(meta_tasks[0])
            else:
                resolved_task = (
                    TaskType.CLUSTERING if y_test is None else TaskType.BINARY_CLASSIFICATION
                )
        resolved_task = normalize_task_type(resolved_task)

        primary_metric, additional_metrics, metric_warns = _default_comparison_metrics(
            resolved_task, cfg, self.evaluation_engine.metric_registry
        )
        global_warnings.extend(metric_warns)
        metrics_evaluated = [primary_metric, *additional_metrics]

        # Canonical positive_label across binary models so class-ordering never flips sign
        canonical_pos_label = cfg.positive_label
        if canonical_pos_label is None and resolved_task == TaskType.BINARY_CLASSIFICATION and (
            y_test is not None
        ):
            uniques = list(np.unique(np.asarray(y_test)))
            if 1 in uniques:
                canonical_pos_label = 1
            elif len(uniques) >= 2:
                canonical_pos_label = uniques[-1]

        shared_eval_cfg = EvaluationConfig(
            task_type=resolved_task,
            primary_metric=primary_metric,
            additional_metrics=additional_metrics,
            positive_label=canonical_pos_label,
            random_seed=cfg.random_seed,
        )

        has_train_split = X_train is not None and (
            y_train is not None or resolved_task == TaskType.CLUSTERING
        )
        if cfg.run_generalization and not has_train_split:
            global_warnings.append(
                "Training dataset (X_train, y_train) was not provided; "
                "generalization analysis marked unavailable."
            )

        gen_cfg = (
            cfg.generalization
            if "generalization" in cfg.model_fields_set
            else GeneralizationConfig(
                task_type=resolved_task,
                primary_metric=primary_metric,
                additional_metrics=additional_metrics,
                random_seed=cfg.random_seed,
            )
        )
        rob_cfg = (
            cfg.robustness
            if "robustness" in cfg.model_fields_set
            else RobustnessConfig(random_seed=cfg.random_seed)
        )
        bench_cfg = (
            cfg.benchmark
            if "benchmark" in cfg.model_fields_set
            else BenchmarkConfig(random_seed=cfg.random_seed)
        )

        records: dict[str, ModelCandidateRecord] = {}
        unsupported_map: dict[str, list[str]] = {}
        benchmark_conditions: set[str] = set()
        robustness_scenario_counts: dict[str, int] = {}

        for name, _ in raw_entries:
            if name in early_failures:
                rec = early_failures[name]
                records[name] = rec
                continue

            adapter = resolved_adapters[name]
            meta = resolved_metas[name]

            if not _is_task_compatible(meta.task_type, resolved_task):
                msg = (
                    f"Model '{name}' task type '{meta.task_type}' is incompatible with "
                    f"comparison task '{resolved_task.value}'."
                )
                if cfg.fail_fast:
                    raise ComparisonError(msg, context={"model_name": name})
                records[name] = ModelCandidateRecord(
                    model_name=name,
                    framework=adapter.framework.value,
                    task_type=meta.task_type,
                    status=ModelExecutionStatus.INCOMPATIBLE,
                    failure_reason=msg,
                )
                continue

            model_warnings: list[str] = []
            model_unsupported: list[str] = []

            # 1. Core evaluation on shared X_test / y_test copies
            try:
                eval_res = self.evaluation_engine.evaluate(
                    adapter=adapter,
                    X_test=_clone_features(X_test),
                    y_test=_clone_target(y_test),
                    config=shared_eval_cfg,
                    model_metadata=meta,
                )
                model_warnings.extend(eval_res.warnings)
                for m_id, m_entry in eval_res.metric_metadata.items():
                    if m_entry.status.value != "computed" and m_entry.reason:
                        model_unsupported.append(f"{m_id}: {m_entry.reason}")
            except Exception as exc:
                if cfg.fail_fast:
                    raise
                records[name] = ModelCandidateRecord(
                    model_name=name,
                    framework=adapter.framework.value,
                    task_type=meta.task_type,
                    status=ModelExecutionStatus.FAILED,
                    failure_reason=f"Evaluation failed: {exc}",
                )
                continue

            # 2. Optional Generalization analysis (never fabricated without training data)
            gen_res = None
            if cfg.run_generalization and has_train_split:
                try:
                    gen_res = self.generalization_engine.analyze(
                        adapter,
                        X_train=_clone_features(X_train),
                        y_train=_clone_target(y_train),
                        X_test=_clone_features(X_test),
                        y_test=_clone_target(y_test),
                        config=gen_cfg,
                        model_metadata=meta,
                        positive_label=canonical_pos_label,
                    )
                    if (
                        gen_res.learning_curve
                        and not gen_res.learning_curve.executed
                        and gen_res.learning_curve.reason
                    ):
                        model_unsupported.append(
                            f"learning_curve: {gen_res.learning_curve.reason}"
                        )
                except Exception as exc:
                    model_warnings.append(f"Generalization analysis unavailable: {exc}")

            # 3. Optional Robustness analysis under identical perturbation seed
            rob_res = None
            if cfg.run_robustness and y_test is not None:
                try:
                    rob_res = self.robustness_engine.test(
                        adapter,
                        _clone_features(X_test),
                        _clone_target(y_test),
                        evaluation_config=shared_eval_cfg,
                        config=rob_cfg,
                        baseline_evaluation=eval_res,
                    )
                    applied_count = sum(1 for sc in rob_res.scenarios if sc.applied)
                    robustness_scenario_counts[name] = applied_count
                except Exception as exc:
                    model_warnings.append(f"Robustness test unavailable: {exc}")
            elif cfg.run_robustness and y_test is None:
                model_warnings.append(
                    "Robustness test skipped because target labels y_test were not supplied."
                )

            # 4. Optional Computational Performance Benchmarking
            bench_res = None
            if cfg.run_benchmark:
                raw_art = artifact_paths.get(name) if artifact_paths else None
                art_path = Path(raw_art) if raw_art is not None else None
                train_t = (
                    float(training_times_seconds[name])
                    if training_times_seconds and name in training_times_seconds
                    else None
                )
                load_t = (
                    float(model_load_times_ms[name])
                    if model_load_times_ms and name in model_load_times_ms
                    else None
                )
                try:
                    bench_res = self.benchmark_engine.benchmark(
                        adapter,
                        _clone_features(X_test),
                        model_name=name,
                        config=bench_cfg,
                        artifact_path=art_path,
                        training_time_seconds=train_t,
                        model_load_time_ms=load_t,
                    )
                    if bench_res.executed:
                        benchmark_conditions.add(bench_res.benchmark_condition_id)
                except Exception as exc:
                    model_warnings.append(f"Benchmarking unavailable: {exc}")

            rec = ModelCandidateRecord(
                model_name=name,
                framework=adapter.framework.value,
                task_type=eval_res.task_type,
                status=ModelExecutionStatus.SUCCEEDED,
                evaluation=eval_res,
                generalization=gen_res,
                robustness=rob_res,
                benchmark=bench_res,
                unsupported_capabilities=model_unsupported,
                warnings=model_warnings,
            )

            exp_cost, cost_warn = compute_expected_misclassification_cost(
                rec,
                cfg.constraints,
                positive_label=canonical_pos_label,
            )
            if cost_warn is not None:
                rec.warnings.append(cost_warn)
            if exp_cost is not None:
                rec = rec.model_copy(update={"expected_misclassification_cost": exp_cost})

            records[name] = rec
            if model_unsupported:
                unsupported_map[name] = model_unsupported

        if len(benchmark_conditions) > 1:
            global_warnings.append(
                "Benchmark condition IDs differed across models; latency comparisons should "
                "be interpreted carefully."
            )
        if len(set(robustness_scenario_counts.values())) > 1:
            global_warnings.append(
                "Models applied differing numbers of robustness scenarios; compare robustness "
                "scores with caution."
            )

        metric_table = build_metric_comparison_table(
            records,
            metrics_evaluated,
            self.evaluation_engine.metric_registry,
        )

        constraint_results: dict[str, ModelConstraintEvaluation] = {
            name: evaluate_business_constraints(rec, cfg.constraints)
            for name, rec in records.items()
        }

        ranking, effective_weights, ranking_mode = rank_models(
            records=records,
            metric_table=metric_table,
            constraint_results=constraint_results,
            primary_metric=primary_metric,
            weights=cfg.ranking_weights,
            soft_preferences=cfg.soft_preferences,
            metric_registry=self.evaluation_engine.metric_registry,
        )

        recommendation = synthesize_recommendation(
            records=records,
            metric_table=metric_table,
            ranking=ranking,
            primary_metric=primary_metric,
        )
        for rw in recommendation.warnings:
            if rw not in global_warnings:
                global_warnings.append(rw)

        duration_s = max(0.0, time.perf_counter() - start_perf)
        return ModelComparisonResult(
            task_type=resolved_task,
            primary_metric=primary_metric,
            metrics_evaluated=metrics_evaluated,
            model_names=[n for n, _ in raw_entries],
            models=records,
            metric_table=metric_table,
            ranking_weights=cfg.ranking_weights,
            effective_weights=effective_weights,
            ranking_mode=ranking_mode,
            ranking=ranking,
            constraint_results=constraint_results,
            recommendation=recommendation,
            warnings=global_warnings,
            unsupported_capabilities=unsupported_map,
            execution_metadata={
                "sample_count": infer_input_row_count(X_test),
                "has_training_split": has_train_split,
                "positive_label": canonical_pos_label,
                "random_seed": cfg.random_seed,
                "benchmark_conditions": sorted(benchmark_conditions),
            },
            duration_seconds=duration_s,
            compared_at=compared_at,
        )


__all__ = ["ModelComparisonEngine"]
