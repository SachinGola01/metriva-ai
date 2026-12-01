"""Deterministic, leakage-free learning curve generation using cloned estimators."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.sklearn import SklearnAdapter
from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import EvaluationConfig
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.metrics import OptimizationDirection
from metriva.generalization.config import LearningCurveConfig
from metriva.generalization.results import LearningCurvePoint, LearningCurveReport


def _slice_rows(data: Any, indices: np.ndarray[Any, Any]) -> Any:
    """Slice rows safely from DataFrames, Series, NumPy arrays, or Python sequences."""
    cls = type(data)
    if cls.__name__ in {"DataFrame", "Series"} and cls.__module__.startswith("pandas"):
        return data.iloc[indices]
    if isinstance(data, np.ndarray):
        return data[indices]
    return [data[int(idx)] for idx in indices.tolist()]


def _classify_score_trend(
    values: list[float],
    direction: OptimizationDirection,
    tol: float = 0.015,
) -> str:
    if len(values) < 2:
        return "insufficient_points"
    delta = values[-1] - values[0]
    scale = max(abs(values[0]), abs(values[-1]), 1.0)
    if abs(delta) <= tol * scale:
        return "stable"
    if direction == OptimizationDirection.MINIMIZE:
        return "improving" if delta < 0.0 else "degrading"
    return "improving" if delta > 0.0 else "degrading"


def _classify_gap_trend(gaps: list[float], tol: float = 0.015) -> str:
    if len(gaps) < 2:
        return "insufficient_points"
    delta = gaps[-1] - gaps[0]
    if abs(delta) <= tol:
        return "stable"
    return "widening" if delta > 0.0 else "narrowing"


def generate_learning_curves(
    adapter: BaseModelAdapter,
    *,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    task_type: TaskType,
    primary_metric: str,
    direction: OptimizationDirection,
    config: LearningCurveConfig,
    evaluation_engine: EvaluationEngine,
    positive_label: Any = None,
    seed: int = 42,
) -> LearningCurveReport:
    """Generate deterministic learning curves by cloning sklearn-compatible estimators.

    Never modifies the user-provided estimator in place, and clearly marks
    unsupported non-sklearn artifacts without silently failing.
    """
    if not config.enabled:
        return LearningCurveReport(
            supported=False,
            executed=False,
            reason="Learning curve generation disabled by configuration.",
            metric_id=primary_metric,
            optimization_direction=direction,
        )

    if X_train is None or y_train is None or X_test is None or y_test is None:
        return LearningCurveReport(
            supported=False,
            executed=False,
            reason=(
                "Both training and validation/test datasets with labels are required "
                "for learning curve analysis."
            ),
            metric_id=primary_metric,
            optimization_direction=direction,
        )

    if adapter.framework != FrameworkType.SCIKIT_LEARN:
        return LearningCurveReport(
            supported=False,
            executed=False,
            reason=(
                f"Learning-curve retraining is only supported for scikit-learn-compatible "
                f"estimators; adapter '{adapter.framework.value}' supports evaluation only."
            ),
            metric_id=primary_metric,
            optimization_direction=direction,
        )

    sklearn_base = importlib.import_module("sklearn.base")
    raw_model = adapter.model
    if not isinstance(raw_model, sklearn_base.BaseEstimator) or not callable(
        getattr(raw_model, "fit", None)
    ):
        return LearningCurveReport(
            supported=False,
            executed=False,
            reason="Model object does not implement a clonable scikit-learn fit contract.",
            metric_id=primary_metric,
            optimization_direction=direction,
        )

    # Probe safe cloning BEFORE any fitting loop so non-clonable custom estimators fail clearly.
    try:
        probe_clone = sklearn_base.clone(raw_model)
        del probe_clone
    except Exception as exc:
        return LearningCurveReport(
            supported=False,
            executed=False,
            reason=f"Estimator could not be safely cloned for retraining: {exc}",
            metric_id=primary_metric,
            optimization_direction=direction,
        )

    y_arr = np.asarray(y_train)
    n_train = int(y_arr.shape[0])
    if n_train < config.min_samples_per_subset:
        return LearningCurveReport(
            supported=True,
            executed=False,
            reason=(
                f"Training dataset has {n_train} samples, fewer than "
                f"min_samples_per_subset={config.min_samples_per_subset}."
            ),
            metric_id=primary_metric,
            optimization_direction=direction,
        )

    is_classification = task_type in CLASSIFICATION_TASKS and task_type != (
        TaskType.MULTILABEL_CLASSIFICATION
    )
    sklearn_ms = importlib.import_module("sklearn.model_selection")
    warnings: list[str] = []
    eval_cfg = EvaluationConfig(
        task_type=task_type,
        primary_metric=primary_metric,
        additional_metrics=[],
        positive_label=positive_label,
        random_seed=seed,
    )

    unique_classes, class_counts = (
        np.unique(y_arr, return_counts=True) if is_classification else (np.array([]), np.array([]))
    )
    min_class_count = int(np.min(class_counts)) if len(class_counts) > 0 else 0
    can_stratify = is_classification and config.stratify_classification and min_class_count >= 2

    points: list[LearningCurvePoint] = []
    seen_counts: set[int] = set()

    for step_idx, frac in enumerate(config.train_sizes):
        target_n = max(1, round(frac * n_train))
        if frac == 1.0:
            target_n = n_train
        if target_n in seen_counts:
            continue
        if target_n < config.min_samples_per_subset:
            warnings.append(
                f"Skipped subset fraction {frac:.2f} ({target_n} samples < "
                f"min_samples_per_subset={config.min_samples_per_subset})."
            )
            continue
        if is_classification and len(unique_classes) >= 2 and target_n < len(unique_classes):
            warnings.append(
                f"Skipped subset fraction {frac:.2f} ({target_n} samples < "
                f"{len(unique_classes)} classes)."
            )
            continue

        seen_counts.add(target_n)
        tr_scores: list[float] = []
        va_scores: list[float] = []

        if target_n >= n_train:
            # Fit clone on full training set, plus K-fold splits for validation stability estimate.
            index_batches: list[np.ndarray[Any, Any]] = [np.arange(n_train, dtype=int)]
            if n_train >= max(config.min_samples_per_subset, config.n_splits * 2):
                split_cap = min_class_count if can_stratify else n_train
                effective_splits = min(config.n_splits, split_cap)
                if effective_splits >= 2:
                    splitter = (
                        sklearn_ms.StratifiedKFold(
                            n_splits=effective_splits,
                            shuffle=config.shuffle,
                            random_state=seed if config.shuffle else None,
                        )
                        if can_stratify
                        else sklearn_ms.KFold(
                            n_splits=effective_splits,
                            shuffle=config.shuffle,
                            random_state=seed if config.shuffle else None,
                        )
                    )
                    try:
                        fold_scores: list[float] = []
                        for tr_fold, va_fold in splitter.split(
                            np.zeros((n_train, 1)), y_arr if can_stratify else None
                        ):
                            clone_est = sklearn_base.clone(raw_model)
                            if hasattr(clone_est, "get_params") and (
                                "random_state" in clone_est.get_params()
                            ):
                                clone_est.set_params(random_state=seed)
                            X_fold_tr = _slice_rows(X_train, tr_fold)
                            y_fold_tr = _slice_rows(y_train, tr_fold)
                            if is_classification and len(np.unique(np.asarray(y_fold_tr))) < 2:
                                continue
                            clone_est.fit(X_fold_tr, y_fold_tr)
                            fold_adapter = SklearnAdapter(clone_est)
                            va_fold_res = evaluation_engine.evaluate(
                                adapter=fold_adapter,
                                X_test=_slice_rows(X_train, va_fold),
                                y_test=_slice_rows(y_train, va_fold),
                                config=eval_cfg,
                            )
                            score_val = va_fold_res.metrics.get(primary_metric)
                            if score_val is not None:
                                fold_scores.append(float(score_val))
                    except Exception as exc:
                        warnings.append(f"CV stability folds partially skipped: {exc}")
                        fold_scores = []
                else:
                    fold_scores = []
            else:
                fold_scores = []
        else:
            fold_scores = []
            n_repeats = config.n_splits
            use_strat = (
                can_stratify
                and target_n >= len(unique_classes)
                and (n_train - target_n) >= 1
            )
            if use_strat and target_n >= len(unique_classes):
                # Ensure test_size leaves at least 1 sample for StratifiedShuffleSplit.
                splitter = sklearn_ms.StratifiedShuffleSplit(
                    n_splits=n_repeats,
                    train_size=target_n,
                    random_state=seed + step_idx,
                )
            else:
                splitter = sklearn_ms.ShuffleSplit(
                    n_splits=n_repeats,
                    train_size=target_n,
                    random_state=seed + step_idx,
                )
            try:
                index_batches = [
                    np.sort(tr_idx)
                    for tr_idx, _ in splitter.split(
                        np.zeros((n_train, 1)), y_arr if use_strat else None
                    )
                ]
            except Exception:
                rng = np.random.default_rng(seed + step_idx)
                index_batches = [
                    np.sort(rng.choice(n_train, size=target_n, replace=False))
                    for _ in range(n_repeats)
                ]

        for rep_idx, subset_indices in enumerate(index_batches):
            X_sub = _slice_rows(X_train, subset_indices)
            y_sub = _slice_rows(y_train, subset_indices)
            if is_classification and len(np.unique(np.asarray(y_sub))) < 2:
                continue
            try:
                clone_est = sklearn_base.clone(raw_model)
                if hasattr(clone_est, "get_params") and "random_state" in clone_est.get_params():
                    clone_est.set_params(random_state=seed + rep_idx)
                clone_est.fit(X_sub, y_sub)
                sub_adapter = SklearnAdapter(clone_est)
                tr_res = evaluation_engine.evaluate(
                    adapter=sub_adapter, X_test=X_sub, y_test=y_sub, config=eval_cfg
                )
                va_res = evaluation_engine.evaluate(
                    adapter=sub_adapter, X_test=X_test, y_test=y_test, config=eval_cfg
                )
                tr_val = tr_res.metrics.get(primary_metric)
                va_val = va_res.metrics.get(primary_metric)
                if tr_val is not None and va_val is not None:
                    tr_scores.append(float(tr_val))
                    va_scores.append(float(va_val))
            except Exception as exc:
                warnings.append(f"Learning-curve fit failed at n={target_n}: {exc}")

        if not tr_scores or not va_scores:
            continue

        mean_tr = float(np.mean(tr_scores))
        mean_va = float(np.mean(va_scores))
        gap_pt = (
            float(mean_va - mean_tr)
            if direction == OptimizationDirection.MINIMIZE
            else float(mean_tr - mean_va)
        )
        point_fold_scores = fold_scores if (target_n >= n_train and fold_scores) else va_scores
        va_std = float(np.std(point_fold_scores, ddof=0)) if len(point_fold_scores) > 1 else None
        tr_std = float(np.std(tr_scores, ddof=0)) if len(tr_scores) > 1 else None

        points.append(
            LearningCurvePoint(
                subset_fraction=float(frac),
                train_size=int(target_n),
                train_score=mean_tr,
                validation_score=mean_va,
                train_std=tr_std,
                validation_std=va_std,
                generalization_gap=gap_pt,
                fold_validation_scores=[float(s) for s in point_fold_scores],
            )
        )

    if not points:
        return LearningCurveReport(
            supported=True,
            executed=False,
            reason=(
                "No valid learning-curve subsets met sample/class requirements."
            ),
            metric_id=primary_metric,
            optimization_direction=direction,
            warnings=warnings,
        )

    tr_vals = [p.train_score for p in points if p.train_score is not None]
    va_vals = [p.validation_score for p in points if p.validation_score is not None]
    gap_vals = [p.generalization_gap for p in points if p.generalization_gap is not None]

    # Collect overall validation std across curve subsets and full-set CV folds.
    all_val_stds = [p.validation_std for p in points if p.validation_std is not None]
    across_subsets_std = float(np.std(va_vals, ddof=0)) if len(va_vals) > 1 else 0.0
    max_fold_std = max(all_val_stds) if all_val_stds else 0.0
    combined_val_std = float(max(across_subsets_std, max_fold_std))

    return LearningCurveReport(
        supported=True,
        executed=True,
        metric_id=primary_metric,
        optimization_direction=direction,
        points=points,
        train_trend=_classify_score_trend(tr_vals, direction),
        validation_trend=_classify_score_trend(va_vals, direction),
        gap_trend=_classify_gap_trend(gap_vals),
        validation_score_std=combined_val_std,
        mean_validation_score=float(np.mean(va_vals)) if va_vals else None,
        warnings=warnings,
    )


__all__ = ["generate_learning_curves"]
