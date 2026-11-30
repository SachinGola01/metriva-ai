"""Dedicated Perturbation Analysis Engine for controlled model sensitivity testing."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.registry import get_default_registry
from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.exceptions import MetrivaError
from metriva.core.models import DatasetMetadata, ModelMetadata
from metriva.robustness._inputs import (
    TabularInputs,
    clone_inputs_for_adapter,
    inspect_tabular_inputs,
    set_column_values,
    slice_inputs,
    subsample_indices,
)
from metriva.robustness.config import PerturbationConfig, PerturbationStrategy
from metriva.robustness.exceptions import PerturbationError
from metriva.robustness.results import (
    PerturbationAnalysisReport,
    PerturbationExperimentResult,
    PerturbationFeatureSummary,
)


def resolve_adapter(
    model_or_adapter: Any,
    *,
    framework: FrameworkType | None = None,
    adapter_name: str | None = None,
) -> BaseModelAdapter:
    """Return a validated BaseModelAdapter from a raw model or existing adapter."""
    if isinstance(model_or_adapter, BaseModelAdapter):
        model_or_adapter.validate_model()
        return model_or_adapter
    return get_default_registry().get_adapter(
        model_or_adapter,
        framework=framework,
        adapter_name=adapter_name,
        validate=True,
    )


def _infer_task_kind(
    y_pred: npt.NDArray[Any],
    task_type: TaskType | None,
) -> str:
    if task_type == TaskType.REGRESSION:
        return "regression"
    if task_type in CLASSIFICATION_TASKS:
        return "classification"
    if task_type == TaskType.CLUSTERING:
        return "classification"
    if y_pred.ndim > 1:
        return "classification"
    if np.issubdtype(y_pred.dtype, np.floating):
        finite = y_pred[np.isfinite(y_pred)]
        if len(finite) > 0 and not np.all(np.equal(np.mod(finite, 1.0), 0.0)):
            return "regression"
    return "classification"


def _apply_column_perturbation(
    values: npt.NDArray[Any],
    *,
    col_kind: str,
    strategy: PerturbationStrategy,
    intensity: float,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[Any] | None, bool, str | None]:
    """Generate perturbed copy of a single column according to strategy and feature type."""
    n = len(values)
    if col_kind == "numeric":
        arr = values.astype(float, copy=True)
        finite_mask = np.isfinite(arr)
        finite_vals = arr[finite_mask]
        if len(finite_vals) == 0:
            return None, False, "Column contains no finite numeric values."

        if strategy == PerturbationStrategy.GAUSSIAN_NOISE:
            std = float(np.std(finite_vals))
            scale = std if std > 1e-12 else max(1.0, abs(float(np.mean(finite_vals)))) * 0.05
            noise = rng.normal(loc=0.0, scale=intensity * scale, size=n)
            arr[finite_mask] = arr[finite_mask] + noise[finite_mask]
            return arr, False, None

        if strategy == PerturbationStrategy.SMALL_VARIATION:
            std = float(np.std(finite_vals))
            mag = np.maximum(np.abs(arr[finite_mask]), std if std > 1e-12 else 1.0)
            deltas = rng.uniform(-intensity, intensity, size=int(np.sum(finite_mask)))
            arr[finite_mask] = arr[finite_mask] + (deltas * mag * 0.25)
            return arr, False, None

        if strategy == PerturbationStrategy.FEATURE_MASKING:
            mask_val = float(np.median(finite_vals))
            arr[:] = mask_val
            return arr, True, None

        if strategy == PerturbationStrategy.MISSING_VALUE:
            frac = min(0.50, max(0.05, intensity))
            mask_count = max(1, round(frac * n))
            chosen = rng.choice(n, size=min(n, mask_count), replace=False)
            arr[chosen] = np.nan
            return arr, True, None

        if strategy == PerturbationStrategy.SCALING_VARIATION:
            factor = 1.0 + intensity
            arr[finite_mask] = arr[finite_mask] * factor
            return arr, True, None

        if strategy == PerturbationStrategy.DISTRIBUTION_SHIFT:
            std = float(np.std(finite_vals))
            shift_scale = std if std > 1e-12 else max(1.0, abs(float(np.mean(finite_vals)))) * 0.1
            arr[finite_mask] = arr[finite_mask] + (intensity * 2.0 * shift_scale)
            return arr, True, None

        return None, False, f"Strategy '{strategy.value}' is not applicable to numeric features."

    # Categorical or boolean column handling
    valid_indices = [
        i
        for i, val in enumerate(values)
        if val is not None and not (isinstance(val, float) and np.isnan(val))
    ]
    if not valid_indices:
        return None, False, "Column contains no non-missing discrete values."

    unique_vals: list[Any] = []
    seen_reprs: set[str] = set()
    for i in valid_indices:
        val = values[i]
        key = repr(val)
        if key not in seen_reprs:
            seen_reprs.add(key)
            unique_vals.append(val)

    if strategy == PerturbationStrategy.CATEGORICAL_SWAP:
        if len(unique_vals) < 2:
            return None, False, "Column has fewer than 2 distinct categories to swap."
        out = np.array(values, dtype=object, copy=True)
        frac = min(1.0, max(0.05, intensity))
        swap_count = max(1, round(frac * len(valid_indices)))
        chosen_pos = rng.choice(
            len(valid_indices), size=min(len(valid_indices), swap_count), replace=False
        )
        for pos in chosen_pos:
            row_idx = valid_indices[int(pos)]
            current = out[row_idx]
            alternatives = [cand for cand in unique_vals if repr(cand) != repr(current)]
            out[row_idx] = alternatives[int(rng.integers(0, len(alternatives)))]
        return out, False, None

    if strategy == PerturbationStrategy.FEATURE_MASKING:
        counts = Counter(repr(values[i]) for i in valid_indices)
        most_common_repr = counts.most_common(1)[0][0]
        mode_val = next(val for val in unique_vals if repr(val) == most_common_repr)
        out = np.empty(n, dtype=object)
        out[:] = mode_val
        return out, False, None

    if strategy == PerturbationStrategy.MISSING_VALUE:
        out = np.array(values, dtype=object, copy=True)
        frac = min(0.50, max(0.05, intensity))
        mask_count = max(1, round(frac * n))
        chosen = rng.choice(n, size=min(n, mask_count), replace=False)
        out[chosen] = np.nan
        return out, True, None

    if strategy == PerturbationStrategy.DISTRIBUTION_SHIFT:
        if len(unique_vals) < 2:
            return None, False, "Column has fewer than 2 distinct categories to shift."
        counts = Counter(repr(values[i]) for i in valid_indices)
        least_common_repr = counts.most_common()[-1][0]
        target_val = next(val for val in unique_vals if repr(val) == least_common_repr)
        out = np.array(values, dtype=object, copy=True)
        frac = min(0.75, max(0.10, intensity))
        shift_count = max(1, round(frac * len(valid_indices)))
        chosen_pos = rng.choice(
            len(valid_indices), size=min(len(valid_indices), shift_count), replace=False
        )
        for pos in chosen_pos:
            out[valid_indices[int(pos)]] = target_val
        return out, False, None

    return None, False, f"Strategy '{strategy.value}' is not applicable to discrete features."


def build_perturbed_dataset(
    tabular: TabularInputs,
    *,
    strategy: PerturbationStrategy,
    intensity: float,
    seed: int,
    target_indices: Sequence[int] | None = None,
) -> tuple[Any | None, list[str], str | None]:
    """Create a fresh perturbed copy of inputs across target columns without mutating inputs."""
    rng = np.random.default_rng(seed)
    indices = (
        list(target_indices)
        if target_indices is not None
        else list(range(tabular.feature_count))
    )
    cloned = clone_inputs_for_adapter(tabular)
    changed_cols: list[str] = []
    last_skip: str | None = None

    num_set = set(tabular.numeric_indices)
    for col_idx in indices:
        col_kind = "numeric" if col_idx in num_set else "discrete"
        col_vals = tabular.array_values[:, col_idx]
        perturbed_col, allow_float_cast, skip_reason = _apply_column_perturbation(
            col_vals,
            col_kind=col_kind,
            strategy=strategy,
            intensity=intensity,
            rng=rng,
        )
        if perturbed_col is None:
            last_skip = skip_reason
            continue
        cloned = set_column_values(
            cloned,
            tabular,
            col_idx,
            perturbed_col,
            allow_float_cast=allow_float_cast,
        )
        changed_cols.append(tabular.feature_names[col_idx])

    if not changed_cols:
        return None, [], last_skip or f"No eligible features for strategy '{strategy.value}'."
    return cloned, changed_cols, None


def _try_predict_proba(
    adapter: BaseModelAdapter,
    inputs: Any,
    has_proba: bool,
) -> npt.NDArray[np.float64] | None:
    if not has_proba:
        return None
    try:
        raw = adapter.predict_proba(inputs)
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if not np.all(np.isfinite(arr)):
            return None
        return arr
    except Exception:
        return None


def _compare_predictions(
    *,
    y_base: npt.NDArray[Any],
    y_pert: npt.NDArray[Any],
    proba_base: npt.NDArray[np.float64] | None,
    proba_pert: npt.NDArray[np.float64] | None,
    task_kind: str,
    regression_relative_tolerance: float,
) -> dict[str, Any]:
    """Compute consistency, label flips, regression deviations, and probability shift."""
    n = len(y_base)
    if task_kind == "classification":
        equal_mask = (
            np.all(y_base == y_pert, axis=1) if y_base.ndim > 1 else y_base == y_pert
        )
        flip_count = int(n - int(np.sum(equal_mask)))
        consistency = float(np.sum(equal_mask) / n) if n > 0 else 1.0
        flip_rate = float(flip_count / n) if n > 0 else 0.0
        stats: dict[str, Any] = {
            "prediction_consistency": consistency,
            "label_flip_count": flip_count,
            "label_flip_rate": flip_rate,
            "mean_abs_deviation": None,
            "max_abs_deviation": None,
            "rmse_deviation": None,
            "relative_deviation": None,
        }
    else:
        base_f = np.asarray(y_base, dtype=float).ravel()
        pert_f = np.asarray(y_pert, dtype=float).ravel()
        abs_diff = np.abs(pert_f - base_f)
        base_scale = max(1e-9, float(np.std(base_f)))
        base_mag = float(np.mean(np.abs(base_f)))
        scale_ref = max(base_scale, base_mag, 1e-9)
        tol = regression_relative_tolerance * scale_ref
        within_tol = abs_diff <= tol
        consistency = float(np.mean(within_tol)) if len(within_tol) > 0 else 1.0
        stats = {
            "prediction_consistency": consistency,
            "label_flip_count": None,
            "label_flip_rate": None,
            "mean_abs_deviation": float(np.mean(abs_diff)),
            "max_abs_deviation": float(np.max(abs_diff)),
            "rmse_deviation": float(np.sqrt(np.mean((pert_f - base_f) ** 2))),
            "relative_deviation": float(np.mean(abs_diff) / scale_ref),
        }

    mean_prob_shift: float | None = None
    max_prob_shift: float | None = None
    if (
        proba_base is not None
        and proba_pert is not None
        and proba_base.shape == proba_pert.shape
        and len(proba_base) > 0
    ):
        abs_prob_delta = np.abs(proba_pert - proba_base)
        per_sample_max = np.max(abs_prob_delta, axis=1)
        mean_prob_shift = float(np.mean(per_sample_max))
        max_prob_shift = float(np.max(per_sample_max))

    stats["mean_probability_shift"] = mean_prob_shift
    stats["max_probability_shift"] = max_prob_shift
    return stats


class PerturbationAnalyzer:
    """Controlled perturbation generator and prediction sensitivity analyzer."""

    def analyze(
        self,
        model: Any,
        X: Any,
        *,
        task_type: TaskType | None = None,
        feature_names: Sequence[str] | None = None,
        config: PerturbationConfig | None = None,
        dataset_metadata: DatasetMetadata | None = None,
    ) -> PerturbationAnalysisReport:
        """Run perturbation experiments across configured strategies without mutating inputs."""
        cfg = config or PerturbationConfig()
        start_perf = time.perf_counter()
        analyzed_at = datetime.now(timezone.utc)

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
            tabular, _ = slice_inputs(full_tab, chosen_idx)

            target_col_indices: list[int]
            if cfg.features is not None:
                name_to_idx = {name: i for i, name in enumerate(tabular.feature_names)}
                unknown = [f for f in cfg.features if f not in name_to_idx]
                if unknown:
                    raise PerturbationError(
                        f"Configured perturbation features not found in dataset: {unknown}",
                        context={"unknown_features": unknown},
                    )
                target_col_indices = [name_to_idx[f] for f in cfg.features]
            else:
                target_col_indices = list(range(tabular.feature_count))

            base_inputs = clone_inputs_for_adapter(tabular)
            y_base = np.asarray(adapter.predict(base_inputs))
            caps = adapter.get_capabilities()
            has_proba = caps.predict_proba is True
            proba_base = _try_predict_proba(adapter, base_inputs, has_proba)

            inferred_task = task_type or model_meta.task_type
            task_kind = _infer_task_kind(y_base, inferred_task)

            experiments: list[PerturbationExperimentResult] = []
            warnings: list[str] = []
            skipped: dict[str, str] = {}

            exp_counter = 0
            # Global (multi-feature) experiments per strategy + optional per-feature experiments
            targets: list[tuple[str, list[int]]] = [("__all__", target_col_indices)]
            if cfg.per_feature:
                for col_idx in target_col_indices:
                    targets.append((tabular.feature_names[col_idx], [col_idx]))

            max_store = cfg.max_stored_predictions
            truncated = len(y_base) > max_store
            stored_base = list(y_base[:max_store].tolist())

            for strategy in cfg.strategies:
                for label, col_idxs in targets:
                    exp_counter += 1
                    exp_seed = cfg.random_seed + exp_counter
                    pert_obj, changed_cols, skip_reason = build_perturbed_dataset(
                        tabular,
                        strategy=strategy,
                        intensity=cfg.intensity,
                        seed=exp_seed,
                        target_indices=col_idxs,
                    )
                    if pert_obj is None:
                        key = f"{strategy.value}:{label}"
                        skipped[key] = skip_reason or "Not applicable."
                        experiments.append(
                            PerturbationExperimentResult(
                                perturbation_type=strategy,
                                feature_affected=label,
                                intensity=cfg.intensity,
                                sample_count=tabular.sample_count,
                                applied=False,
                                skipped_reason=skipped[key],
                                random_seed=exp_seed,
                                execution_metadata={"changed_columns": []},
                            )
                        )
                        continue

                    try:
                        y_pert = np.asarray(adapter.predict(pert_obj))
                        proba_pert = _try_predict_proba(adapter, pert_obj, has_proba)
                    except Exception as exc:
                        reason = f"Model prediction rejected perturbed inputs ({exc})."
                        key = f"{strategy.value}:{label}"
                        skipped[key] = reason
                        warnings.append(f"{key}: {reason}")
                        experiments.append(
                            PerturbationExperimentResult(
                                perturbation_type=strategy,
                                feature_affected=label,
                                intensity=cfg.intensity,
                                sample_count=tabular.sample_count,
                                applied=False,
                                skipped_reason=reason,
                                random_seed=exp_seed,
                                execution_metadata={"changed_columns": changed_cols},
                            )
                        )
                        continue

                    comp = _compare_predictions(
                        y_base=y_base,
                        y_pert=y_pert,
                        proba_base=proba_base,
                        proba_pert=proba_pert,
                        task_kind=task_kind,
                        regression_relative_tolerance=cfg.regression_relative_tolerance,
                    )
                    experiments.append(
                        PerturbationExperimentResult(
                            perturbation_type=strategy,
                            feature_affected=label,
                            intensity=cfg.intensity,
                            sample_count=tabular.sample_count,
                            applied=True,
                            baseline_predictions=stored_base,
                            perturbed_predictions=list(y_pert[:max_store].tolist()),
                            predictions_truncated=truncated,
                            prediction_consistency=comp["prediction_consistency"],
                            label_flip_count=comp["label_flip_count"],
                            label_flip_rate=comp["label_flip_rate"],
                            mean_abs_deviation=comp["mean_abs_deviation"],
                            max_abs_deviation=comp["max_abs_deviation"],
                            rmse_deviation=comp["rmse_deviation"],
                            relative_deviation=comp["relative_deviation"],
                            mean_probability_shift=comp["mean_probability_shift"],
                            max_probability_shift=comp["max_probability_shift"],
                            random_seed=exp_seed,
                            execution_metadata={
                                "changed_columns": changed_cols,
                                "task_kind": task_kind,
                            },
                        )
                    )

            # Aggregate per-feature sensitivity summaries
            num_set = set(tabular.numeric_indices)
            bool_set = set(tabular.boolean_indices)
            feature_summaries: list[PerturbationFeatureSummary] = []
            for col_idx in target_col_indices:
                fname = tabular.feature_names[col_idx]
                f_exps = [e for e in experiments if e.applied and e.feature_affected == fname]
                if not f_exps:
                    continue
                cons_vals = [
                    e.prediction_consistency for e in f_exps if e.prediction_consistency is not None
                ]
                flip_vals = [e.label_flip_rate for e in f_exps if e.label_flip_rate is not None]
                mae_vals = [
                    e.mean_abs_deviation for e in f_exps if e.mean_abs_deviation is not None
                ]
                rel_vals = [
                    e.relative_deviation for e in f_exps if e.relative_deviation is not None
                ]
                prob_vals = [
                    e.mean_probability_shift for e in f_exps if e.mean_probability_shift is not None
                ]

                mean_cons = float(np.mean(cons_vals)) if cons_vals else None
                max_flip = float(np.max(flip_vals)) if flip_vals else None
                max_mae = float(np.max(mae_vals)) if mae_vals else None
                max_prob = float(np.max(prob_vals)) if prob_vals else None

                if task_kind == "classification":
                    sens_components = [
                        1.0 - mean_cons if mean_cons is not None else 0.0,
                        max_flip if max_flip is not None else 0.0,
                        max_prob if max_prob is not None else 0.0,
                    ]
                    sensitivity = float(min(1.0, max(sens_components)))
                else:
                    max_rel = float(np.max(rel_vals)) if rel_vals else 0.0
                    sensitivity = float(min(1.0, max(1.0 - (mean_cons or 1.0), max_rel)))

                ftype = (
                    "numeric"
                    if col_idx in num_set
                    else ("boolean" if col_idx in bool_set else "categorical")
                )
                feature_summaries.append(
                    PerturbationFeatureSummary(
                        feature=fname,
                        feature_type=ftype,
                        strategies_evaluated=[e.perturbation_type for e in f_exps],
                        mean_prediction_consistency=mean_cons,
                        max_label_flip_rate=max_flip,
                        max_mean_abs_deviation=max_mae,
                        max_probability_shift=max_prob,
                        sensitivity_score=sensitivity,
                        highly_sensitive=sensitivity >= cfg.probability_flip_threshold,
                    )
                )

            feature_summaries.sort(key=lambda s: s.sensitivity_score, reverse=True)
            most_sensitive = [
                s.feature for s in feature_summaries if s.highly_sensitive
            ] or [s.feature for s in feature_summaries[:3] if s.sensitivity_score > 0.0]

            applied_global = [
                e for e in experiments if e.applied and e.feature_affected == "__all__"
            ]
            applied_all = applied_global or [e for e in experiments if e.applied]

            mean_consistency = (
                float(
                    np.mean(
                        [
                            e.prediction_consistency
                            for e in applied_all
                            if e.prediction_consistency is not None
                        ]
                    )
                )
                if applied_all
                else None
            )
            flip_rates = [e.label_flip_rate for e in applied_all if e.label_flip_rate is not None]
            mean_flip = float(np.mean(flip_rates)) if flip_rates else None
            reg_devs = [
                e.mean_abs_deviation for e in applied_all if e.mean_abs_deviation is not None
            ]
            mean_reg_dev = float(np.mean(reg_devs)) if reg_devs else None
            prob_shifts = [
                e.mean_probability_shift
                for e in applied_all
                if e.mean_probability_shift is not None
            ]
            mean_prob_shift = float(np.mean(prob_shifts)) if prob_shifts else None

            stability_score = (
                float(max(0.0, min(100.0, 100.0 * mean_consistency)))
                if mean_consistency is not None
                else None
            )

            limitations = [
                "Perturbation sensitivity measures local prediction stability under synthetic "
                "input changes; it does not establish causal feature importance.",
                "Feature perturbations are applied independently across columns and may produce "
                "off-manifold feature combinations when features are strongly correlated.",
            ]
            if truncated:
                warnings.append(
                    f"Stored prediction lists truncated to first {max_store} samples out of "
                    f"{tabular.sample_count}."
                )

            return PerturbationAnalysisReport(
                model_metadata=model_meta,
                dataset_metadata=dataset_metadata,
                config=cfg,
                feature_names=list(tabular.feature_names),
                sample_count=tabular.sample_count,
                experiments=experiments,
                feature_sensitivities=feature_summaries,
                most_sensitive_features=most_sensitive,
                mean_prediction_consistency=mean_consistency,
                mean_label_flip_rate=mean_flip,
                mean_regression_deviation=mean_reg_dev,
                mean_probability_shift=mean_prob_shift,
                prediction_stability_score=stability_score,
                warnings=warnings,
                skipped_scenarios=skipped,
                limitations=limitations,
                execution_metadata={
                    "task_kind": task_kind,
                    "original_sample_count": full_tab.sample_count,
                    "analyzed_sample_count": tabular.sample_count,
                    "has_probabilities": proba_base is not None,
                    "random_seed": cfg.random_seed,
                },
                duration_seconds=max(0.0, time.perf_counter() - start_perf),
                analyzed_at=analyzed_at,
            )

        except MetrivaError:
            raise
        except Exception as exc:
            raise PerturbationError(
                f"Perturbation analysis failed: {exc}",
                cause=exc,
            ) from exc


__all__ = [
    "PerturbationAnalyzer",
    "build_perturbed_dataset",
    "resolve_adapter",
]
