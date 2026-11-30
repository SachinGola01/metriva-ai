"""Model Explainability Engine shared across CLI, Python SDK, and Web."""

from __future__ import annotations

import importlib
import importlib.util
import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.core.enums import AuditModule, SeverityLevel
from metriva.core.exceptions import MetrivaError
from metriva.core.models import (
    DatasetMetadata,
    EvaluationConfig,
    ModelMetadata,
    Recommendation,
)
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.metrics import OptimizationDirection
from metriva.evaluation.results import EvaluationResult, to_python_scalar
from metriva.explainability.config import ExplainabilityConfig, ExplainabilityMethod
from metriva.explainability.exceptions import ExplainabilityError
from metriva.explainability.results import (
    ExplainabilityCapabilityReport,
    ExplainabilityResult,
    ExplanationOrigin,
    FeatureImportanceEntry,
    LocalExplanationResult,
    LocalFeatureContribution,
)
from metriva.robustness._inputs import (
    TabularInputs,
    clone_inputs_for_adapter,
    inspect_tabular_inputs,
    set_column_values,
    slice_inputs,
    subsample_indices,
)
from metriva.robustness.perturbation import (
    _infer_task_kind,
    _try_predict_proba,
    resolve_adapter,
)
from metriva.robustness.results import ModelTestFinding


def _rank_entries(
    items: Sequence[tuple[str, float, float | None]],
    *,
    origin: ExplanationOrigin,
    method: str,
    sort_by_abs: bool = True,
) -> list[FeatureImportanceEntry]:
    ordered = sorted(
        items,
        key=lambda row: abs(row[1]) if sort_by_abs else row[1],
        reverse=True,
    )
    return [
        FeatureImportanceEntry(
            feature=name,
            importance=float(score),
            std=float(std) if std is not None else None,
            rank=idx + 1,
            origin=origin,
            method=method,
        )
        for idx, (name, score, std) in enumerate(ordered)
    ]


def _scalar_model_output(
    y_pred: npt.NDArray[Any],
    y_proba: npt.NDArray[np.float64] | None,
    task_kind: str,
) -> npt.NDArray[np.float64]:
    """Produce a continuous 1D signal per sample for sensitivity & local occlusion."""
    if y_proba is not None and len(y_proba) == len(y_pred):
        if y_proba.ndim == 2 and y_proba.shape[1] >= 2:
            if y_proba.shape[1] == 2:
                return y_proba[:, 1].astype(float, copy=False)
            return np.asarray(np.max(y_proba, axis=1), dtype=np.float64)
        return np.asarray(y_proba.ravel(), dtype=np.float64)
    if task_kind == "regression":
        return np.asarray(y_pred, dtype=float).ravel()
    # Categorical predictions without probabilities: encode ordinally for deltas
    unique_map: dict[str, float] = {}
    out = np.zeros(len(y_pred), dtype=float)
    for i, val in enumerate(y_pred.ravel()):
        key = str(val)
        if key not in unique_map:
            unique_map[key] = float(len(unique_map))
        out[i] = unique_map[key]
    return out


def _reference_baselines(tabular: TabularInputs) -> list[Any]:
    """Compute representative per-feature baseline (median for numeric, mode for discrete)."""
    baselines: list[Any] = []
    num_set = set(tabular.numeric_indices)
    for col_idx in range(tabular.feature_count):
        vals = tabular.array_values[:, col_idx]
        if col_idx in num_set:
            arr = vals.astype(float, copy=False)
            finite = arr[np.isfinite(arr)]
            baselines.append(float(np.median(finite)) if len(finite) > 0 else 0.0)
        else:
            valid = [
                v
                for v in vals
                if v is not None and not (isinstance(v, float) and np.isnan(v))
            ]
            if valid:
                counts = Counter(repr(v) for v in valid)
                mode_repr = counts.most_common(1)[0][0]
                baselines.append(next(v for v in valid if repr(v) == mode_repr))
            else:
                baselines.append("")
    return baselines


class ExplainabilityEngine:
    """Shared Core Engine for model explainability across CLI, Python SDK, and Web."""

    def __init__(self, evaluation_engine: EvaluationEngine | None = None) -> None:
        self.evaluation_engine = evaluation_engine or EvaluationEngine()

    def explain(
        self,
        model: Any,
        X: Any,
        *,
        y: Any = None,
        evaluation_config: EvaluationConfig | None = None,
        feature_names: Sequence[str] | None = None,
        config: ExplainabilityConfig | None = None,
        dataset_metadata: DatasetMetadata | None = None,
        baseline_evaluation: EvaluationResult | None = None,
    ) -> ExplainabilityResult:
        """Compute reproducible global and local explanations without modifying model or data."""
        cfg = config or ExplainabilityConfig()
        start_perf = time.perf_counter()
        explained_at = datetime.now(timezone.utc)

        try:
            adapter = resolve_adapter(model)
            model_meta: ModelMetadata = adapter.inspect_metadata()
            caps = adapter.get_capabilities()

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

            base_inputs = clone_inputs_for_adapter(tabular)
            y_base = np.asarray(adapter.predict(base_inputs))
            has_proba = caps.predict_proba is True
            proba_base = _try_predict_proba(adapter, base_inputs, has_proba)

            inferred_task = (
                evaluation_config.task_type
                if evaluation_config is not None
                else model_meta.task_type
            )
            task_kind = _infer_task_kind(y_base, inferred_task)
            base_signal = _scalar_model_output(y_base, proba_base, task_kind)

            warnings: list[str] = []
            findings: list[ModelTestFinding] = []
            recommendations: list[Recommendation] = []
            methods_executed: list[str] = []
            method_origins: dict[str, ExplanationOrigin] = {}
            unsupported_methods: dict[str, str] = {}

            # 1. Model-specific native importance (via adapter capability inspection)
            native_entries: list[FeatureImportanceEntry] = []
            if caps.feature_importance is True:
                native_map = adapter.get_feature_importance()
                if native_map:
                    # Remap names cleanly if caller passed explicit feature_names
                    items = list(native_map.items())
                    if len(items) == tabular.feature_count and list(native_map.keys()) != list(
                        tabular.feature_names
                    ):
                        raw_items = [
                            (tabular.feature_names[idx], float(items[idx][1]), None)
                            for idx in range(tabular.feature_count)
                        ]
                    else:
                        raw_items = [(k, float(v), None) for k, v in items]
                    native_entries = _rank_entries(
                        raw_items,
                        origin=ExplanationOrigin.MODEL_SPECIFIC,
                        method=ExplainabilityMethod.MODEL_NATIVE_ATTRIBUTES.value,
                    )
                    methods_executed.append(ExplainabilityMethod.MODEL_NATIVE_ATTRIBUTES.value)
                    method_origins[ExplainabilityMethod.MODEL_NATIVE_ATTRIBUTES.value] = (
                        ExplanationOrigin.MODEL_SPECIFIC
                    )
                else:
                    unsupported_methods[ExplainabilityMethod.MODEL_NATIVE_ATTRIBUTES.value] = (
                        "Adapter reported feature_importance capability, but returned no scores."
                    )
            else:
                unsupported_methods[ExplainabilityMethod.MODEL_NATIVE_ATTRIBUTES.value] = (
                    f"Adapter '{adapter.adapter_name}' does not expose native feature importance "
                    "attributes."
                )
                warnings.append(
                    f"Model-specific native feature importance is unsupported for "
                    f"'{model_meta.model_name}'; falling back to model-agnostic methods."
                )

            # 2. Model-agnostic prediction-level perturbation sensitivity (always supported)
            sens_entries = self._compute_prediction_sensitivity(
                adapter=adapter,
                tabular=tabular,
                y_base=y_base,
                proba_base=proba_base,
                base_signal=base_signal,
                has_proba=has_proba,
                task_kind=task_kind,
                n_repeats=cfg.n_repeats,
                seed=cfg.random_seed,
            )
            methods_executed.append(ExplainabilityMethod.PERTURBATION_SENSITIVITY.value)
            method_origins[ExplainabilityMethod.PERTURBATION_SENSITIVITY.value] = (
                ExplanationOrigin.MODEL_AGNOSTIC
            )

            # 3. Model-agnostic permutation feature importance (when y & eval_config supplied)
            perm_entries: list[FeatureImportanceEntry] = []
            if sliced_y is not None and evaluation_config is not None:
                perm_entries = self._compute_permutation_importance(
                    adapter=adapter,
                    tabular=tabular,
                    y_true=sliced_y,
                    evaluation_config=evaluation_config,
                    baseline_evaluation=baseline_evaluation,
                    n_repeats=cfg.n_repeats,
                    seed=cfg.random_seed,
                    warnings=warnings,
                )
                if perm_entries:
                    methods_executed.append(ExplainabilityMethod.PERMUTATION_IMPORTANCE.value)
                    method_origins[ExplainabilityMethod.PERMUTATION_IMPORTANCE.value] = (
                        ExplanationOrigin.MODEL_AGNOSTIC
                    )
            else:
                unsupported_methods[ExplainabilityMethod.PERMUTATION_IMPORTANCE.value] = (
                    "Labeled targets `y` and `evaluation_config` are required to measure metric "
                    "degradation under permutation; using prediction-level sensitivity instead."
                )

            # Choose primary global ranking: permutation -> perturbation sensitivity
            global_entries = perm_entries if perm_entries else sens_entries

            # 4. Optional SHAP integration (opt-in and non-mandatory)
            shap_available = importlib.util.find_spec("shap") is not None
            shap_local: list[LocalExplanationResult] = []
            if cfg.use_shap_if_available:
                if not shap_available:
                    unsupported_methods[ExplainabilityMethod.SHAP.value] = (
                        "Optional dependency 'shap' is not installed. Install with "
                        "`pip install \"metriva-ai[explainability]\"` to enable SHAP."
                    )
                    warnings.append(unsupported_methods[ExplainabilityMethod.SHAP.value])
                else:
                    shap_local = self._try_shap_explanations(
                        adapter=adapter,
                        tabular=tabular,
                        y_base=y_base,
                        proba_base=proba_base,
                        base_signal=base_signal,
                        cfg=cfg,
                        warnings=warnings,
                    )
                    if shap_local:
                        methods_executed.append(ExplainabilityMethod.SHAP.value)
                        method_origins[ExplainabilityMethod.SHAP.value] = (
                            ExplanationOrigin.APPROXIMATE
                        )

            # 5. Local prediction explanations (SHAP if succeeded, else model-agnostic occlusion)
            local_explanations = shap_local or self._compute_local_occlusion_explanations(
                adapter=adapter,
                tabular=tabular,
                y_base=y_base,
                proba_base=proba_base,
                base_signal=base_signal,
                has_proba=has_proba,
                task_kind=task_kind,
                indices=cfg.local_instance_indices,
            )
            if not shap_local and local_explanations:
                methods_executed.append(ExplainabilityMethod.LOCAL_OCCLUSION.value)
                method_origins[ExplainabilityMethod.LOCAL_OCCLUSION.value] = (
                    ExplanationOrigin.APPROXIMATE
                )

            cap_report = ExplainabilityCapabilityReport(
                native_feature_importance_supported=caps.feature_importance,
                shap_requested=cfg.use_shap_if_available,
                shap_available=shap_available,
                methods_executed=methods_executed,
                method_origins=method_origins,
                unsupported_methods=unsupported_methods,
            )

            top_features = [entry.feature for entry in global_entries[:3]]
            behavior_summary = (
                f"Inspected {tabular.feature_count} feature(s) across {tabular.sample_count} "
                f"sample(s) using {', '.join(methods_executed)}. Top influential features "
                f"(non-causal): {', '.join(top_features) if top_features else 'none'}."
            )

            if global_entries and len(global_entries) >= 2:
                total_pos = sum(max(0.0, e.importance) for e in global_entries)
                top_val = max(0.0, global_entries[0].importance)
                top_share = (top_val / total_pos) if total_pos > 0 else 0.0
                if top_share >= 0.70:
                    findings.append(
                        ModelTestFinding(
                            module=AuditModule.EXPLAINABILITY,
                            category="feature_concentration",
                            severity=SeverityLevel.MEDIUM,
                            title=(
                                "Prediction importance heavily concentrated in "
                                f"'{global_entries[0].feature}'"
                            ),
                            description=(
                                f"Top feature '{global_entries[0].feature}' accounts for "
                                f"{top_share:.1%} of positive global importance."
                            ),
                            affected_features=[global_entries[0].feature],
                            evidence={"top_feature": global_entries[0].feature, "share": top_share},
                            recommended_action=(
                                "Verify this feature is reliable, non-leaking, and robustly "
                                "monitored for drift in production."
                            ),
                        )
                    )

            limitations = [
                "Feature importance and local contributions quantify predictive reliance in the "
                "trained model; they do not establish real-world causality.",
                "Permutation and baseline-occlusion methods evaluate each feature conditionally on "
                "dataset averages and can distort correlated feature combinations.",
            ]

            return ExplainabilityResult(
                model_metadata=model_meta,
                dataset_metadata=dataset_metadata,
                config=cfg,
                feature_names=list(tabular.feature_names),
                sample_count=tabular.sample_count,
                global_importances=global_entries,
                native_importances=native_entries,
                sensitivity_importances=sens_entries,
                local_explanations=local_explanations,
                capability_report=cap_report,
                behavior_summary=behavior_summary,
                findings=findings,
                recommendations=recommendations,
                warnings=list(dict.fromkeys(warnings)),
                limitations=limitations,
                execution_metadata={
                    "task_kind": task_kind,
                    "original_sample_count": full_tab.sample_count,
                    "explained_sample_count": tabular.sample_count,
                    "random_seed": cfg.random_seed,
                    "has_probabilities": proba_base is not None,
                },
                duration_seconds=max(0.0, time.perf_counter() - start_perf),
                explained_at=explained_at,
            )

        except MetrivaError:
            raise
        except Exception as exc:
            raise ExplainabilityError(
                f"Explainability analysis failed: {exc}",
                cause=exc,
            ) from exc

    def _compute_prediction_sensitivity(
        self,
        *,
        adapter: Any,
        tabular: TabularInputs,
        y_base: npt.NDArray[Any],
        proba_base: npt.NDArray[np.float64] | None,
        base_signal: npt.NDArray[np.float64],
        has_proba: bool,
        task_kind: str,
        n_repeats: int,
        seed: int,
    ) -> list[FeatureImportanceEntry]:
        rng = np.random.default_rng(seed)
        results: list[tuple[str, float, float | None]] = []
        reg_scale = max(1e-9, float(np.std(base_signal))) if len(base_signal) > 0 else 1.0

        for col_idx, fname in enumerate(tabular.feature_names):
            orig_col = tabular.array_values[:, col_idx]
            repeat_scores: list[float] = []
            for _ in range(n_repeats):
                perm_idx = rng.permutation(tabular.sample_count)
                perm_col = np.array(orig_col[perm_idx], copy=True)
                perm_obj = set_column_values(
                    clone_inputs_for_adapter(tabular),
                    tabular,
                    col_idx,
                    perm_col,
                )
                y_perm = np.asarray(adapter.predict(perm_obj))
                proba_perm = _try_predict_proba(adapter, perm_obj, has_proba)

                if (
                    proba_base is not None
                    and proba_perm is not None
                    and proba_base.shape == proba_perm.shape
                ):
                    delta = float(np.mean(np.max(np.abs(proba_perm - proba_base), axis=1)))
                elif task_kind == "regression":
                    delta = float(
                        np.mean(np.abs(np.asarray(y_perm, dtype=float).ravel() - base_signal))
                        / reg_scale
                    )
                else:
                    delta = float(np.mean(y_perm != y_base))
                repeat_scores.append(delta)

            results.append(
                (
                    fname,
                    float(np.mean(repeat_scores)),
                    float(np.std(repeat_scores)),
                )
            )

        return _rank_entries(
            results,
            origin=ExplanationOrigin.MODEL_AGNOSTIC,
            method=ExplainabilityMethod.PERTURBATION_SENSITIVITY.value,
        )

    def _compute_permutation_importance(
        self,
        *,
        adapter: Any,
        tabular: TabularInputs,
        y_true: Any,
        evaluation_config: EvaluationConfig,
        baseline_evaluation: EvaluationResult | None,
        n_repeats: int,
        seed: int,
        warnings: list[str],
    ) -> list[FeatureImportanceEntry]:
        base_inputs = clone_inputs_for_adapter(tabular)
        try:
            base_eval = baseline_evaluation or self.evaluation_engine.evaluate(
                adapter=adapter,
                X_test=base_inputs,
                y_test=y_true,
                config=evaluation_config,
            )
            primary = evaluation_config.primary_metric
            base_score = base_eval.metrics.get(primary)
            if base_score is None:
                warnings.append(
                    f"Baseline metric '{primary}' is undefined; permutation importance skipped."
                )
                return []

            direction = (
                self.evaluation_engine.metric_registry.get(primary)
                .definition.optimization_direction
                if self.evaluation_engine.metric_registry.has(primary)
                else OptimizationDirection.MAXIMIZE
            )

            rng = np.random.default_rng(seed + 1000)
            results: list[tuple[str, float, float | None]] = []
            for col_idx, fname in enumerate(tabular.feature_names):
                orig_col = tabular.array_values[:, col_idx]
                drops: list[float] = []
                for _ in range(n_repeats):
                    perm_idx = rng.permutation(tabular.sample_count)
                    perm_col = np.array(orig_col[perm_idx], copy=True)
                    perm_obj = set_column_values(
                        clone_inputs_for_adapter(tabular),
                        tabular,
                        col_idx,
                        perm_col,
                    )
                    perm_eval = self.evaluation_engine.evaluate(
                        adapter=adapter,
                        X_test=perm_obj,
                        y_test=y_true,
                        config=evaluation_config,
                    )
                    perm_score = perm_eval.metrics.get(primary)
                    if perm_score is None:
                        continue
                    drop = (
                        (perm_score - base_score)
                        if direction == OptimizationDirection.MINIMIZE
                        else (base_score - perm_score)
                    )
                    drops.append(float(drop))
                if drops:
                    results.append((fname, float(np.mean(drops)), float(np.std(drops))))
                else:
                    results.append((fname, 0.0, 0.0))

            return _rank_entries(
                results,
                origin=ExplanationOrigin.MODEL_AGNOSTIC,
                method=ExplainabilityMethod.PERMUTATION_IMPORTANCE.value,
                sort_by_abs=False,
            )
        except Exception as exc:
            warnings.append(f"Permutation importance fell back cleanly: {exc}")
            return []

    def _try_shap_explanations(
        self,
        *,
        adapter: Any,
        tabular: TabularInputs,
        y_base: npt.NDArray[Any],
        proba_base: npt.NDArray[np.float64] | None,
        base_signal: npt.NDArray[np.float64],
        cfg: ExplainabilityConfig,
        warnings: list[str],
    ) -> list[LocalExplanationResult]:
        try:
            shap_mod = importlib.import_module("shap")
            bg = tabular.array_values[: min(50, tabular.sample_count)]
            predict_fn = (
                adapter.predict_proba
                if adapter.get_capabilities().predict_proba is True
                else adapter.predict
            )
            explainer = shap_mod.Explainer(predict_fn, bg)
            valid_indices = [i for i in cfg.local_instance_indices if 0 <= i < tabular.sample_count]
            if not valid_indices:
                return []
            target_rows = tabular.array_values[valid_indices]
            shap_vals = explainer(target_rows)
            values_arr = np.asarray(shap_vals.values, dtype=float)
            if values_arr.ndim == 3:
                class_idx = 1 if values_arr.shape[2] == 2 else 0
                values_arr = values_arr[:, :, class_idx]
            local_results: list[LocalExplanationResult] = []
            for local_pos, sample_idx in enumerate(valid_indices):
                contribs: list[LocalFeatureContribution] = []
                for col_idx, fname in enumerate(tabular.feature_names):
                    c_val = float(values_arr[local_pos, col_idx])
                    contribs.append(
                        LocalFeatureContribution(
                            feature=fname,
                            feature_value=tabular.array_values[sample_idx, col_idx],
                            baseline_value=None,
                            contribution=c_val,
                            abs_contribution=abs(c_val),
                            origin=ExplanationOrigin.APPROXIMATE,
                        )
                    )
                contribs.sort(key=lambda c: c.abs_contribution, reverse=True)
                top = contribs[0].feature if contribs else "none"
                prob_scalar = (
                    float(base_signal[sample_idx])
                    if proba_base is not None
                    else None
                )
                local_results.append(
                    LocalExplanationResult(
                        sample_index=sample_idx,
                        predicted_value=to_python_scalar(y_base[sample_idx]),
                        predicted_probability=prob_scalar,
                        base_value=float(np.mean(base_signal)),
                        method=ExplainabilityMethod.SHAP.value,
                        origin=ExplanationOrigin.APPROXIMATE,
                        contributions=contribs,
                        summary=f"Approximate SHAP contributions led by '{top}'.",
                    )
                )
            return local_results
        except Exception as exc:
            warnings.append(
                f"SHAP computation unavailable for this model ({exc}); using occlusion."
            )
            return []

    def _compute_local_occlusion_explanations(
        self,
        *,
        adapter: Any,
        tabular: TabularInputs,
        y_base: npt.NDArray[Any],
        proba_base: npt.NDArray[np.float64] | None,
        base_signal: npt.NDArray[np.float64],
        has_proba: bool,
        task_kind: str,
        indices: list[int],
    ) -> list[LocalExplanationResult]:
        valid_indices = [i for i in indices if 0 <= i < tabular.sample_count]
        if not valid_indices:
            valid_indices = [0]

        baselines = _reference_baselines(tabular)
        base_mean_signal = float(np.mean(base_signal)) if len(base_signal) > 0 else 0.0
        local_results: list[LocalExplanationResult] = []

        for sample_idx in valid_indices:
            single_tab, _ = slice_inputs(tabular, np.array([sample_idx], dtype=np.intp))
            contribs: list[LocalFeatureContribution] = []
            orig_signal = float(base_signal[sample_idx])

            for col_idx, fname in enumerate(tabular.feature_names):
                base_val = baselines[col_idx]
                occluded_obj = set_column_values(
                    clone_inputs_for_adapter(single_tab),
                    single_tab,
                    col_idx,
                    np.array([base_val], dtype=object if isinstance(base_val, str) else float),
                    allow_float_cast=isinstance(base_val, float),
                )
                y_occ = np.asarray(adapter.predict(occluded_obj))
                proba_occ = _try_predict_proba(adapter, occluded_obj, has_proba)

                if proba_occ is not None and proba_base is not None:
                    if proba_occ.ndim == 2 and proba_occ.shape[1] >= 2:
                        pred_cls_idx = int(np.argmax(proba_base[sample_idx]))
                        occ_val = float(proba_occ[0, pred_cls_idx])
                        orig_prob = float(proba_base[sample_idx, pred_cls_idx])
                        contrib_val = orig_prob - occ_val
                    else:
                        contrib_val = orig_signal - float(proba_occ.ravel()[0])
                elif task_kind == "regression":
                    contrib_val = orig_signal - float(np.asarray(y_occ, dtype=float).ravel()[0])
                else:
                    contrib_val = 1.0 if str(y_occ.ravel()[0]) != str(y_base[sample_idx]) else 0.0

                contribs.append(
                    LocalFeatureContribution(
                        feature=fname,
                        feature_value=tabular.array_values[sample_idx, col_idx],
                        baseline_value=base_val,
                        contribution=float(contrib_val),
                        abs_contribution=abs(float(contrib_val)),
                        origin=ExplanationOrigin.APPROXIMATE,
                    )
                )

            contribs.sort(key=lambda c: c.abs_contribution, reverse=True)
            top = contribs[0].feature if contribs else "none"
            prob_val = (
                float(np.max(proba_base[sample_idx]))
                if proba_base is not None and proba_base.ndim == 2
                else None
            )
            local_results.append(
                LocalExplanationResult(
                    sample_index=sample_idx,
                    predicted_value=to_python_scalar(y_base[sample_idx]),
                    predicted_probability=prob_val,
                    base_value=base_mean_signal,
                    method=ExplainabilityMethod.LOCAL_OCCLUSION.value,
                    origin=ExplanationOrigin.APPROXIMATE,
                    contributions=contribs,
                    summary=(
                        f"Approximate baseline-occlusion explanation for sample {sample_idx}; "
                        f"strongest local influence: '{top}'."
                    ),
                )
            )
        return local_results


__all__ = ["ExplainabilityEngine"]
