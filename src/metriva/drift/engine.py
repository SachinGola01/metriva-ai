"""Model and Data Drift Detection Engine shared across CLI, SDK, and Web."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.core.enums import AuditModule, RecommendationCategory, SeverityLevel
from metriva.core.exceptions import MetrivaError
from metriva.core.models import (
    DatasetMetadata,
    EvaluationConfig,
    ModelMetadata,
    Recommendation,
)
from metriva.data_quality._normalize import NormalizedColumn, NormalizedDataset, normalize_dataset
from metriva.data_quality.features import (
    _correlation_ratio,
    _cramers_v_corrected,
    _safe_pearson_abs,
)
from metriva.data_quality.results import ColumnDType
from metriva.drift.config import DriftConfig
from metriva.drift.exceptions import DriftDetectionError
from metriva.drift.results import (
    ConceptDriftReport,
    DataDriftReport,
    DriftResult,
    DriftScoreBreakdown,
    FeatureDriftResult,
    PredictionDriftReport,
)
from metriva.drift.stats import (
    adjust_p_values,
    compute_chi2_categorical,
    compute_discrete_psi_and_jsd,
    compute_ks_2samp,
    compute_numeric_psi_and_jsd,
)
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.metrics import OptimizationDirection
from metriva.robustness.perturbation import _infer_task_kind, resolve_adapter
from metriva.robustness.results import ModelTestFinding


def _feature_target_association(
    col: NormalizedColumn,
    target_vals: npt.NDArray[Any],
    target_missing: npt.NDArray[np.bool_],
    target_dtype: ColumnDType,
) -> float | None:
    """Compute bounded [0, 1] feature-target association without raising on edge cases."""
    both_valid = (~col.missing_mask) & (~target_missing)
    if int(np.sum(both_valid)) < 3:
        return None
    x_v = col.values[both_valid]
    y_v = target_vals[both_valid]

    if col.inferred_dtype == ColumnDType.NUMERICAL and target_dtype == ColumnDType.NUMERICAL:
        return _safe_pearson_abs(x_v, y_v)
    if col.inferred_dtype == ColumnDType.NUMERICAL and target_dtype != ColumnDType.NUMERICAL:
        return _correlation_ratio(y_v, x_v)
    if col.inferred_dtype != ColumnDType.NUMERICAL and target_dtype == ColumnDType.NUMERICAL:
        return _correlation_ratio(x_v, y_v)
    return _cramers_v_corrected(x_v, y_v)


class DriftDetectionEngine:
    """Detect data, prediction, and concept drift cleanly and deterministically."""

    def __init__(self, evaluation_engine: EvaluationEngine | None = None) -> None:
        self.evaluation_engine = evaluation_engine or EvaluationEngine()

    def detect(
        self,
        reference_data: Any,
        current_data: Any,
        *,
        model: Any = None,
        y_reference: Any = None,
        y_current: Any = None,
        reference_predictions: Any = None,
        current_predictions: Any = None,
        reference_probabilities: Any = None,
        current_probabilities: Any = None,
        evaluation_config: EvaluationConfig | None = None,
        feature_names: Sequence[str] | None = None,
        config: DriftConfig | None = None,
        reference_metadata: DatasetMetadata | None = None,
        current_metadata: DatasetMetadata | None = None,
    ) -> DriftResult:
        """Compare reference vs. current datasets/predictions/outcomes for drift."""
        cfg = config or DriftConfig()
        start_perf = time.perf_counter()
        detected_at = datetime.now(timezone.utc)

        try:
            ref_norm = normalize_dataset(
                reference_data,
                target=y_reference,
                feature_names=feature_names,
            )
            cur_norm = normalize_dataset(
                current_data,
                target=y_current,
                feature_names=feature_names or ref_norm.feature_names,
            )

            if ref_norm.feature_names != cur_norm.feature_names:
                raise DriftDetectionError(
                    "Reference and current datasets must expose matching feature columns.",
                    context={
                        "reference_features": ref_norm.feature_names,
                        "current_features": cur_norm.feature_names,
                    },
                )

            adapter = resolve_adapter(model) if model is not None else None
            model_meta: ModelMetadata | None = (
                adapter.inspect_metadata() if adapter is not None else None
            )

            warnings: list[str] = []
            findings: list[ModelTestFinding] = []
            recommendations: list[Recommendation] = []

            if ref_norm.row_count == 0 or cur_norm.row_count == 0:
                warnings.append(
                    f"Empty dataset supplied (reference={ref_norm.row_count}, "
                    f"current={cur_norm.row_count}); statistical drift tests skipped."
                )
                findings.append(
                    ModelTestFinding(
                        module=AuditModule.DRIFT,
                        category="empty_dataset",
                        severity=SeverityLevel.CRITICAL,
                        title="Empty reference or current dataset for drift analysis",
                        description=(
                            f"Reference has {ref_norm.row_count} row(s) and current has "
                            f"{cur_norm.row_count} row(s)."
                        ),
                        evidence={
                            "reference_rows": ref_norm.row_count,
                            "current_rows": cur_norm.row_count,
                        },
                    )
                )
                empty_data_drift = DataDriftReport(
                    reference_sample_count=ref_norm.row_count,
                    current_sample_count=cur_norm.row_count,
                    tested_feature_count=0,
                    drifted_feature_count=0,
                    drifted_feature_share=0.0,
                    dataset_drifted=False,
                    multiple_comparison_method=cfg.multiple_comparison,
                    warnings=list(warnings),
                )
                empty_pred_drift = PredictionDriftReport(
                    available=False,
                    unavailable_reason="Skipped due to empty reference or current dataset.",
                )
                empty_concept_drift = ConceptDriftReport(
                    available=False,
                    unavailable_reason="Skipped due to empty reference or current dataset.",
                )
                score = DriftScoreBreakdown(
                    drift_severity_score=0.0,
                    stability_score=100.0,
                    data_drift_component=0.0,
                    methodology_explanation="Empty dataset provided; no drift tests executed.",
                    limitations=["Empty inputs cannot establish distribution stability or drift."],
                )
                return DriftResult(
                    model_metadata=model_meta,
                    reference_dataset_metadata=reference_metadata,
                    current_dataset_metadata=current_metadata,
                    config=cfg,
                    data_drift=empty_data_drift,
                    prediction_drift=empty_pred_drift,
                    concept_drift=empty_concept_drift,
                    score=score,
                    findings=findings,
                    recommendations=recommendations,
                    warnings=warnings,
                    statistical_limitations=self._default_limitations(),
                    execution_metadata={"empty_input": True},
                    duration_seconds=max(0.0, time.perf_counter() - start_perf),
                    detected_at=detected_at,
                )

            small_sample = (
                ref_norm.row_count < cfg.min_sample_size
                or cur_norm.row_count < cfg.min_sample_size
            )
            if small_sample:
                warnings.append(
                    f"Small sample size detected (reference={ref_norm.row_count}, "
                    f"current={cur_norm.row_count}, threshold={cfg.min_sample_size}); "
                    "statistical power is limited and p-values may be unreliable."
                )

            data_drift = self._analyze_data_drift(
                ref_norm=ref_norm,
                cur_norm=cur_norm,
                cfg=cfg,
                small_sample=small_sample,
            )
            warnings.extend(data_drift.warnings)

            pred_drift = self._analyze_prediction_drift(
                adapter=adapter,
                reference_data=reference_data,
                current_data=current_data,
                ref_count=ref_norm.row_count,
                cur_count=cur_norm.row_count,
                reference_predictions=reference_predictions,
                current_predictions=current_predictions,
                reference_probabilities=reference_probabilities,
                current_probabilities=current_probabilities,
                evaluation_config=evaluation_config,
                cfg=cfg,
                small_sample=small_sample,
            )
            warnings.extend(pred_drift.warnings)

            concept_drift = self._analyze_concept_drift(
                ref_norm=ref_norm,
                cur_norm=cur_norm,
                adapter=adapter,
                reference_data=reference_data,
                current_data=current_data,
                y_reference=y_reference,
                y_current=y_current,
                evaluation_config=evaluation_config,
                cfg=cfg,
            )
            warnings.extend(concept_drift.warnings)

            score = self._compute_drift_score(data_drift, pred_drift, concept_drift)
            self._populate_findings(
                data_drift=data_drift,
                pred_drift=pred_drift,
                concept_drift=concept_drift,
                cfg=cfg,
                findings=findings,
                recommendations=recommendations,
            )

            return DriftResult(
                model_metadata=model_meta,
                reference_dataset_metadata=reference_metadata,
                current_dataset_metadata=current_metadata,
                config=cfg,
                data_drift=data_drift,
                prediction_drift=pred_drift,
                concept_drift=concept_drift,
                score=score,
                findings=findings,
                recommendations=recommendations,
                warnings=list(dict.fromkeys(warnings)),
                statistical_limitations=self._default_limitations(),
                execution_metadata={
                    "reference_rows": ref_norm.row_count,
                    "current_rows": cur_norm.row_count,
                    "feature_count": ref_norm.column_count,
                    "multiple_comparison": cfg.multiple_comparison.value,
                },
                duration_seconds=max(0.0, time.perf_counter() - start_perf),
                detected_at=detected_at,
            )

        except MetrivaError:
            raise
        except Exception as exc:
            raise DriftDetectionError(
                f"Drift detection failed: {exc}",
                cause=exc,
            ) from exc

    def _default_limitations(self) -> list[str]:
        return [
            "Input data drift indicates covariate or missingness shift; it does not prove concept "
            "drift or model degradation without labeled target outcomes.",
            "Statistical significance (p < alpha) depends on sample size and does not "
            "automatically establish operational or business significance.",
            "Univariate drift checks analyze features independently and may miss multivariate "
            "joint distribution shifts.",
        ]

    def _analyze_data_drift(
        self,
        *,
        ref_norm: NormalizedDataset,
        cur_norm: NormalizedDataset,
        cfg: DriftConfig,
        small_sample: bool,
    ) -> DataDriftReport:
        th = cfg.thresholds
        raw_results: list[dict[str, Any]] = []
        raw_pvals: list[float | None] = []
        warnings: list[str] = []

        for ref_col in ref_norm.columns:
            cur_col = cur_norm.column_map[ref_col.name]
            ref_miss_rate = (
                float(np.mean(ref_col.missing_mask)) if ref_norm.row_count > 0 else 0.0
            )
            cur_miss_rate = (
                float(np.mean(cur_col.missing_mask)) if cur_norm.row_count > 0 else 0.0
            )
            miss_delta = abs(cur_miss_rate - ref_miss_rate)

            ref_valid = ref_col.values[~ref_col.missing_mask]
            cur_valid = cur_col.values[~cur_col.missing_mask]

            psi: float | None = None
            jsd: float | None = None
            ks_stat: float | None = None
            chi2_stat: float | None = None
            pval: float | None = None
            skip_reason: str | None = None

            if ref_col.inferred_dtype == ColumnDType.NUMERICAL:
                try:
                    ref_f = np.asarray(ref_valid, dtype=float)
                    cur_f = np.asarray(cur_valid, dtype=float)
                    ref_f = ref_f[np.isfinite(ref_f)]
                    cur_f = cur_f[np.isfinite(cur_f)]
                except (TypeError, ValueError):
                    ref_f = np.array([], dtype=float)
                    cur_f = np.array([], dtype=float)

                if len(ref_f) >= 2 and len(cur_f) >= 2:
                    psi, jsd = compute_numeric_psi_and_jsd(
                        ref_f,
                        cur_f,
                        n_bins=cfg.psi_bins,
                        eps=cfg.psi_epsilon,
                    )
                    ks_res = compute_ks_2samp(ref_f, cur_f)
                    if ks_res is not None:
                        ks_stat, pval = ks_res
                else:
                    skip_reason = (
                        "Fewer than 2 finite numeric observations in reference or current."
                    )
            else:
                ref_labels = [str(v) for v in ref_valid]
                cur_labels = [str(v) for v in cur_valid]
                chi2_stat, pval, psi, jsd, skip_reason = compute_chi2_categorical(
                    ref_labels, cur_labels
                )

            raw_pvals.append(pval)
            raw_results.append(
                {
                    "feature": ref_col.name,
                    "dtype": ref_col.inferred_dtype.value,
                    "ref_n": len(ref_valid),
                    "cur_n": len(cur_valid),
                    "ref_miss": ref_miss_rate,
                    "cur_miss": cur_miss_rate,
                    "miss_delta": miss_delta,
                    "psi": psi,
                    "jsd": jsd,
                    "ks": ks_stat,
                    "chi2": chi2_stat,
                    "pval": pval,
                    "skip": skip_reason,
                }
            )

        adjusted = adjust_p_values(raw_pvals, cfg.multiple_comparison)

        feature_results: list[FeatureDriftResult] = []
        drifted_features: list[str] = []
        miss_drifted: list[str] = []
        psi_vals: list[float] = []

        for item, adj_p in zip(raw_results, adjusted, strict=True):
            reasons: list[str] = []
            psi = item["psi"]
            jsd = item["jsd"]
            miss_delta = item["miss_delta"]
            if psi is not None:
                psi_vals.append(psi)
                if psi >= th.psi_moderate:
                    reasons.append(f"psi={psi:.4f} >= {th.psi_moderate:.2f}")
            if jsd is not None and jsd >= th.js_moderate:
                reasons.append(f"jsd={jsd:.4f} >= {th.js_moderate:.2f}")
            if adj_p is not None and adj_p < th.significance_level:
                # Only trigger statistical-test drift if effect size or p-value indicates shift;
                # guard identical/degenerate ties explicitly via psi/jsd/statistic > 0.
                stat_pos = (item["ks"] or 0.0) > 0.0 or (item["chi2"] or 0.0) > 0.0
                if stat_pos:
                    reasons.append(
                        f"adjusted_p={adj_p:.4g} < {th.significance_level:.2f}"
                    )
            if miss_delta >= th.missing_rate_delta_threshold:
                reasons.append(
                    f"missing_rate_delta={miss_delta:.2%} >= {th.missing_rate_delta_threshold:.0%}"
                )
                miss_drifted.append(item["feature"])

            drifted = len(reasons) > 0
            if drifted:
                drifted_features.append(item["feature"])

            if (psi is not None and psi >= th.psi_severe) or (
                jsd is not None and jsd >= th.js_severe
            ) or miss_delta >= max(0.20, th.missing_rate_delta_threshold * 2.0):
                sev = SeverityLevel.HIGH
            elif drifted:
                sev = SeverityLevel.MEDIUM
            else:
                sev = SeverityLevel.LOW

            feature_results.append(
                FeatureDriftResult(
                    feature=item["feature"],
                    dtype=item["dtype"],
                    reference_count=item["ref_n"],
                    current_count=item["cur_n"],
                    reference_missing_rate=item["ref_miss"],
                    current_missing_rate=item["cur_miss"],
                    missing_rate_delta=miss_delta,
                    psi=psi,
                    js_divergence=jsd,
                    ks_statistic=item["ks"],
                    chi2_statistic=item["chi2"],
                    p_value=item["pval"],
                    adjusted_p_value=adj_p,
                    drifted=drifted,
                    drift_reasons=reasons,
                    severity=sev,
                    small_sample_warning=small_sample,
                    skipped_reason=item["skip"],
                )
            )

        tested_count = len(feature_results)
        drifted_count = len(drifted_features)
        drifted_share = float(drifted_count / tested_count) if tested_count > 0 else 0.0
        dataset_drifted = drifted_share >= cfg.drift_share_alert_threshold or any(
            f.severity == SeverityLevel.HIGH for f in feature_results
        )
        overall_psi_mean = float(np.mean(psi_vals)) if psi_vals else None

        return DataDriftReport(
            reference_sample_count=ref_norm.row_count,
            current_sample_count=cur_norm.row_count,
            tested_feature_count=tested_count,
            drifted_feature_count=drifted_count,
            drifted_feature_share=drifted_share,
            dataset_drifted=dataset_drifted,
            overall_psi_mean=overall_psi_mean,
            feature_results=feature_results,
            drifted_features=drifted_features,
            missing_rate_drifted_features=miss_drifted,
            multiple_comparison_method=cfg.multiple_comparison,
            warnings=warnings,
        )

    def _analyze_prediction_drift(
        self,
        *,
        adapter: Any | None,
        reference_data: Any,
        current_data: Any,
        ref_count: int,
        cur_count: int,
        reference_predictions: Any,
        current_predictions: Any,
        reference_probabilities: Any,
        current_probabilities: Any,
        evaluation_config: EvaluationConfig | None,
        cfg: DriftConfig,
        small_sample: bool,
    ) -> PredictionDriftReport:
        warnings: list[str] = []
        y_ref_pred = reference_predictions
        y_cur_pred = current_predictions
        p_ref = reference_probabilities
        p_cur = current_probabilities

        if (y_ref_pred is None or y_cur_pred is None) and adapter is not None:
            try:
                y_ref_pred = adapter.predict(reference_data)
                y_cur_pred = adapter.predict(current_data)
                caps = adapter.get_capabilities()
                if caps.predict_proba is True and p_ref is None and p_cur is None:
                    p_ref = adapter.predict_proba(reference_data)
                    p_cur = adapter.predict_proba(current_data)
            except Exception as exc:
                return PredictionDriftReport(
                    available=False,
                    unavailable_reason=f"Model inference for prediction drift failed: {exc}",
                )

        if y_ref_pred is None or y_cur_pred is None:
            return PredictionDriftReport(
                available=False,
                unavailable_reason=(
                    "Neither explicit reference/current predictions nor a model adapter was "
                    "supplied."
                ),
            )

        y_ref_arr = np.asarray(y_ref_pred)
        y_cur_arr = np.asarray(y_cur_pred)
        if len(y_ref_arr) != ref_count or len(y_cur_arr) != cur_count:
            raise DriftDetectionError(
                "Prediction array lengths must match reference and current dataset row counts."
            )

        task_type = (
            evaluation_config.task_type
            if evaluation_config is not None
            else (adapter.inspect_metadata().task_type if adapter is not None else None)
        )
        task_kind = _infer_task_kind(y_ref_arr, task_type)
        th = cfg.thresholds

        prob_psi: float | None = None
        prob_ks: float | None = None
        prob_p: float | None = None
        if p_ref is not None and p_cur is not None:
            pr_arr = np.asarray(p_ref, dtype=float)
            pc_arr = np.asarray(p_cur, dtype=float)
            pr_1d = pr_arr[:, -1] if pr_arr.ndim == 2 and pr_arr.shape[1] >= 2 else pr_arr.ravel()
            pc_1d = pc_arr[:, -1] if pc_arr.ndim == 2 and pc_arr.shape[1] >= 2 else pc_arr.ravel()
            pr_1d = pr_1d[np.isfinite(pr_1d)]
            pc_1d = pc_1d[np.isfinite(pc_1d)]
            if len(pr_1d) >= 2 and len(pc_1d) >= 2:
                prob_psi, _ = compute_numeric_psi_and_jsd(
                    pr_1d, pc_1d, n_bins=cfg.psi_bins, eps=cfg.psi_epsilon
                )
                ks_p_res = compute_ks_2samp(pr_1d, pc_1d)
                if ks_p_res is not None:
                    prob_ks, prob_p = ks_p_res

        if task_kind == "regression":
            rf = np.asarray(y_ref_arr, dtype=float).ravel()
            cf = np.asarray(y_cur_arr, dtype=float).ravel()
            rf = rf[np.isfinite(rf)]
            cf = cf[np.isfinite(cf)]
            psi, jsd = compute_numeric_psi_and_jsd(rf, cf, n_bins=cfg.psi_bins, eps=cfg.psi_epsilon)
            ks_res = compute_ks_2samp(rf, cf)
            ks_stat, pval = ks_res if ks_res is not None else (None, None)
            drifted = (
                psi >= th.psi_moderate
                or jsd >= th.js_moderate
                or (pval is not None and pval < th.significance_level and (ks_stat or 0.0) > 0.0)
            )
            return PredictionDriftReport(
                available=True,
                task_type=task_type,
                reference_mean=float(np.mean(rf)) if len(rf) > 0 else None,
                current_mean=float(np.mean(cf)) if len(cf) > 0 else None,
                psi=psi,
                js_divergence=jsd,
                ks_statistic=ks_stat,
                p_value=pval,
                drifted=drifted,
                probability_drift_psi=prob_psi,
                probability_drift_ks=prob_ks,
                probability_drift_p_value=prob_p,
                warnings=warnings,
            )

        # Classification / discrete label predictions
        ref_labels = [str(v) for v in y_ref_arr.ravel()]
        cur_labels = [str(v) for v in y_cur_arr.ravel()]
        ref_counter = Counter(ref_labels)
        cur_counter = Counter(cur_labels)
        ref_dist = {k: float(v / len(ref_labels)) for k, v in sorted(ref_counter.items())}
        cur_dist = {k: float(v / len(cur_labels)) for k, v in sorted(cur_counter.items())}

        chi2, pval, psi, jsd, skip = compute_chi2_categorical(ref_labels, cur_labels)
        if skip and not small_sample:
            warnings.append(f"Prediction chi-square skipped: {skip}")

        drifted = (
            psi >= th.psi_moderate
            or jsd >= th.js_moderate
            or (pval is not None and pval < th.significance_level and (chi2 or 0.0) > 0.0)
            or (prob_psi is not None and prob_psi >= th.psi_moderate)
        )
        return PredictionDriftReport(
            available=True,
            task_type=task_type,
            psi=psi,
            js_divergence=jsd,
            chi2_statistic=chi2,
            p_value=pval,
            drifted=drifted,
            class_distribution_reference=ref_dist,
            class_distribution_current=cur_dist,
            probability_drift_psi=prob_psi,
            probability_drift_ks=prob_ks,
            probability_drift_p_value=prob_p,
            warnings=warnings,
        )

    def _analyze_concept_drift(
        self,
        *,
        ref_norm: NormalizedDataset,
        cur_norm: NormalizedDataset,
        adapter: Any | None,
        reference_data: Any,
        current_data: Any,
        y_reference: Any,
        y_current: Any,
        evaluation_config: EvaluationConfig | None,
        cfg: DriftConfig,
    ) -> ConceptDriftReport:
        if y_reference is None or y_current is None:
            return ConceptDriftReport(
                available=False,
                unavailable_reason=(
                    "Labeled reference and current target arrays (y_reference, y_current) are "
                    "required to evaluate concept drift."
                ),
            )
        if (
            ref_norm.target_values is None
            or ref_norm.target_missing_mask is None
            or ref_norm.target_dtype is None
            or cur_norm.target_values is None
            or cur_norm.target_missing_mask is None
            or cur_norm.target_dtype is None
        ):
            return ConceptDriftReport(
                available=False,
                unavailable_reason="Target values could not be aligned with datasets.",
            )

        th = cfg.thresholds
        assoc_deltas: dict[str, float] = {}
        shifted_features: list[str] = []
        for col in ref_norm.columns:
            cur_col = cur_norm.column_map[col.name]
            ref_assoc = _feature_target_association(
                col,
                ref_norm.target_values,
                ref_norm.target_missing_mask,
                ref_norm.target_dtype,
            )
            cur_assoc = _feature_target_association(
                cur_col,
                cur_norm.target_values,
                cur_norm.target_missing_mask,
                cur_norm.target_dtype,
            )
            if ref_assoc is not None and cur_assoc is not None:
                delta = abs(cur_assoc - ref_assoc)
                assoc_deltas[col.name] = delta
                if delta >= th.relationship_shift_threshold:
                    shifted_features.append(col.name)

        # Target distribution shift
        target_psi: float | None = None
        if ref_norm.target_dtype == ColumnDType.NUMERICAL:
            tr = np.asarray(ref_norm.target_values[~ref_norm.target_missing_mask], dtype=float)
            tc = np.asarray(cur_norm.target_values[~cur_norm.target_missing_mask], dtype=float)
            tr = tr[np.isfinite(tr)]
            tc = tc[np.isfinite(tc)]
            if len(tr) >= 2 and len(tc) >= 2:
                target_psi, _ = compute_numeric_psi_and_jsd(
                    tr, tc, n_bins=cfg.psi_bins, eps=cfg.psi_epsilon
                )
        else:
            ref_t_labels = [
                str(v) for v in ref_norm.target_values[~ref_norm.target_missing_mask]
            ]
            cur_t_labels = [
                str(v) for v in cur_norm.target_values[~cur_norm.target_missing_mask]
            ]
            cats = sorted(set(ref_t_labels) | set(cur_t_labels))
            if cats:
                rc = Counter(ref_t_labels)
                cc = Counter(cur_t_labels)
                target_psi, _ = compute_discrete_psi_and_jsd(
                    np.array([rc.get(c, 0) for c in cats], dtype=float),
                    np.array([cc.get(c, 0) for c in cats], dtype=float),
                    eps=cfg.psi_epsilon,
                )

        # Compare model metrics across reference and current periods if model + config given
        primary_metric: str | None = None
        ref_metric_val: float | None = None
        cur_metric_val: float | None = None
        perf_deg: float | None = None
        rel_deg: float | None = None
        warnings: list[str] = []

        if adapter is not None and evaluation_config is not None:
            primary_metric = evaluation_config.primary_metric
            try:
                ref_eval = self.evaluation_engine.evaluate(
                    adapter=adapter,
                    X_test=reference_data,
                    y_test=y_reference,
                    config=evaluation_config,
                )
                cur_eval = self.evaluation_engine.evaluate(
                    adapter=adapter,
                    X_test=current_data,
                    y_test=y_current,
                    config=evaluation_config,
                )
                ref_metric_val = ref_eval.metrics.get(primary_metric)
                cur_metric_val = cur_eval.metrics.get(primary_metric)
                if ref_metric_val is not None and cur_metric_val is not None:
                    direction = (
                        self.evaluation_engine.metric_registry.get(primary_metric)
                        .definition.optimization_direction
                        if self.evaluation_engine.metric_registry.has(primary_metric)
                        else OptimizationDirection.MAXIMIZE
                    )
                    if direction == OptimizationDirection.MINIMIZE:
                        raw_deg = cur_metric_val - ref_metric_val
                    else:
                        raw_deg = ref_metric_val - cur_metric_val
                    perf_deg = max(0.0, float(raw_deg))
                    rel_deg = max(0.0, perf_deg / max(abs(ref_metric_val), 1e-6))
            except Exception as exc:
                warnings.append(f"Concept drift metric comparison failed: {exc}")

        suspected = bool(
            shifted_features
            or (rel_deg is not None and rel_deg >= th.concept_degradation_pct_threshold)
        )
        if rel_deg is not None and rel_deg >= max(0.20, th.concept_degradation_pct_threshold * 2.0):
            sev = SeverityLevel.CRITICAL
        elif suspected:
            sev = SeverityLevel.HIGH
        else:
            sev = SeverityLevel.LOW

        return ConceptDriftReport(
            available=True,
            primary_metric=primary_metric,
            reference_metric=ref_metric_val,
            current_metric=cur_metric_val,
            performance_degradation=perf_deg,
            relative_degradation_pct=rel_deg,
            target_psi=target_psi,
            relationship_shift_features=shifted_features,
            feature_target_association_deltas=assoc_deltas,
            concept_drift_suspected=suspected,
            severity=sev,
            warnings=warnings,
        )

    def _compute_drift_score(
        self,
        data_drift: DataDriftReport,
        pred_drift: PredictionDriftReport,
        concept_drift: ConceptDriftReport,
    ) -> DriftScoreBreakdown:
        # Data drift severity component (0 = no drift, 100 = severe widespread drift)
        psi_norm = min(1.0, (data_drift.overall_psi_mean or 0.0) / 0.50) * 100.0
        share_norm = data_drift.drifted_feature_share * 100.0
        data_comp = min(100.0, 0.50 * share_norm + 0.50 * psi_norm)

        pred_comp: float | None = None
        if pred_drift.available:
            p_psi = pred_drift.probability_drift_psi or pred_drift.psi or 0.0
            p_jsd = pred_drift.js_divergence or 0.0
            pred_comp = min(100.0, max(min(1.0, p_psi / 0.50) * 100.0, p_jsd * 200.0))

        concept_comp: float | None = None
        if concept_drift.available:
            rel_deg_score = min(1.0, (concept_drift.relative_degradation_pct or 0.0) * 2.0) * 100.0
            max_assoc = (
                max(concept_drift.feature_target_association_deltas.values())
                if concept_drift.feature_target_association_deltas
                else 0.0
            )
            assoc_score = min(1.0, max_assoc * 2.0) * 100.0
            concept_comp = max(rel_deg_score, assoc_score)

        active_terms = [(data_comp, 0.45)]
        if pred_comp is not None:
            active_terms.append((pred_comp, 0.25))
        if concept_comp is not None:
            active_terms.append((concept_comp, 0.30))

        total_w = sum(w for _, w in active_terms)
        sev_score = sum(val * w for val, w in active_terms) / total_w
        sev_score = float(max(0.0, min(100.0, sev_score)))
        stability = float(max(0.0, min(100.0, 100.0 - sev_score)))

        return DriftScoreBreakdown(
            drift_severity_score=sev_score,
            stability_score=stability,
            data_drift_component=float(data_comp),
            prediction_drift_component=pred_comp,
            concept_drift_component=concept_comp,
            methodology_explanation=(
                "Drift severity score (0-100, higher = stronger drift) combines available data "
                "drift share/PSI, prediction drift PSI/JSD, and labeled concept drift "
                "(performance degradation and association shift), normalized strictly "
                "over available checks."
            ),
            limitations=[
                "Composite drift scores compress heterogeneous statistical signals and should "
                "always be interpreted alongside per-feature PSI, KS/Chi2 tests, and labeled "
                "performance monitoring.",
            ],
        )

    def _populate_findings(
        self,
        *,
        data_drift: DataDriftReport,
        pred_drift: PredictionDriftReport,
        concept_drift: ConceptDriftReport,
        cfg: DriftConfig,
        findings: list[ModelTestFinding],
        recommendations: list[Recommendation],
    ) -> None:
        if data_drift.dataset_drifted:
            sev = (
                SeverityLevel.HIGH
                if any(f.severity == SeverityLevel.HIGH for f in data_drift.feature_results)
                else SeverityLevel.MEDIUM
            )
            findings.append(
                ModelTestFinding(
                    module=AuditModule.DRIFT,
                    category="data_drift",
                    severity=sev,
                    title="Input covariate drift detected between reference and current datasets",
                    description=(
                        f"{data_drift.drifted_feature_count} of "
                        f"{data_drift.tested_feature_count} feature(s) "
                        f"({data_drift.drifted_feature_share:.1%}) exceeded configured drift "
                        "thresholds."
                    ),
                    affected_features=list(data_drift.drifted_features),
                    evidence={
                        "drifted_features": data_drift.drifted_features,
                        "overall_psi_mean": data_drift.overall_psi_mean,
                        "multiple_comparison": cfg.multiple_comparison.value,
                    },
                    recommended_action=(
                        "Inspect upstream data pipelines and evaluate whether drifted features "
                        "impact target performance once labels arrive."
                    ),
                )
            )
            recommendations.append(
                Recommendation(
                    title="Monitor and investigate input feature distribution drift",
                    description=(
                        f"Data drift detected across {', '.join(data_drift.drifted_features[:5])}."
                    ),
                    category=RecommendationCategory.DRIFT,
                    severity=sev,
                    evidence={"drifted_feature_share": data_drift.drifted_feature_share},
                    suggested_action=(
                        "Validate data preprocessing consistency and collect current ground-truth "
                        "labels before triggering retraining."
                    ),
                    confidence=0.78,
                )
            )

        if pred_drift.available and pred_drift.drifted:
            findings.append(
                ModelTestFinding(
                    module=AuditModule.DRIFT,
                    category="prediction_drift",
                    severity=SeverityLevel.MEDIUM,
                    title="Model prediction distribution shifted relative to reference baseline",
                    description=(
                        f"Prediction PSI={pred_drift.psi or 0.0:.4f}, "
                        f"JSD={pred_drift.js_divergence or 0.0:.4f}."
                    ),
                    evidence={
                        "psi": pred_drift.psi,
                        "js_divergence": pred_drift.js_divergence,
                        "p_value": pred_drift.p_value,
                    },
                    recommended_action=(
                        "Audit upstream covariate changes and monitor downstream business metrics."
                    ),
                )
            )

        if concept_drift.available and concept_drift.concept_drift_suspected:
            findings.append(
                ModelTestFinding(
                    module=AuditModule.DRIFT,
                    category="concept_drift",
                    severity=concept_drift.severity,
                    title="Suspected concept drift / labeled performance shift",
                    description=(
                        f"Concept drift signals detected across labeled periods "
                        f"(relationship shifts: {concept_drift.relationship_shift_features}, "
                        f"relative metric degradation: "
                        f"{(concept_drift.relative_degradation_pct or 0.0):.2%})."
                    ),
                    affected_features=list(concept_drift.relationship_shift_features),
                    evidence={
                        "reference_metric": concept_drift.reference_metric,
                        "current_metric": concept_drift.current_metric,
                        "relative_degradation_pct": concept_drift.relative_degradation_pct,
                    },
                    recommended_action=(
                        "Evaluate controlled retraining on recent labeled periods and verify "
                        "whether label definitions changed."
                    ),
                )
            )
            recommendations.append(
                Recommendation(
                    title="Evaluate retraining or recalibration due to concept drift",
                    description=(
                        "Labeled evaluation metrics or feature-target relationships shifted "
                        "between reference and current data."
                    ),
                    category=RecommendationCategory.DRIFT,
                    severity=concept_drift.severity,
                    evidence={
                        "relative_degradation_pct": concept_drift.relative_degradation_pct,
                        "relationship_shift_features": concept_drift.relationship_shift_features,
                    },
                    suggested_action=(
                        "Run controlled validation experiments comparing current baseline against "
                        "models retrained on recent labeled data."
                    ),
                    confidence=0.82,
                )
            )


__all__ = ["DriftDetectionEngine"]
