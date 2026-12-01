"""Time-series quality checks, forecasting/anomaly metrics, and temporal robustness."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.data import _coerce_timestamp_epoch, normalize_timeseries_inputs
from metriva.evaluation.metrics import OptimizationDirection
from metriva.universal.config import TestRegime, TimeSeriesAuditConfig
from metriva.universal.results import (
    DomainPerturbationScenarioResult,
    TimeSeriesAnomalyReport,
    TimeSeriesDataQualityReport,
)

SUPPORTED_TIMESERIES_STRATEGIES: tuple[str, ...] = (
    "missing_intervals",
    "noise",
    "sudden_spikes",
    "distribution_shift",
    "out_of_range_values",
    "window_size_variation",
)


def audit_time_series_quality(
    X: Any,
    *,
    timestamp_column: str | None = None,
    timestamps: Sequence[Any] | None = None,
    test_X: Any = None,
    test_timestamps: Sequence[Any] | None = None,
    config: TimeSeriesAuditConfig | None = None,
) -> TimeSeriesDataQualityReport:
    """Audit temporal ordering, missingness, duplicate/irregular timestamps & future leakage."""
    cfg = config or TimeSeriesAuditConfig()
    contract, adapted, resolved_ts = normalize_timeseries_inputs(
        X,
        timestamp_column=timestamp_column,
        timestamps=timestamps,
        forecast_horizon=cfg.forecast_horizon,
    )

    missing_values = 0
    cls = type(adapted)
    if cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas"):
        val_df = adapted.drop(columns=[timestamp_column]) if timestamp_column else adapted
        missing_values = int(val_df.isna().sum().sum())
    else:
        arr = np.asarray(adapted)
        if np.issubdtype(arr.dtype, np.number):
            missing_values = int(np.sum(~np.isfinite(arr)))

    missing_ts = 0
    dup_ts = 0
    out_of_order = 0
    irregular = 0
    gaps = 0
    median_freq: float | None = None
    issues: list[str] = []
    warnings = list(contract.warnings)

    parsed_train: list[float] = []
    if resolved_ts is not None:
        epochs = [_coerce_timestamp_epoch(t) for t in resolved_ts]
        missing_ts = sum(1 for e in epochs if e is None)
        parsed_train = [e for e in epochs if e is not None]
        if len(parsed_train) >= 2:
            diffs = [parsed_train[i] - parsed_train[i - 1] for i in range(1, len(parsed_train))]
            out_of_order = sum(1 for d in diffs if d < 0.0)
            dup_ts = sum(1 for d in diffs if abs(d) == 0.0)
            pos_diffs = [d for d in diffs if d > 0.0]
            if pos_diffs:
                median_freq = float(np.median(pos_diffs))
                if median_freq > 0.0:
                    tol = cfg.tolerance_ratio * median_freq
                    gap_thr = cfg.gap_multiplier * median_freq
                    irregular = sum(1 for d in pos_diffs if abs(d - median_freq) > tol)
                    gaps = sum(1 for d in pos_diffs if d > gap_thr)

    future_leakage = False
    leakage_evidence: list[str] = []
    if test_X is not None or test_timestamps is not None:
        if test_X is not None:
            _, _, test_ts_resolved = normalize_timeseries_inputs(
                test_X,
                timestamp_column=timestamp_column,
                timestamps=test_timestamps,
            )
        else:
            test_ts_resolved = list(test_timestamps) if test_timestamps is not None else None
        if test_ts_resolved is not None and parsed_train:
            parsed_test = [
                e for e in (_coerce_timestamp_epoch(t) for t in test_ts_resolved) if e is not None
            ]
            if parsed_test and parsed_train:
                max_tr = max(parsed_train)
                min_te = min(parsed_test)
                if min_te <= max_tr:
                    future_leakage = True
                    leakage_evidence.append(
                        f"Test split starts at epoch {min_te:.2f} <= max train epoch {max_tr:.2f}."
                    )

    if missing_values > 0:
        issues.append(f"Detected {missing_values} missing/non-finite observation value(s).")
    if missing_ts > 0:
        issues.append(f"Detected {missing_ts} missing or unparseable timestamp(s).")
    if dup_ts > 0:
        issues.append(f"Detected {dup_ts} duplicate consecutive timestamp(s).")
    if out_of_order > 0:
        issues.append(f"Detected {out_of_order} out-of-order observation step(s).")
    if irregular > 0 or gaps > 0:
        issues.append(f"Detected irregular_intervals={irregular} and time_gaps={gaps}.")
    if future_leakage:
        issues.append("Suspected future-to-past temporal leakage across train/test splits.")

    return TimeSeriesDataQualityReport(
        observation_count=contract.observation_count,
        missing_value_count=missing_values,
        missing_timestamp_count=missing_ts,
        duplicate_timestamp_count=dup_ts,
        out_of_order_count=out_of_order,
        irregular_interval_count=irregular,
        gap_count=gaps,
        detected_frequency_seconds=round(median_freq, 6) if median_freq is not None else None,
        future_leakage_suspected=future_leakage,
        future_leakage_evidence=leakage_evidence,
        issues=issues,
        warnings=warnings,
    )


def evaluate_time_series_anomaly(
    y_true: Any,
    y_pred: Any,
) -> TimeSeriesAnomalyReport:
    """Compute binary anomaly detection metrics, FPR, and contiguous event detection delay."""
    yt = np.asarray(y_true).ravel().astype(int)
    yp = np.asarray(y_pred).ravel().astype(int)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"Anomaly ground truth length ({yt.shape[0]}) != pred ({yp.shape[0]}).")

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    acc = float((tp + tn) / max(1, len(yt)))

    # Segment-level event detection delay
    events: list[tuple[int, int]] = []
    idx = 0
    while idx < len(yt):
        if yt[idx] == 1:
            start = idx
            while idx + 1 < len(yt) and yt[idx + 1] == 1:
                idx += 1
            events.append((start, idx))
        idx += 1

    delays: list[float] = []
    detected_events = 0
    for start, end in events:
        hits = np.where(yp[start : end + 1] == 1)[0]
        if len(hits) > 0:
            detected_events += 1
            delays.append(float(hits[0]))

    return TimeSeriesAnomalyReport(
        observation_count=len(yt),
        precision=round(prec, 6),
        recall=round(rec, 6),
        f1=round(f1, 6),
        false_positive_rate=round(fpr, 6),
        accuracy=round(acc, 6),
        true_anomaly_events=len(events),
        detected_anomaly_events=detected_events,
        mean_detection_delay_steps=round(float(np.mean(delays)), 6) if delays else None,
        max_detection_delay_steps=round(float(np.max(delays)), 6) if delays else None,
    )


def apply_time_series_perturbation(
    X: Any,
    *,
    strategy: str,
    noise_level: float = 0.15,
    spike_multiplier: float = 4.0,
    seed: int = 42,
) -> tuple[Any | None, dict[str, Any], str | None]:
    """Perturb temporal inputs on a fresh copy while preserving sample ordering."""
    if strategy not in SUPPORTED_TIMESERIES_STRATEGIES:
        return None, {"strategy": strategy}, f"Unsupported time series strategy '{strategy}'."

    cls = type(X)
    is_df = cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas")
    arr = X.to_numpy(dtype=float, copy=True) if is_df else np.array(X, dtype=float, copy=True)

    if arr.ndim not in (1, 2, 3):
        return None, {"strategy": strategy}, f"Unsupported time series rank {arr.ndim}."

    rng = np.random.default_rng(seed)
    std = float(np.nanstd(arr))
    scale = std if std > 1e-8 else max(1.0, abs(float(np.nanmean(arr))) * 0.1)
    params: dict[str, Any] = {
        "strategy": strategy,
        "noise_level": noise_level,
        "spike_multiplier": spike_multiplier,
        "seed": seed,
        "preserves_temporal_order": True,
    }

    n = arr.shape[0]
    if strategy == "noise":
        arr = arr + rng.normal(loc=0.0, scale=noise_level * scale, size=arr.shape)
    elif strategy == "sudden_spikes":
        if arr.ndim == 1:
            pos = max(0, n // 2)
            arr[pos] += spike_multiplier * scale
        elif arr.ndim == 2:
            pos = max(0, n // 2)
            arr[pos, :] += spike_multiplier * scale
        else:
            pos_t = max(0, arr.shape[1] // 2)
            arr[:, pos_t, :] += spike_multiplier * scale
    elif strategy == "distribution_shift":
        half = max(0, n // 2)
        arr[half:] += 0.5 * scale
    elif strategy == "out_of_range_values":
        hi = float(np.nanmax(arr))
        if arr.ndim == 1:
            arr[-1] = hi + spike_multiplier * scale
        elif arr.ndim == 2:
            arr[-1, :] = hi + spike_multiplier * scale
        else:
            arr[:, -1, :] = hi + spike_multiplier * scale
    elif strategy == "missing_intervals":
        # Forward-fill simulation across a dropped span without shuffling rows
        if arr.ndim <= 2:
            s = max(1, n // 3)
            e = min(n, s + max(1, n // 10))
            arr[s:e] = arr[s - 1]
            params["imputed_span"] = [s, e]
        else:
            t_len = arr.shape[1]
            s = max(1, t_len // 3)
            e = min(t_len, s + max(1, t_len // 6))
            arr[:, s:e, :] = arr[:, s - 1 : s, :]
            params["imputed_step_span"] = [s, e]
    elif strategy == "window_size_variation":
        if arr.ndim == 3 and arr.shape[1] >= 4:
            drop_k = max(1, arr.shape[1] // 4)
            arr[:, :drop_k, :] = 0.0
            params["masked_prefix_steps"] = drop_k
        elif arr.ndim == 2 and arr.shape[1] >= 4:
            drop_k = max(1, arr.shape[1] // 4)
            arr[:, :drop_k] = 0.0
            params["masked_prefix_lags"] = drop_k
        else:
            return (
                None,
                params,
                "window_size_variation requires >= 4 lookback steps/lags.",
            )

    if is_df:
        out_df = X.copy()
        for col_idx, col in enumerate(out_df.columns):
            out_df[col] = arr[:, col_idx]
        return out_df, params, None
    return arr, params, None


def test_time_series_robustness(
    adapter: BaseModelAdapter,
    X: Any,
    y_true: Any,
    *,
    baseline_metric_value: float,
    baseline_predictions: npt.NDArray[Any],
    metric_fn: Any,
    direction: OptimizationDirection = OptimizationDirection.MINIMIZE,
    config: TimeSeriesAuditConfig | None = None,
) -> list[DomainPerturbationScenarioResult]:
    """Evaluate ordered time-series robustness scenarios without shuffling."""
    cfg = config or TimeSeriesAuditConfig()
    results: list[DomainPerturbationScenarioResult] = []
    is_cls = direction == OptimizationDirection.MAXIMIZE and np.all(
        np.isin(baseline_predictions, [0, 1])
    )
    for idx, strategy in enumerate(cfg.robustness_strategies):
        pert_X, params, err = apply_time_series_perturbation(
            X,
            strategy=strategy,
            noise_level=cfg.noise_level,
            spike_multiplier=cfg.spike_multiplier,
            seed=cfg.random_seed + idx,
        )
        if pert_X is None:
            results.append(
                DomainPerturbationScenarioResult(
                    strategy=strategy,
                    regime=TestRegime.ORDINARY_ROBUSTNESS,
                    parameters=params,
                    executed=False,
                    unsupported_reason=err or "Time series perturbation skipped.",
                )
            )
            continue

        pert_pred = np.asarray(adapter.predict(pert_X))
        pert_metric = float(metric_fn(y_true, pert_pred))
        deg = (
            max(0.0, pert_metric - baseline_metric_value)
            if direction == OptimizationDirection.MINIMIZE
            else max(0.0, baseline_metric_value - pert_metric)
        )
        rel_deg = deg / max(abs(baseline_metric_value), 1e-6)
        flip_rate = float(np.mean(pert_pred != baseline_predictions)) if is_cls else None
        results.append(
            DomainPerturbationScenarioResult(
                strategy=strategy,
                regime=TestRegime.ORDINARY_ROBUSTNESS,
                parameters=params,
                executed=True,
                baseline_metric=round(baseline_metric_value, 6),
                perturbed_metric=round(pert_metric, 6),
                degradation=round(deg, 6),
                relative_degradation=round(rel_deg, 6),
                prediction_flip_rate=round(flip_rate, 6) if flip_rate is not None else None,
                prediction_consistency=round(1.0 - flip_rate, 6) if flip_rate is not None else None,
            )
        )
    return results


__all__ = [
    "SUPPORTED_TIMESERIES_STRATEGIES",
    "apply_time_series_perturbation",
    "audit_time_series_quality",
    "evaluate_time_series_anomaly",
    "test_time_series_robustness",
]
