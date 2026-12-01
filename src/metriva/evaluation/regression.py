"""Regression evaluation metrics for single-output and multi-output targets."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.core.enums import TaskType
from metriva.evaluation.exceptions import EvaluationError
from metriva.evaluation.metrics import (
    MetricCalculator,
    MetricDefinition,
    OptimizationDirection,
    PredictionType,
)


@dataclass
class RegressionContext:
    """Context passed to regression metric calculators."""

    y_true: npt.NDArray[Any]
    y_pred: npt.NDArray[Any]
    options: dict[str, Any]
    warnings: list[str]
    undefined_reasons: dict[str, str]


def _sklearn_metrics() -> Any:
    return importlib.import_module("sklearn.metrics")


def _record_undefined(ctx: RegressionContext, metric_id: str, reason: str) -> None:
    ctx.undefined_reasons[metric_id] = reason
    if reason not in ctx.warnings:
        ctx.warnings.append(f"{metric_id}: {reason}")


def _multioutput_mode(ctx: RegressionContext) -> str:
    mode = str(ctx.options.get("multioutput", "uniform_average"))
    if mode not in {"uniform_average", "variance_weighted"}:
        raise EvaluationError(
            f"Unsupported regression multioutput aggregation '{mode}'. "
            "Expected 'uniform_average' or 'variance_weighted'."
        )
    return mode


def _calc_mae(ctx: RegressionContext) -> float | None:
    return float(
        _sklearn_metrics().mean_absolute_error(
            ctx.y_true, ctx.y_pred, multioutput=_multioutput_mode(ctx)
        )
    )


def _calc_mse(ctx: RegressionContext) -> float | None:
    return float(
        _sklearn_metrics().mean_squared_error(
            ctx.y_true, ctx.y_pred, multioutput=_multioutput_mode(ctx)
        )
    )


def _calc_rmse(ctx: RegressionContext) -> float | None:
    mse = _calc_mse(ctx)
    return None if mse is None else float(np.sqrt(mse))


def _calc_r2(ctx: RegressionContext) -> float | None:
    if ctx.y_true.shape[0] < 2:
        _record_undefined(ctx, "r2", "R-squared requires at least 2 samples.")
        return None
    val = float(
        _sklearn_metrics().r2_score(
            ctx.y_true, ctx.y_pred, multioutput=_multioutput_mode(ctx)
        )
    )
    if not np.isfinite(val):
        _record_undefined(ctx, "r2", "R-squared is non-finite for constant targets.")
        return None
    return val


def _calc_explained_variance(ctx: RegressionContext) -> float | None:
    if ctx.y_true.shape[0] < 2:
        _record_undefined(
            ctx, "explained_variance", "Explained variance requires at least 2 samples."
        )
        return None
    val = float(
        _sklearn_metrics().explained_variance_score(
            ctx.y_true, ctx.y_pred, multioutput=_multioutput_mode(ctx)
        )
    )
    if not np.isfinite(val):
        _record_undefined(ctx, "explained_variance", "Explained variance is non-finite.")
        return None
    return val


def _calc_medae(ctx: RegressionContext) -> float | None:
    return float(
        _sklearn_metrics().median_absolute_error(
            ctx.y_true, ctx.y_pred, multioutput=_multioutput_mode(ctx)
        )
    )


def _calc_max_error(ctx: RegressionContext) -> float | None:
    if ctx.y_true.ndim > 1 and ctx.y_true.shape[1] > 1:
        _record_undefined(ctx, "max_error", "max_error supports single-output regression only.")
        return None
    return float(_sklearn_metrics().max_error(ctx.y_true.ravel(), ctx.y_pred.ravel()))


def _calc_mape(ctx: RegressionContext) -> float | None:
    y_true = ctx.y_true.astype(float, copy=False)
    y_pred = ctx.y_pred.astype(float, copy=False)
    zero_mask = y_true == 0.0
    if np.any(zero_mask):
        policy = str(ctx.options.get("mape_zero_policy", "undefined"))
        if policy == "ignore_zeros":
            nonzero = ~zero_mask
            if not np.any(nonzero):
                _record_undefined(ctx, "mape", "All ground-truth targets are zero.")
                return None
            ctx.warnings.append(
                f"mape: Excluded {int(zero_mask.sum())} zero-target entry(s) under "
                "mape_zero_policy='ignore_zeros'."
            )
            return float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])))
        _record_undefined(
            ctx,
            "mape",
            "MAPE is mathematically undefined when y_true contains zero values.",
        )
        return None
    return float(np.mean(np.abs((y_true - y_pred) / y_true)))


def _calc_smape(ctx: RegressionContext) -> float | None:
    y_true = ctx.y_true.astype(float, copy=False)
    y_pred = ctx.y_pred.astype(float, copy=False)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    if np.any(denom == 0.0):
        _record_undefined(
            ctx,
            "smape",
            "sMAPE is undefined where both y_true and y_pred equal zero.",
        )
        return None
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def _calc_msle(ctx: RegressionContext) -> float | None:
    if np.any(ctx.y_true < 0.0) or np.any(ctx.y_pred < 0.0):
        _record_undefined(
            ctx,
            "msle",
            "Mean Squared Logarithmic Error is undefined for negative targets or predictions.",
        )
        return None
    return float(
        _sklearn_metrics().mean_squared_log_error(
            ctx.y_true, ctx.y_pred, multioutput=_multioutput_mode(ctx)
        )
    )


def _calc_mase(ctx: RegressionContext) -> float | None:
    y_train_raw = ctx.options.get("y_train")
    if y_train_raw is None:
        _record_undefined(
            ctx,
            "mase",
            "MASE requires reference training targets supplied in evaluation_options['y_train'].",
        )
        return None
    y_train = np.asarray(y_train_raw, dtype=float)
    if y_train.shape[0] < 2 or not np.isfinite(y_train).all():
        _record_undefined(
            ctx,
            "mase",
            "MASE requires finite reference training targets with at least 2 samples.",
        )
        return None
    seasonality = int(ctx.options.get("mase_seasonality", 1))
    if seasonality < 1 or seasonality >= y_train.shape[0]:
        _record_undefined(
            ctx,
            "mase",
            f"MASE seasonality ({seasonality}) must satisfy 1 <= seasonality < len(y_train).",
        )
        return None
    naive_scale = float(np.mean(np.abs(y_train[seasonality:] - y_train[:-seasonality])))
    if naive_scale == 0.0:
        _record_undefined(
            ctx,
            "mase",
            "MASE denominator is zero (naive seasonal differences on y_train are all zero).",
        )
        return None
    mae = float(np.mean(np.abs(ctx.y_true.astype(float) - ctx.y_pred.astype(float))))
    return float(mae / naive_scale)


def _calc_forecast_bias(ctx: RegressionContext) -> float | None:
    y_t = ctx.y_true.astype(float, copy=False)
    y_p = ctx.y_pred.astype(float, copy=False)
    return float(np.mean(y_p - y_t))


_REG = (TaskType.REGRESSION, TaskType.TIME_SERIES_FORECASTING)

BUILTIN_REGRESSION_SPECS: tuple[tuple[MetricDefinition, MetricCalculator], ...] = (
    (
        MetricDefinition(
            metric_id="mae",
            display_name="Mean Absolute Error",
            description="Mean of absolute prediction errors.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_mae,
    ),
    (
        MetricDefinition(
            metric_id="mse",
            display_name="Mean Squared Error",
            description="Mean of squared prediction errors.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_mse,
    ),
    (
        MetricDefinition(
            metric_id="rmse",
            display_name="Root Mean Squared Error",
            description="Square root of Mean Squared Error.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_rmse,
    ),
    (
        MetricDefinition(
            metric_id="r2",
            display_name="R-squared",
            description="Coefficient of determination.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_r2,
    ),
    (
        MetricDefinition(
            metric_id="explained_variance",
            display_name="Explained Variance",
            description="Proportion of target variance explained by predictions.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_explained_variance,
    ),
    (
        MetricDefinition(
            metric_id="medae",
            display_name="Median Absolute Error",
            description="Median of absolute prediction errors.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_medae,
    ),
    (
        MetricDefinition(
            metric_id="max_error",
            display_name="Max Error",
            description="Maximum residual error (single-output regression).",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_max_error,
    ),
    (
        MetricDefinition(
            metric_id="mape",
            display_name="Mean Absolute Percentage Error",
            description="Mean absolute percentage error relative to non-zero ground-truth targets.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_mape,
    ),
    (
        MetricDefinition(
            metric_id="smape",
            display_name="Symmetric MAPE",
            description="Symmetric mean absolute percentage error.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_smape,
    ),
    (
        MetricDefinition(
            metric_id="msle",
            display_name="Mean Squared Logarithmic Error",
            description="MSE on log1p-transformed non-negative targets and predictions.",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_msle,
    ),
    (
        MetricDefinition(
            metric_id="mase",
            display_name="Mean Absolute Scaled Error",
            description=(
                "MAE scaled by in-sample naive seasonal error from evaluation_options['y_train']."
            ),
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
            optional_inputs=("y_train",),
        ),
        _calc_mase,
    ),
    (
        MetricDefinition(
            metric_id="forecast_bias",
            display_name="Forecast Bias",
            description="Mean signed forecast error mean(y_pred - y_true).",
            supported_tasks=_REG,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_forecast_bias,
    ),
)


__all__ = [
    "BUILTIN_REGRESSION_SPECS",
    "RegressionContext",
]
