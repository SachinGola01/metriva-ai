"""Clustering evaluation metrics (internal and separated optional external path)."""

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
class ClusteringContext:
    """Context passed to internal and external clustering metric calculators."""

    X_features: npt.NDArray[Any] | None
    labels_pred: npt.NDArray[Any]
    labels_true: npt.NDArray[Any] | None
    options: dict[str, Any]
    warnings: list[str]
    undefined_reasons: dict[str, str]


def _sklearn_metrics() -> Any:
    return importlib.import_module("sklearn.metrics")


def validate_internal_clustering_inputs(
    ctx: ClusteringContext,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Validate sample counts, cluster cardinality, and numeric feature array."""
    if ctx.X_features is None or ctx.X_features.ndim != 2:
        raise EvaluationError(
            "Internal clustering metrics require a 2D numeric feature matrix X_test."
        )
    if not np.issubdtype(ctx.X_features.dtype, np.number):
        raise EvaluationError(
            "Internal clustering metrics require numeric features in X_test."
        )
    n_samples = ctx.labels_pred.shape[0]
    n_clusters = len(np.unique(ctx.labels_pred))
    if n_samples < 3:
        raise EvaluationError(
            f"Internal clustering metrics require at least 3 samples, got {n_samples}."
        )
    if n_clusters < 2 or n_clusters >= n_samples:
        raise EvaluationError(
            f"Internal clustering metrics require 2 <= n_clusters < n_samples, "
            f"got n_clusters={n_clusters} for n_samples={n_samples}.",
            context={"n_clusters": n_clusters, "n_samples": n_samples},
        )
    return ctx.X_features, ctx.labels_pred


def _calc_silhouette(ctx: ClusteringContext) -> float | None:
    X_arr, labels = validate_internal_clustering_inputs(ctx)
    metric = str(ctx.options.get("silhouette_distance", "euclidean"))
    return float(_sklearn_metrics().silhouette_score(X_arr, labels, metric=metric))


def _calc_calinski_harabasz(ctx: ClusteringContext) -> float | None:
    X_arr, labels = validate_internal_clustering_inputs(ctx)
    return float(_sklearn_metrics().calinski_harabasz_score(X_arr, labels))


def _calc_davies_bouldin(ctx: ClusteringContext) -> float | None:
    X_arr, labels = validate_internal_clustering_inputs(ctx)
    return float(_sklearn_metrics().davies_bouldin_score(X_arr, labels))


def _make_external_scorer(fn_name: str, metric_id: str) -> MetricCalculator:
    def _score(ctx: ClusteringContext) -> float | None:
        if ctx.labels_true is None:
            reason = (
                f"External clustering metric '{metric_id}' requires optional ground-truth "
                "labels (y_test)."
            )
            ctx.undefined_reasons[metric_id] = reason
            if reason not in ctx.warnings:
                ctx.warnings.append(f"{metric_id}: {reason}")
            return None
        fn = getattr(_sklearn_metrics(), fn_name)
        return float(fn(ctx.labels_true, ctx.labels_pred))

    return _score


_CLUST = (TaskType.CLUSTERING,)

BUILTIN_CLUSTERING_SPECS: tuple[tuple[MetricDefinition, MetricCalculator], ...] = (
    (
        MetricDefinition(
            metric_id="silhouette",
            display_name="Silhouette Score",
            description="Mean silhouette coefficient across samples (internal clustering quality).",
            supported_tasks=_CLUST,
            required_prediction_type=PredictionType.FEATURES_AND_CLUSTERS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_silhouette,
    ),
    (
        MetricDefinition(
            metric_id="calinski_harabasz",
            display_name="Calinski-Harabasz Index",
            description="Variance ratio criterion between/within cluster dispersion.",
            supported_tasks=_CLUST,
            required_prediction_type=PredictionType.FEATURES_AND_CLUSTERS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
        ),
        _calc_calinski_harabasz,
    ),
    (
        MetricDefinition(
            metric_id="davies_bouldin",
            display_name="Davies-Bouldin Index",
            description="Average similarity measure of each cluster with its most similar cluster.",
            supported_tasks=_CLUST,
            required_prediction_type=PredictionType.FEATURES_AND_CLUSTERS,
            optimization_direction=OptimizationDirection.MINIMIZE,
        ),
        _calc_davies_bouldin,
    ),
    (
        MetricDefinition(
            metric_id="adjusted_rand",
            display_name="Adjusted Rand Index",
            description="External cluster-to-ground-truth similarity adjusted for chance.",
            supported_tasks=_CLUST,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
            optional_inputs=("y_test",),
        ),
        _make_external_scorer("adjusted_rand_score", "adjusted_rand"),
    ),
    (
        MetricDefinition(
            metric_id="normalized_mutual_info",
            display_name="Normalized Mutual Information",
            description="External normalized mutual information between clusters and ground truth.",
            supported_tasks=_CLUST,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
            optional_inputs=("y_test",),
        ),
        _make_external_scorer("normalized_mutual_info_score", "normalized_mutual_info"),
    ),
    (
        MetricDefinition(
            metric_id="homogeneity",
            display_name="Homogeneity",
            description="External homogeneity score of cluster assignments.",
            supported_tasks=_CLUST,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
            optional_inputs=("y_test",),
        ),
        _make_external_scorer("homogeneity_score", "homogeneity"),
    ),
    (
        MetricDefinition(
            metric_id="completeness",
            display_name="Completeness",
            description="External completeness score of cluster assignments.",
            supported_tasks=_CLUST,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
            optional_inputs=("y_test",),
        ),
        _make_external_scorer("completeness_score", "completeness"),
    ),
    (
        MetricDefinition(
            metric_id="v_measure",
            display_name="V-Measure",
            description="Harmonic mean of homogeneity and completeness.",
            supported_tasks=_CLUST,
            required_prediction_type=PredictionType.PREDICTIONS,
            optimization_direction=OptimizationDirection.MAXIMIZE,
            optional_inputs=("y_test",),
        ),
        _make_external_scorer("v_measure_score", "v_measure"),
    ),
)


__all__ = [
    "BUILTIN_CLUSTERING_SPECS",
    "ClusteringContext",
    "validate_internal_clustering_inputs",
]
