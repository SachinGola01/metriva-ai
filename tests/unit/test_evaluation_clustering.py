"""Unit tests for internal and external clustering evaluation metrics."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import EvaluationConfig, ModelMetadata
from metriva.evaluation import EvaluationEngine, EvaluationError


class _ClusteringAdapter(BaseModelAdapter):
    framework: ClassVar[FrameworkType] = FrameworkType.CUSTOM
    adapter_name: ClassVar[str] = "clustering_test_adapter"

    def __init__(self, labels: np.ndarray) -> None:
        super().__init__(model=object())
        self._labels = labels

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        return True

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(predict=True, metadata_inspection=True)

    def inspect_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_name="cluster_model",
            framework=self.framework,
            task_type=TaskType.CLUSTERING,
        )

    def predict(self, inputs: Any) -> Any:
        return self._labels[: len(inputs)]


@pytest.mark.unit
def test_clustering_internal_metrics_without_y_test() -> None:
    """Verify internal clustering metrics work cleanly with y_test=None."""
    X = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [0.2, 0.0],
            [10.0, 10.0],
            [10.1, 10.2],
            [10.2, 10.0],
        ]
    )
    labels = np.array([0, 0, 0, 1, 1, 1])
    adapter = _ClusteringAdapter(labels)
    config = EvaluationConfig(
        task_type=TaskType.CLUSTERING,
        primary_metric="silhouette",
        additional_metrics=["calinski_harabasz", "davies_bouldin", "adjusted_rand"],
    )

    result = EvaluationEngine().evaluate(adapter=adapter, X_test=X, y_test=None, config=config)
    assert result.metrics["silhouette"] is not None
    assert result.metrics["silhouette"] > 0.9
    assert result.metrics["calinski_harabasz"] is not None
    assert result.metrics["calinski_harabasz"] > 100.0
    assert result.metrics["davies_bouldin"] is not None
    assert result.metrics["davies_bouldin"] < 0.2
    # External metric without y_test is explicitly undefined.
    assert result.metrics["adjusted_rand"] is None
    assert "adjusted_rand" in result.undefined_metrics


@pytest.mark.unit
def test_clustering_external_metrics_when_y_test_provided() -> None:
    """Verify external clustering metrics run separately when optional y_test is given."""
    X = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0], [5.1, 5.1]])
    pred_labels = np.array([1, 1, 0, 0])
    true_labels = np.array([0, 0, 1, 1])
    adapter = _ClusteringAdapter(pred_labels)
    config = EvaluationConfig(
        task_type=TaskType.CLUSTERING,
        primary_metric="adjusted_rand",
        additional_metrics=["normalized_mutual_info", "v_measure"],
    )
    result = EvaluationEngine().evaluate(
        adapter=adapter, X_test=X, y_test=true_labels, config=config
    )
    assert result.metrics["adjusted_rand"] == pytest.approx(1.0)
    assert result.metrics["normalized_mutual_info"] == pytest.approx(1.0)
    assert result.metrics["v_measure"] == pytest.approx(1.0)


@pytest.mark.unit
def test_clustering_invalid_cluster_counts_and_insufficient_samples() -> None:
    """Verify invalid cluster counts or < 3 samples raise actionable EvaluationErrors."""
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    single_cluster = _ClusteringAdapter(np.array([0, 0, 0, 0]))
    config = EvaluationConfig(task_type=TaskType.CLUSTERING, primary_metric="silhouette")
    with pytest.raises(EvaluationError):
        EvaluationEngine().evaluate(adapter=single_cluster, X_test=X, config=config)

    all_singletons = _ClusteringAdapter(np.array([0, 1, 2, 3]))
    with pytest.raises(EvaluationError):
        EvaluationEngine().evaluate(adapter=all_singletons, X_test=X, config=config)

    too_few = np.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(EvaluationError):
        EvaluationEngine().evaluate(
            adapter=_ClusteringAdapter(np.array([0, 1])), X_test=too_few, config=config
        )
