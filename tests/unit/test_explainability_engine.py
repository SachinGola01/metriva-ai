"""Unit tests for ExplainabilityEngine across global, local, and capability-limited models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from metriva.adapters.custom import CustomModelAdapter
from metriva.core.enums import TaskType
from metriva.core.models import EvaluationConfig
from metriva.explainability import (
    ExplainabilityConfig,
    ExplainabilityEngine,
    ExplainabilityMethod,
    ExplanationOrigin,
)


class _OpaqueStepClassifier:
    """Custom predict-only model lacking native feature_importances_ or predict_proba."""

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = weights

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return (arr @ self.weights > 0.0).astype(int)


@pytest.mark.unit
def test_permutation_and_native_importance_and_reproducibility() -> None:
    """True predictive signal feature must rank #1 in both permutation and native importance."""
    rng = np.random.default_rng(33)
    n = 120
    x_signal = rng.normal(0.0, 2.0, size=n)
    x_noise = rng.normal(0.0, 1.0, size=n)
    X_df = pd.DataFrame({"signal_feat": x_signal, "noise_feat": x_noise})
    y = 5.0 * x_signal + 0.1 * rng.normal(size=n)

    reg = LinearRegression().fit(X_df, y)
    eval_cfg = EvaluationConfig(task_type=TaskType.REGRESSION, primary_metric="r2")
    cfg = ExplainabilityConfig(n_repeats=5, local_instance_indices=[0, 1], random_seed=19)

    X_orig = X_df.copy(deep=True)
    engine = ExplainabilityEngine()
    res1 = engine.explain(reg, X_df, y=y, evaluation_config=eval_cfg, config=cfg)
    res2 = engine.explain(reg, X_df, y=y, evaluation_config=eval_cfg, config=cfg)

    pd.testing.assert_frame_equal(X_df, X_orig)
    assert res1.feature_names == ["signal_feat", "noise_feat"]
    assert res1.global_importances[0].feature == "signal_feat"
    assert res1.global_importances[0].origin == ExplanationOrigin.MODEL_AGNOSTIC
    assert res1.global_importances[0].importance > res1.global_importances[1].importance

    assert res1.native_importances[0].feature == "signal_feat"
    assert res1.native_importances[0].origin == ExplanationOrigin.MODEL_SPECIFIC

    # Local explanation verification: signal_feat drives deviation from baseline
    assert len(res1.local_explanations) == 2
    local0 = res1.local_explanations[0]
    assert local0.origin == ExplanationOrigin.APPROXIMATE
    assert local0.contributions[0].feature == "signal_feat"

    # Reproducibility across runs
    assert res1.global_importances[0].importance == pytest.approx(
        res2.global_importances[0].importance
    )


@pytest.mark.unit
def test_opaque_model_unsupported_capabilities_and_optional_shap_absent() -> None:
    """Opaque custom models and missing optional SHAP fall back cleanly with clear status."""
    rng = np.random.default_rng(44)
    X = rng.normal(0.0, 1.0, size=(60, 3))
    weights = np.array([3.0, 0.0, 0.0])
    opaque_model = _OpaqueStepClassifier(weights)
    adapter = CustomModelAdapter(opaque_model)

    cfg = ExplainabilityConfig(
        n_repeats=4,
        local_instance_indices=[0],
        random_seed=44,
        use_shap_if_available=True,
    )
    res = ExplainabilityEngine().explain(
        adapter,
        X,
        feature_names=["driver", "idle_a", "idle_b"],
        config=cfg,
    )

    assert res.feature_names == ["driver", "idle_a", "idle_b"]
    assert res.capability_report.native_feature_importance_supported is False
    assert (
        ExplainabilityMethod.MODEL_NATIVE_ATTRIBUTES.value
        in res.capability_report.unsupported_methods
    )
    assert res.global_importances[0].feature == "driver"
    assert res.global_importances[0].importance > 0.0
    if not res.capability_report.shap_available:
        assert ExplainabilityMethod.SHAP.value in res.capability_report.unsupported_methods
        assert any("shap" in w.lower() for w in res.warnings)

    # Without y, permutation_importance is marked unsupported with clear fallback note
    assert (
        ExplainabilityMethod.PERMUTATION_IMPORTANCE.value
        in res.capability_report.unsupported_methods
    )

    # JSON roundtrip validation
    restored = res.model_validate_json(res.model_dump_json())
    assert restored.explanation_id == res.explanation_id


@pytest.mark.unit
def test_explainability_classifier_probabilities_local_sum_direction() -> None:
    """Local probability occlusion highlights positive directional contribution of key driver."""
    rng = np.random.default_rng(91)
    X = rng.normal(0.0, 1.0, size=(80, 2))
    y = (2.5 * X[:, 0] > 0.2).astype(int)
    clf = LogisticRegression(random_state=91).fit(X, y)

    # Pick an extreme positive sample for idx 0
    X_test = np.array([[4.0, 0.0], [-4.0, 0.0], [0.5, 0.1]])
    res = ExplainabilityEngine().explain(
        clf,
        X_test,
        feature_names=["strong", "weak"],
        config=ExplainabilityConfig(n_repeats=3, local_instance_indices=[0, 1]),
    )
    assert res.local_explanations[0].contributions[0].feature == "strong"
    assert res.local_explanations[0].contributions[0].contribution > 0.0
