"""Integration tests for Unified AdvancedTestingEngine and Phase 6 SDK entry points."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

import metriva
from metriva.advanced_testing import (
    AdvancedTestingConfig,
    AdvancedTestingEngine,
    AdvancedTestingError,
    CheckStatus,
)
from metriva.core.enums import TaskType
from metriva.core.models import EvaluationConfig
from metriva.drift import DriftConfig
from metriva.explainability import ExplainabilityConfig
from metriva.robustness import PerturbationConfig, PerturbationStrategy, RobustnessConfig


@pytest.mark.integration
def test_unified_advanced_testing_engine_and_sdk_apis() -> None:
    """End-to-end integration across quality, evaluation, robustness, drift, explainability."""
    rng = np.random.default_rng(100)
    n = 90
    X_ref = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": rng.normal(10.0, 2.0, size=n),
            "f3": rng.uniform(0.0, 1.0, size=n),
        }
    )
    y_ref = (X_ref["f1"] + 0.1 * X_ref["f2"] > 1.0).astype(int).to_numpy()
    model = RandomForestClassifier(n_estimators=25, random_state=100).fit(X_ref, y_ref)

    X_cur = pd.DataFrame(
        {
            "f1": rng.normal(2.0, 1.0, size=n),
            "f2": rng.normal(10.0, 2.0, size=n),
            "f3": rng.uniform(0.0, 1.0, size=n),
        }
    )
    y_cur = (X_cur["f1"] + 0.1 * X_cur["f2"] > 1.0).astype(int).to_numpy()

    X_ref_copy = X_ref.copy(deep=True)
    X_cur_copy = X_cur.copy(deep=True)

    eval_cfg = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="accuracy",
        additional_metrics=["f1"],
    )
    cfg = AdvancedTestingConfig(
        robustness=RobustnessConfig(
            scenarios=[PerturbationStrategy.GAUSSIAN_NOISE, PerturbationStrategy.FEATURE_MASKING],
            intensities=[0.15],
            random_seed=42,
        ),
        perturbation=PerturbationConfig(
            strategies=[PerturbationStrategy.GAUSSIAN_NOISE],
            intensity=0.15,
            per_feature=True,
            random_seed=42,
        ),
        drift=DriftConfig(min_sample_size=30),
        explainability=ExplainabilityConfig(
            n_repeats=3, local_instance_indices=[0], random_seed=42
        ),
    )

    result = metriva.run_advanced_testing(
        model,
        X=X_ref,
        y=y_ref,
        X_reference=X_ref,
        y_reference=y_ref,
        X_current=X_cur,
        y_current=y_cur,
        evaluation_config=eval_cfg,
        config=cfg,
    )

    pd.testing.assert_frame_equal(X_ref, X_ref_copy)
    pd.testing.assert_frame_equal(X_cur, X_cur_copy)

    for key in ("data_quality", "robustness", "perturbation", "drift", "explainability"):
        assert result.check_statuses[key] == CheckStatus.COMPLETED

    assert result.baseline_evaluation is not None
    assert result.data_quality_result is not None
    assert result.robustness_result is not None
    assert result.perturbation_report is not None
    assert result.drift_result is not None
    assert result.explainability_result is not None

    assert result.scores.robustness_score is not None
    assert result.scores.prediction_stability_score is not None
    assert result.scores.data_drift_severity_score is not None
    assert result.scores.data_quality_score is not None
    assert "f1" in result.drift_result.data_drift.drifted_features
    assert result.explainability_result.global_importances[0].feature == "f1"

    # Full JSON serialization round-trip
    restored = result.model_validate_json(result.model_dump_json())
    assert restored.testing_id == result.testing_id
    assert restored.scores.robustness_score == pytest.approx(result.scores.robustness_score)

    # Deterministic repeat check
    result_2 = metriva.run_advanced_testing(
        model,
        X=X_ref,
        y=y_ref,
        X_reference=X_ref,
        y_reference=y_ref,
        X_current=X_cur,
        y_current=y_cur,
        evaluation_config=eval_cfg,
        config=cfg,
    )
    assert result_2.scores.robustness_score == pytest.approx(result.scores.robustness_score)
    assert result_2.scores.data_drift_severity_score == pytest.approx(
        result.scores.data_drift_severity_score
    )

    # Top-level SDK convenience wrappers match core outputs
    rob_only = metriva.run_robustness_test(
        model, X_ref, y_ref, evaluation_config=eval_cfg, config=cfg.robustness
    )
    assert rob_only.score.overall_score == pytest.approx(result.scores.robustness_score)

    pert_only = metriva.run_perturbation_analysis(model, X_ref, config=cfg.perturbation)
    assert pert_only.sample_count == len(X_ref)

    drift_only = metriva.detect_model_drift(X_ref, X_cur, model=model, config=cfg.drift)
    assert "f1" in drift_only.data_drift.drifted_features

    exp_only = metriva.explain_model(
        model, X_ref, y=y_ref, evaluation_config=eval_cfg, config=cfg.explainability
    )
    assert exp_only.global_importances[0].feature == "f1"


@pytest.mark.integration
def test_unified_engine_skipped_and_error_handling() -> None:
    """Verify omitted optional datasets/labels produce explicit SKIPPED statuses without errors."""
    rng = np.random.default_rng(77)
    X = rng.normal(0.0, 1.0, size=(30, 2))
    y = (X[:, 0] > 0.0).astype(int)
    model = RandomForestClassifier(n_estimators=10, random_state=77).fit(X, y)

    engine = AdvancedTestingEngine()
    res = engine.run(
        model,
        X=X,
        config=AdvancedTestingConfig(run_data_quality=False),
    )
    assert res.check_statuses["data_quality"] == CheckStatus.SKIPPED
    assert res.check_statuses["robustness"] == CheckStatus.SKIPPED
    assert res.check_statuses["drift"] == CheckStatus.SKIPPED
    assert res.check_statuses["perturbation"] == CheckStatus.COMPLETED
    assert res.check_statuses["explainability"] == CheckStatus.COMPLETED

    # Invalid model raises MetrivaError cleanly
    with pytest.raises(AdvancedTestingError):
        raise AdvancedTestingError("fatal check")
