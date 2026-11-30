"""Unit tests for DriftDetectionEngine covering data, prediction, concept drift & stats."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from metriva.core.enums import TaskType
from metriva.core.models import EvaluationConfig
from metriva.drift import (
    DriftConfig,
    DriftDetectionEngine,
    DriftDetectionError,
    DriftThresholds,
    MultipleComparisonMethod,
)
from metriva.drift.stats import adjust_p_values, compute_js_divergence


@pytest.mark.unit
def test_identical_distributions_zero_drift() -> None:
    """Identical datasets must yield PSI=0, JSD=0, p=1.0, and zero drift alerts."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "num": rng.normal(10.0, 2.0, size=100),
            "cat": rng.choice(["A", "B", "C"], size=100),
        }
    )
    res = DriftDetectionEngine().detect(df, df.copy(deep=True))
    assert res.data_drift.dataset_drifted is False
    assert res.data_drift.drifted_feature_count == 0
    assert res.score.drift_severity_score == pytest.approx(0.0, abs=1e-9)
    assert res.score.stability_score == pytest.approx(100.0, abs=1e-9)
    for feat in res.data_drift.feature_results:
        assert feat.psi == pytest.approx(0.0, abs=1e-9)
        assert feat.js_divergence == pytest.approx(0.0, abs=1e-9)
        assert feat.drifted is False


@pytest.mark.unit
def test_numerical_categorical_and_missing_value_drift() -> None:
    """Shifted numeric means, category proportions, and missingness spikes trigger drift."""
    rng = np.random.default_rng(101)
    n = 200
    ref = pd.DataFrame(
        {
            "age": rng.normal(35.0, 5.0, size=n),
            "stable": rng.normal(0.0, 1.0, size=n),
            "region": np.array(["NA"] * 140 + ["EU"] * 60),
        }
    )
    cur_age = rng.normal(52.0, 5.0, size=n).astype(float)
    cur_age[:70] = np.nan  # 35% missingness spike
    cur = pd.DataFrame(
        {
            "age": cur_age,
            "stable": rng.normal(0.0, 1.0, size=n),
            "region": np.array(["NA"] * 30 + ["EU"] * 170),
        }
    )

    res = DriftDetectionEngine().detect(ref, cur)
    assert res.data_drift.dataset_drifted is True
    assert "age" in res.data_drift.drifted_features
    assert "region" in res.data_drift.drifted_features
    assert "age" in res.data_drift.missing_rate_drifted_features

    age_feat = next(f for f in res.data_drift.feature_results if f.feature == "age")
    assert age_feat.missing_rate_delta == pytest.approx(0.35, abs=1e-6)
    assert age_feat.psi is not None and age_feat.psi > 0.25
    assert age_feat.ks_statistic is not None and age_feat.ks_statistic > 0.50

    region_feat = next(f for f in res.data_drift.feature_results if f.feature == "region")
    assert region_feat.chi2_statistic is not None and region_feat.chi2_statistic > 50.0
    assert region_feat.adjusted_p_value is not None and region_feat.adjusted_p_value < 0.01


@pytest.mark.unit
def test_prediction_and_concept_drift_with_labeled_outcomes() -> None:
    """Verify prediction shift and labeled concept drift metric degradation."""
    rng = np.random.default_rng(55)
    n = 150
    X_ref = pd.DataFrame({"x1": rng.normal(0.0, 1.0, size=n), "x2": rng.normal(0.0, 1.0, size=n)})
    y_ref = (X_ref["x1"] > 0.0).astype(int).to_numpy()
    clf = LogisticRegression(random_state=55).fit(X_ref, y_ref)

    # Current data shifts both covariates AND inverts the label rule (concept drift!)
    X_cur = pd.DataFrame({"x1": rng.normal(2.5, 1.0, size=n), "x2": rng.normal(0.0, 1.0, size=n)})
    y_cur = (X_cur["x1"] < 2.0).astype(int).to_numpy()

    eval_cfg = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="accuracy",
    )
    res = DriftDetectionEngine().detect(
        X_ref,
        X_cur,
        model=clf,
        y_reference=y_ref,
        y_current=y_cur,
        evaluation_config=eval_cfg,
    )
    assert res.prediction_drift.available is True
    assert res.prediction_drift.drifted is True
    assert res.prediction_drift.probability_drift_psi is not None

    assert res.concept_drift.available is True
    assert res.concept_drift.concept_drift_suspected is True
    assert res.concept_drift.reference_metric is not None
    assert res.concept_drift.current_metric is not None
    assert res.concept_drift.reference_metric > res.concept_drift.current_metric
    assert (res.concept_drift.relative_degradation_pct or 0.0) > 0.25
    assert any(f.category == "concept_drift" for f in res.findings)


@pytest.mark.unit
def test_multiple_comparison_math_small_samples_empty_and_errors() -> None:
    """Verify BH/Bonferroni math, JSD bounds, small-sample warnings, empty frames, and errors."""
    raw = [0.01, 0.04, 0.20, None]
    bonf = adjust_p_values(raw, MultipleComparisonMethod.BONFERRONI)
    bh = adjust_p_values(raw, MultipleComparisonMethod.BENJAMINI_HOCHBERG)
    assert bonf == [pytest.approx(0.03), pytest.approx(0.12), pytest.approx(0.60), None]
    # BH: ranks 1,2,3 -> [0.01*3/1=0.03, 0.04*3/2=0.06, 0.20*3/3=0.20]
    assert bh == [pytest.approx(0.03), pytest.approx(0.06), pytest.approx(0.20), None]

    jsd_diff = compute_js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0]), eps=1e-12)
    assert jsd_diff == pytest.approx(1.0, abs=1e-5)

    # Small sample warning
    small_ref = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    small_cur = pd.DataFrame({"a": [10.0, 11.0, 12.0, 13.0, 14.0]})
    small_res = DriftDetectionEngine().detect(
        small_ref,
        small_cur,
        config=DriftConfig(min_sample_size=30, thresholds=DriftThresholds(significance_level=0.05)),
    )
    assert small_res.data_drift.feature_results[0].small_sample_warning is True
    assert any("Small sample size" in w for w in small_res.warnings)

    # Empty dataset returns valid JSON-safe critical report instead of crashing
    empty_df = pd.DataFrame({"a": pd.Series([], dtype=float)})
    empty_res = DriftDetectionEngine().detect(empty_df, small_cur)
    assert empty_res.data_drift.tested_feature_count == 0
    assert empty_res.findings[0].category == "empty_dataset"
    restored = empty_res.model_validate_json(empty_res.model_dump_json())
    assert restored.drift_id == empty_res.drift_id

    # Mismatched schemas raise DriftDetectionError
    with pytest.raises(DriftDetectionError):
        DriftDetectionEngine().detect(
            pd.DataFrame({"a": [1.0, 2.0]}),
            pd.DataFrame({"b": [1.0, 2.0]}),
        )
