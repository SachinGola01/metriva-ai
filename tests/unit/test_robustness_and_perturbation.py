"""Unit tests for RobustnessEngine and PerturbationAnalyzer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as PydanticValidationError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from metriva.core.enums import TaskType
from metriva.core.models import EvaluationConfig
from metriva.robustness import (
    PerturbationAnalyzer,
    PerturbationConfig,
    PerturbationError,
    PerturbationStrategy,
    RobustnessConfig,
    RobustnessEngine,
)


@pytest.mark.unit
def test_robustness_stable_vs_sensitive_model_and_intensities() -> None:
    """Stable regularized/wide-margin model must outscore a sensitive steep-boundary model."""
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(80, 2))
    y_stable = (X[:, 0] > 0.0).astype(int)
    # High-frequency threshold sensitive to tiny variations in feature 0
    y_sensitive = (np.sin(X[:, 0] * 12.0) > 0.0).astype(int)

    from sklearn.tree import DecisionTreeClassifier

    stable_clf = LogisticRegression(C=0.05, random_state=7).fit(X, y_stable)
    sensitive_clf = DecisionTreeClassifier(max_depth=None, random_state=7).fit(X, y_sensitive)

    eval_cfg = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="accuracy",
    )
    low_cfg = RobustnessConfig(
        scenarios=[PerturbationStrategy.GAUSSIAN_NOISE, PerturbationStrategy.SMALL_VARIATION],
        intensities=[0.05],
        random_seed=42,
    )
    high_cfg = RobustnessConfig(
        scenarios=[PerturbationStrategy.GAUSSIAN_NOISE, PerturbationStrategy.SMALL_VARIATION],
        intensities=[0.80],
        random_seed=42,
    )

    X_orig = X.copy()
    engine = RobustnessEngine()
    res_stable = engine.test(stable_clf, X, y_stable, evaluation_config=eval_cfg, config=high_cfg)
    res_sens_low = engine.test(
        sensitive_clf, X, y_sensitive, evaluation_config=eval_cfg, config=low_cfg
    )
    res_sens_high = engine.test(
        sensitive_clf, X, y_sensitive, evaluation_config=eval_cfg, config=high_cfg
    )

    # Caller data must remain bit-for-bit untouched
    assert np.array_equal(X, X_orig)
    assert res_stable.score.overall_score > res_sens_high.score.overall_score
    assert res_sens_high.scenarios[0].label_flip_rate is not None
    assert res_sens_low.scenarios[0].label_flip_rate is not None
    assert res_sens_high.scenarios[0].label_flip_rate >= res_sens_low.scenarios[0].label_flip_rate

    # Reproducibility check
    res_repeat = engine.test(stable_clf, X, y_stable, evaluation_config=eval_cfg, config=high_cfg)
    assert res_repeat.score.overall_score == pytest.approx(res_stable.score.overall_score)


@pytest.mark.unit
def test_robustness_mixed_dataframe_categorical_and_missing_values() -> None:
    """Verify mixed numerical/categorical DataFrames, missing-value tolerance, and rejection."""
    rng = np.random.default_rng(12)
    n = 60
    df = pd.DataFrame(
        {
            "income": rng.normal(50.0, 10.0, size=n),
            "segment": rng.choice(["A", "B", "C"], size=n),
        }
    )
    y = ((df["income"] > 50.0) | (df["segment"] == "A")).astype(int).to_numpy()

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                ["income"],
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                ["segment"],
            ),
        ]
    )
    tolerant_pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(random_state=12))]).fit(
        df, y
    )

    # Also fit a non-tolerant numeric-only estimator to verify MISSING_VALUE rejection handling
    non_tolerant = LogisticRegression(random_state=12).fit(df[["income"]].to_numpy(), y)

    eval_cfg = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="accuracy",
    )
    cfg = RobustnessConfig(
        scenarios=[
            PerturbationStrategy.GAUSSIAN_NOISE,
            PerturbationStrategy.CATEGORICAL_SWAP,
            PerturbationStrategy.MISSING_VALUE,
            PerturbationStrategy.FEATURE_MASKING,
        ],
        intensities=[0.20],
        random_seed=9,
    )

    df_orig = df.copy(deep=True)
    engine = RobustnessEngine()
    tolerant_res = engine.test(tolerant_pipe, df, y, evaluation_config=eval_cfg, config=cfg)
    pd.testing.assert_frame_equal(df, df_orig)

    applied_strategies = {s.strategy for s in tolerant_res.scenarios if s.applied}
    assert PerturbationStrategy.CATEGORICAL_SWAP in applied_strategies
    assert PerturbationStrategy.MISSING_VALUE in applied_strategies
    assert PerturbationStrategy.FEATURE_MASKING in applied_strategies

    non_tol_cfg = RobustnessConfig(
        scenarios=[PerturbationStrategy.MISSING_VALUE],
        intensities=[0.20],
        random_seed=9,
    )
    non_tol_res = engine.test(
        non_tolerant, df[["income"]].to_numpy(), y, evaluation_config=eval_cfg, config=non_tol_cfg
    )
    assert non_tol_res.scenarios[0].applied is False
    assert "missing_value@0.2" in non_tol_res.skipped_scenarios
    assert any(f.category == "missing_value_tolerance" for f in non_tol_res.findings)


@pytest.mark.unit
def test_perturbation_analyzer_classification_regression_and_validation() -> None:
    """Verify exact numerical deviations for regression, prob shifts, and error handling."""
    rng = np.random.default_rng(21)
    X = rng.normal(0.0, 2.0, size=(50, 2))
    # Pure linear relationship: y = 3 * x0 + 0 * x1
    y_reg = 3.0 * X[:, 0]
    reg = LinearRegression().fit(X, y_reg)

    analyzer = PerturbationAnalyzer()
    reg_cfg = PerturbationConfig(
        strategies=[PerturbationStrategy.SCALING_VARIATION, PerturbationStrategy.FEATURE_MASKING],
        intensity=0.20,
        per_feature=True,
        random_seed=5,
    )
    reg_report = analyzer.analyze(
        reg,
        X,
        task_type=TaskType.REGRESSION,
        feature_names=["important_x0", "unused_x1"],
        config=reg_cfg,
    )
    assert reg_report.feature_sensitivities[0].feature == "important_x0"
    assert reg_report.feature_sensitivities[0].sensitivity_score > 0.1
    # Unused feature has ~0 weight -> sensitivity ~0
    unused_summary = next(
        s for s in reg_report.feature_sensitivities if s.feature == "unused_x1"
    )
    assert unused_summary.sensitivity_score == pytest.approx(0.0, abs=1e-6)

    scale_x0 = next(
        e
        for e in reg_report.experiments
        if e.perturbation_type == PerturbationStrategy.SCALING_VARIATION
        and e.feature_affected == "important_x0"
    )
    expected_mae = float(np.mean(np.abs(0.20 * 3.0 * X[:, 0])))
    assert scale_x0.mean_abs_deviation == pytest.approx(expected_mae, rel=1e-4)

    # Classification probability change verification
    y_cls = (X[:, 0] > 0.0).astype(int)
    clf = LogisticRegression(random_state=21).fit(X, y_cls)
    cls_cfg = PerturbationConfig(
        strategies=[PerturbationStrategy.GAUSSIAN_NOISE],
        intensity=0.50,
        per_feature=False,
        random_seed=5,
    )
    cls_report = analyzer.analyze(
        clf,
        X,
        task_type=TaskType.BINARY_CLASSIFICATION,
        config=cls_cfg,
    )
    exp_cls = cls_report.experiments[0]
    assert exp_cls.applied is True
    assert exp_cls.mean_probability_shift is not None and exp_cls.mean_probability_shift > 0.0
    assert exp_cls.prediction_consistency is not None
    assert exp_cls.label_flip_rate == pytest.approx(1.0 - exp_cls.prediction_consistency)

    # JSON serialization safety
    restored = reg_report.model_validate_json(reg_report.model_dump_json())
    assert restored.analysis_id == reg_report.analysis_id

    # Invalid configs & inputs
    with pytest.raises(PydanticValidationError):
        PerturbationConfig(strategies=[])
    with pytest.raises(PydanticValidationError):
        PerturbationConfig(intensity=-0.5)
    with pytest.raises(PerturbationError):
        analyzer.analyze(clf, X, config=PerturbationConfig(features=["nonexistent"]))
