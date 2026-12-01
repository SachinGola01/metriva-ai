"""Comprehensive tests for the Overfitting & Underfitting Detection Engine & SDK."""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_classification, make_regression
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import metriva
from metriva.adapters import CustomModelAdapter
from metriva.core.enums import AuditStatus, SeverityLevel, TaskType
from metriva.evaluation.metrics import OptimizationDirection
from metriva.generalization import (
    EvidenceStrength,
    GeneralizationConfig,
    GeneralizationDiagnosis,
    GeneralizationError,
    GeneralizationResult,
    LearningCurveConfig,
    MetricGapThresholds,
    compute_metric_gap,
)
from metriva.sdk import MetrivaClient


class _NonClonableSklearnClassifier(BaseEstimator, ClassifierMixin):  # type: ignore[misc]
    """Custom estimator whose __init__ intentionally violates sklearn clone contract."""

    def __init__(self, extra_tag: str = "x") -> None:
        self.tag_stored = extra_tag

    def fit(self, X: Any, y: Any) -> _NonClonableSklearnClassifier:
        _ = X
        self.classes_ = np.unique(np.asarray(y))
        self.majority_ = self.classes_[0]
        return self

    def predict(self, X: Any) -> np.ndarray[Any, Any]:
        n = len(X)
        return np.full(n, self.majority_)


class _MutableAttrCheckClassifier(DecisionTreeClassifier):  # type: ignore[misc]
    pass


def _noisy_nonlinear_classification(seed: int = 42) -> tuple[Any, Any, Any, Any]:
    X, y = make_classification(
        n_samples=320,
        n_features=12,
        n_informative=4,
        n_redundant=2,
        flip_y=0.22,
        class_sep=0.65,
        random_state=seed,
    )
    return train_test_split(X, y, test_size=0.35, stratify=y, random_state=seed)


def _separable_classification(seed: int = 42) -> tuple[Any, Any, Any, Any]:
    X, y = make_classification(
        n_samples=260,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        flip_y=0.01,
        class_sep=2.2,
        random_state=seed,
    )
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)


def _xor_classification(seed: int = 42) -> tuple[Any, Any, Any, Any]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(240, 2))
    y = ((X[:, 0] * X[:, 1]) > 0.0).astype(int)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)


def _quadratic_regression(
    *, noise: float, n_samples: int = 240, seed: int = 42
) -> tuple[Any, Any, Any, Any]:
    rng = np.random.default_rng(seed)
    X, _ = make_regression(
        n_samples=n_samples,
        n_features=5,
        n_informative=2,
        noise=0.0,
        random_state=seed,
    )
    y = 3.0 * (X[:, 0] ** 2) - 2.0 * (X[:, 1] ** 2) + rng.normal(0.0, noise, size=n_samples)
    return train_test_split(X, y, test_size=0.35, random_state=seed)


@pytest.mark.unit
def test_classification_overfitting_underfitting_and_good_generalization() -> None:
    """Verify automatic diagnosis across overfitted, underfitted, and well-generalizing models."""
    X_tr_ov, X_te_ov, y_tr_ov, y_te_ov = _noisy_nonlinear_classification()
    overfit_tree = DecisionTreeClassifier(max_depth=None, min_samples_leaf=1, random_state=42)
    overfit_tree.fit(X_tr_ov, y_tr_ov)

    res_over = metriva.analyze_generalization(
        overfit_tree,
        X_train=X_tr_ov,
        y_train=y_tr_ov,
        X_test=X_te_ov,
        y_test=y_te_ov,
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="accuracy",
        random_seed=42,
    )
    assert res_over.diagnosis == GeneralizationDiagnosis.OVERFITTING
    assert res_over.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}
    assert res_over.training_score is not None and res_over.validation_score is not None
    assert res_over.training_score > res_over.validation_score
    assert res_over.generalization_gap is not None
    assert res_over.generalization_gap.significant_gap is True
    assert any(
        not cause.is_directly_measured and cause.evidence_strength == EvidenceStrength.HIGH
        for cause in res_over.possible_causes
    )
    assert any("regularization" in rec.title.lower() for rec in res_over.recommendations)
    assert res_over.recommendations[0].to_core_recommendation().title != ""

    # Underfitting on XOR pattern with Dummy / linear hyperplane
    X_tr_un, X_te_un, y_tr_un, y_te_un = _xor_classification()
    underfit_model = DummyClassifier(strategy="most_frequent")
    underfit_model.fit(X_tr_un, y_tr_un)
    res_under = metriva.analyze_generalization(
        underfit_model,
        X_train=X_tr_un,
        y_train=y_tr_un,
        X_test=X_te_un,
        y_test=y_te_un,
        primary_metric="accuracy",
        random_seed=42,
    )
    assert res_under.diagnosis == GeneralizationDiagnosis.UNDERFITTING
    assert any("capacity" in rec.title.lower() for rec in res_under.recommendations)

    # Good generalization on separable linear classification
    X_tr_ok, X_te_ok, y_tr_ok, y_te_ok = _separable_classification()
    good_clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    good_clf.fit(X_tr_ok, y_tr_ok)
    res_good = metriva.analyze_generalization(
        good_clf,
        X_train=X_tr_ok,
        y_train=y_tr_ok,
        X_test=X_te_ok,
        y_test=y_te_ok,
        primary_metric="accuracy",
        random_seed=42,
    )
    assert res_good.diagnosis == GeneralizationDiagnosis.GOOD_GENERALIZATION
    assert res_good.severity == SeverityLevel.LOW
    assert res_good.generalization_gap is not None
    assert res_good.generalization_gap.significant_gap is False


@pytest.mark.unit
def test_regression_overfitting_and_underfitting_with_metric_directions() -> None:
    """Verify regression overfitting/underfitting and lower-vs-higher-is-better gap math."""
    # Overfitting: unconstrained tree on noisy nonlinear targets
    X_tr, X_te, y_tr, y_te = _quadratic_regression(noise=2.5, n_samples=220, seed=7)
    ov_reg = DecisionTreeRegressor(max_depth=None, min_samples_leaf=1, random_state=7)
    ov_reg.fit(X_tr, y_tr)

    res_ov = metriva.analyze_generalization(
        ov_reg,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        task_type=TaskType.REGRESSION,
        primary_metric="rmse",
        random_seed=7,
    )
    assert res_ov.diagnosis == GeneralizationDiagnosis.OVERFITTING
    assert res_ov.generalization_gap is not None
    assert res_ov.generalization_gap.optimization_direction == OptimizationDirection.MINIMIZE
    assert res_ov.generalization_gap.generalization_gap is not None
    assert res_ov.generalization_gap.generalization_gap > 0.0
    assert "r2" in res_ov.additional_metric_gaps
    assert "mae" in res_ov.additional_metric_gaps

    # Underfitting: linear regression (and dummy) on noiseless strong quadratic pattern
    X_tr_u, X_te_u, y_tr_u, y_te_u = _quadratic_regression(noise=0.05, n_samples=220, seed=11)
    un_reg = LinearRegression()
    un_reg.fit(X_tr_u, y_tr_u)
    res_un = metriva.analyze_generalization(
        un_reg,
        X_train=X_tr_u,
        y_train=y_tr_u,
        X_test=X_te_u,
        y_test=y_te_u,
        task_type=TaskType.REGRESSION,
        primary_metric="rmse",
        random_seed=11,
    )
    assert res_un.diagnosis == GeneralizationDiagnosis.UNDERFITTING

    un_dummy = DummyRegressor(strategy="mean").fit(X_tr_u, y_tr_u)
    res_un_r2 = metriva.analyze_generalization(
        un_dummy,
        X_train=X_tr_u,
        y_train=y_tr_u,
        X_test=X_te_u,
        y_test=y_te_u,
        task_type=TaskType.REGRESSION,
        primary_metric="r2",
        random_seed=11,
    )
    assert res_un_r2.diagnosis == GeneralizationDiagnosis.UNDERFITTING


@pytest.mark.unit
def test_direction_aware_gap_calculation_and_configurable_thresholds() -> None:
    """Verify gap direction math and that thresholds modulate significance & diagnosis."""
    acc_thresh = MetricGapThresholds(acceptable_gap=0.03, significant_gap=0.08)
    gap_max = compute_metric_gap(
        "accuracy", 0.95, 0.80, OptimizationDirection.MAXIMIZE, acc_thresh
    )
    assert gap_max.generalization_gap == pytest.approx(0.15)
    assert gap_max.raw_difference == pytest.approx(0.15)
    assert gap_max.significant_gap is True

    rmse_thresh = MetricGapThresholds(
        acceptable_relative_gap=0.10,
        significant_relative_gap=0.25,
        is_scale_dependent_error=True,
    )
    gap_min = compute_metric_gap(
        "rmse", 0.20, 0.50, OptimizationDirection.MINIMIZE, rmse_thresh
    )
    assert gap_min.generalization_gap == pytest.approx(0.30)
    assert gap_min.raw_difference == pytest.approx(-0.30)
    assert gap_min.relative_gap == pytest.approx(0.60)
    assert gap_min.significant_gap is True

    # Configurable thresholds change diagnosis sensitivity on the exact same model & split
    X_tr, X_te, y_tr, y_te = _noisy_nonlinear_classification(seed=9)
    tree = DecisionTreeClassifier(max_depth=6, random_state=9).fit(X_tr, y_tr)
    strict_cfg = GeneralizationConfig(gap_threshold=0.01, random_seed=9)
    lenient_cfg = GeneralizationConfig(
        gap_threshold=0.85, relative_gap_threshold=0.95, random_seed=9
    )

    res_strict = metriva.analyze_generalization(
        tree, X_tr, y_tr, X_te, y_te, config=strict_cfg, primary_metric="accuracy"
    )
    res_lenient = metriva.analyze_generalization(
        tree, X_tr, y_tr, X_te, y_te, config=lenient_cfg, primary_metric="accuracy"
    )
    assert res_strict.generalization_gap is not None
    assert res_lenient.generalization_gap is not None
    assert res_strict.generalization_gap.significant_gap is True
    assert res_lenient.generalization_gap.significant_gap is False
    assert res_strict.diagnosis == GeneralizationDiagnosis.OVERFITTING
    assert res_lenient.diagnosis in {
        GeneralizationDiagnosis.GOOD_GENERALIZATION,
        GeneralizationDiagnosis.HIGH_VARIANCE,
    }


@pytest.mark.unit
def test_learning_curves_determinism_high_variance_and_small_datasets() -> None:
    """Verify learning curve trends, fixed-seed determinism, high variance, and small sets."""
    X_tr, X_te, y_tr, y_te = _separable_classification(seed=21)
    clf = LogisticRegression(max_iter=500, random_state=21).fit(X_tr, y_tr)
    cfg = GeneralizationConfig(
        primary_metric="accuracy",
        random_seed=123,
        learning_curve=LearningCurveConfig(
            enabled=True,
            train_sizes=[0.25, 0.5, 0.75, 1.0],
            n_splits=3,
            random_seed=123,
        ),
    )
    r1 = metriva.analyze_generalization(clf, X_tr, y_tr, X_te, y_te, config=cfg)
    r2 = metriva.analyze_generalization(clf, X_tr, y_tr, X_te, y_te, config=cfg)

    assert r1.learning_curve is not None and r2.learning_curve is not None
    assert r1.learning_curve.supported is True
    assert r1.learning_curve.executed is True
    assert len(r1.learning_curve.points) == 4
    assert [p.train_size for p in r1.learning_curve.points] == sorted(
        p.train_size for p in r1.learning_curve.points
    )
    assert r1.learning_curve.points == r2.learning_curve.points
    assert r1.learning_curve.train_trend in {"improving", "stable", "degrading"}
    assert r1.learning_curve.validation_trend in {"improving", "stable", "degrading"}
    assert r1.learning_curve.gap_trend in {"widening", "narrowing", "stable"}

    # High variance threshold triggers HIGH_VARIANCE when variance std exceeds low cutoff
    X_hv, y_hv = make_classification(
        n_samples=160,
        n_features=8,
        n_informative=3,
        n_redundant=2,
        flip_y=0.20,
        class_sep=0.75,
        random_state=21,
    )
    _hx_tr, _hx_te, _hy_tr, _hy_te = train_test_split(
        X_hv, y_hv, test_size=0.35, stratify=y_hv, random_state=21
    )
    hv_cfg = GeneralizationConfig(
        primary_metric="accuracy",
        gap_threshold=0.90,
        relative_gap_threshold=0.95,
        high_variance_std_threshold=0.005,
        random_seed=21,
        learning_curve=LearningCurveConfig(
            enabled=True,
            train_sizes=[0.2, 0.5, 1.0],
            n_splits=3,
            random_seed=21,
        ),
    )
    res_hv = metriva.analyze_generalization(
        DecisionTreeClassifier(max_depth=4, random_state=21).fit(_hx_tr, _hy_tr),
        _hx_tr,
        _hy_tr,
        _hx_te,
        _hy_te,
        config=hv_cfg,
    )
    assert res_hv.diagnosis == GeneralizationDiagnosis.HIGH_VARIANCE

    # Small dataset gracefully skips undersized fractions without failing
    small_res = metriva.analyze_generalization(
        LogisticRegression(max_iter=300, random_state=21).fit(X_tr[:14], y_tr[:14]),
        X_tr[:14],
        y_tr[:14],
        X_te[:14],
        y_te[:14],
        config=GeneralizationConfig(
            min_samples_for_diagnosis=10,
            learning_curve=LearningCurveConfig(
                train_sizes=[0.2, 0.5, 1.0], min_samples_per_subset=8
            ),
        ),
    )
    assert small_res.learning_curve is not None
    assert len(small_res.warnings) > 0

    # Undersized below min_samples_for_diagnosis -> INCONCLUSIVE
    tiny_res = metriva.analyze_generalization(
        LogisticRegression(max_iter=300).fit(X_tr[:12], y_tr[:12]),
        X_tr[:6],
        y_tr[:6],
        X_te[:6],
        y_te[:6],
        config=GeneralizationConfig(min_samples_for_diagnosis=10),
    )
    assert tiny_res.diagnosis == GeneralizationDiagnosis.INCONCLUSIVE
    assert tiny_res.diagnosis_confidence == EvidenceStrength.LOW


@pytest.mark.unit
def test_missing_splits_invalid_metric_and_unsupported_estimators() -> None:
    """Verify missing train/val data never fabricate scores & unsupported models warn clearly."""
    X_tr, X_te, y_tr, y_te = _separable_classification(seed=33)
    clf = LogisticRegression(max_iter=400, random_state=33).fit(X_tr, y_tr)

    # 1. Missing training data -> never pretend train score is poor
    miss_tr = metriva.analyze_generalization(
        clf, X_train=None, y_train=None, X_test=X_te, y_test=y_te
    )
    assert miss_tr.diagnosis == GeneralizationDiagnosis.INCONCLUSIVE
    assert miss_tr.training_evaluation is None
    assert miss_tr.training_score is None
    assert miss_tr.validation_evaluation is not None
    assert any("missing" in w.lower() for w in miss_tr.warnings)

    # 2. Missing validation data
    miss_va = metriva.analyze_generalization(
        clf, X_train=X_tr, y_train=y_tr, X_test=None, y_test=None
    )
    assert miss_va.diagnosis == GeneralizationDiagnosis.INCONCLUSIVE
    assert miss_va.validation_evaluation is None
    assert miss_va.validation_score is None
    assert miss_va.training_evaluation is not None

    # 3. Invalid metric raises GeneralizationError
    with pytest.raises(GeneralizationError):
        metriva.analyze_generalization(
            clf, X_tr, y_tr, X_te, y_te, primary_metric="nonexistent_metric"
        )
    with pytest.raises(GeneralizationError):
        metriva.analyze_generalization(
            clf,
            X_tr,
            y_tr,
            X_te,
            y_te,
            task_type=TaskType.BINARY_CLASSIFICATION,
            primary_metric="rmse",
        )

    # 4. Unsupported non-sklearn custom adapter handles evaluation & reports LC limit
    class _PredictOnlyModel:
        def predict(self, inputs: Any) -> np.ndarray[Any, Any]:
            return clf.predict(inputs)

    adapter = CustomModelAdapter(_PredictOnlyModel())
    custom_res = metriva.analyze_generalization(
        adapter, X_tr, y_tr, X_te, y_te, task_type=TaskType.BINARY_CLASSIFICATION
    )
    assert custom_res.status == AuditStatus.COMPLETED_WITH_WARNINGS
    assert custom_res.learning_curve is not None
    assert custom_res.learning_curve.supported is False
    assert custom_res.learning_curve.executed is False
    assert "learning_curves" in custom_res.unsupported_capabilities
    assert custom_res.diagnosis != GeneralizationDiagnosis.INCONCLUSIVE

    # 5. Non-clonable sklearn estimator does not silently fail
    non_clonable = _NonClonableSklearnClassifier().fit(X_tr, y_tr)
    nc_res = metriva.analyze_generalization(non_clonable, X_tr, y_tr, X_te, y_te)
    assert nc_res.learning_curve is not None
    assert nc_res.learning_curve.supported is False
    assert "clone" in (nc_res.learning_curve.reason or "").lower()


@pytest.mark.unit
def test_no_model_or_data_mutation_leakage_and_json_roundtrip() -> None:
    """Verify zero in-place mutation, overlap warnings, JSON round-trip, and SDK client."""
    X_tr, X_te, y_tr, y_te = _noisy_nonlinear_classification(seed=55)
    cols = [f"f{i}" for i in range(X_tr.shape[1])]
    df_tr = pd.DataFrame(X_tr, columns=cols)
    df_te = pd.DataFrame(X_te, columns=cols)
    df_tr_snap = df_tr.copy(deep=True)
    df_te_snap = df_te.copy(deep=True)

    model = DecisionTreeClassifier(max_depth=5, random_state=55).fit(df_tr, y_tr)
    orig_node_count = model.tree_.node_count
    orig_preds = copy.deepcopy(model.predict(df_te).tolist())

    with MetrivaClient() as client:
        res = client.analyze_generalization(
            model=model,
            X_train=df_tr,
            y_train=y_tr,
            X_test=df_te,
            y_test=y_te,
            primary_metric="f1",
            random_seed=55,
        )
        summary_text = res.summary()
        assert "GeneralizationResult" in summary_text
        assert client.summarize(res) == summary_text

    # Model and datasets remain untouched
    assert model.tree_.node_count == orig_node_count
    assert model.predict(df_te).tolist() == orig_preds
    pd.testing.assert_frame_equal(df_tr, df_tr_snap)
    pd.testing.assert_frame_equal(df_te, df_te_snap)

    # Strict JSON serialization and full Pydantic roundtrip
    json_str = metriva.to_json(res)
    parsed = json.loads(json_str)
    assert parsed["diagnosis"] == res.diagnosis.value
    roundtripped = GeneralizationResult.model_validate_json(json_str)
    assert roundtripped.primary_metric == "f1"

    # Train/test exact row leakage detection surfaces explicit evidence & critical rec
    df_te_leaked = pd.concat([df_tr.iloc[:8], df_te.iloc[8:]], ignore_index=True)
    leaked_res = metriva.analyze_generalization(
        model, X_train=df_tr, y_train=y_tr, X_test=df_te_leaked, y_test=y_te
    )
    assert any(
        ev.evidence_id == "train_test_feature_overlap" for ev in leaked_res.observed_evidence
    )
    assert leaked_res.recommendations[0].priority == SeverityLevel.CRITICAL
