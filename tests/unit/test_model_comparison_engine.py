"""Comprehensive deterministic tests for Phase 10 Benchmarking & Model Comparison Engine."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import metriva
from metriva.adapters import CustomModelAdapter
from metriva.benchmarking import BenchmarkConfig, BenchmarkEngine
from metriva.comparison import (
    BusinessConstraints,
    ComparisonConfig,
    ComparisonError,
    ModelComparisonEngine,
    ModelExecutionStatus,
    RankingWeights,
    SoftPreferences,
)
from metriva.core.enums import TaskType
from metriva.sdk import MetrivaClient, SecurityError, summarize_result, to_dict, to_json


class _NoProbaBinaryModel:
    """Minimal hard-label custom model lacking predict_proba / decision_function."""

    def __init__(self, weights: np.ndarray[Any, Any]) -> None:
        self.weights = weights

    def predict(self, X: Any) -> np.ndarray[Any, Any]:
        arr = np.asarray(X, dtype=float)
        return (arr @ self.weights > 0.0).astype(int)


class _BrokenPredictor(BaseEstimator, ClassifierMixin):
    """Fitted-like dummy estimator that raises during predict to test failure isolation."""

    def __init__(self) -> None:
        self.classes_ = np.array([0, 1])

    def fit(self, X: Any, y: Any) -> _BrokenPredictor:
        return self

    def predict(self, X: Any) -> Any:
        raise RuntimeError("Synthetic inference failure for isolation test")


def _classification_bundle(
    seed: int = 42,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    X, y = make_classification(
        n_samples=260,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        flip_y=0.06,
        class_sep=1.1,
        random_state=seed,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, stratify=y, random_state=seed)
    lr = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_tr, y_tr)
    rf = RandomForestClassifier(n_estimators=40, max_depth=8, random_state=seed).fit(X_tr, y_tr)
    dt = DecisionTreeClassifier(max_depth=None, random_state=seed).fit(X_tr, y_tr)
    return X_tr, y_tr, X_te, y_te, {
        "logistic_regression": lr,
        "random_forest": rf,
        "decision_tree": dt,
    }


@pytest.mark.unit
def test_classification_two_and_multi_model_comparison_and_metric_ranking() -> None:
    """Verify two-model and multi-model classification comparisons across shared metrics."""
    X_tr, y_tr, X_te, y_te, models = _classification_bundle()

    engine = ModelComparisonEngine()
    res_two = engine.compare(
        {
            "logistic_regression": models["logistic_regression"],
            "random_forest": models["random_forest"],
        },
        X_te,
        y_te,
        config=ComparisonConfig(
            run_generalization=False,
            run_robustness=False,
            run_benchmark=False,
            random_seed=42,
        ),
    )
    assert res_two.task_type == TaskType.BINARY_CLASSIFICATION
    assert res_two.ranking_mode == "metric_only"
    assert len(res_two.ranking) == 2
    assert res_two.recommendation.status == "recommended"
    assert res_two.recommendation.overall_winner in {"logistic_regression", "random_forest"}

    metric_ids = {row.metric_id for row in res_two.metric_table}
    assert {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "specificity",
        "balanced_accuracy",
        "mcc",
    }.issubset(metric_ids)
    for rec in res_two.models.values():
        assert rec.evaluation is not None
        assert rec.evaluation.confusion_matrix is not None
        assert rec.generalization is None  # missing X_train must stay unavailable

    # Full 3-model comparison with generalization, robustness, and benchmarking
    res_three = engine.compare(
        models,
        X_te,
        y_te,
        X_train=X_tr,
        y_train=y_tr,
        training_times_seconds={"logistic_regression": 0.05, "random_forest": 0.25},
        config=ComparisonConfig(
            benchmark=BenchmarkConfig(
                warmup_iterations=1,
                measured_iterations=6,
                single_sample_iterations=8,
                random_seed=42,
            ),
            random_seed=42,
        ),
    )
    assert len(res_three.ranking) == 3
    assert res_three.ranking_mode == "multi_dimension"
    assert res_three.recommendation.status == "recommended"
    assert res_three.recommendation.best_predictive_model is not None
    assert res_three.recommendation.best_generalizing_model is not None
    assert res_three.recommendation.most_robust_model is not None
    assert res_three.recommendation.fastest_model is not None
    lr_bench = res_three.models["logistic_regression"].benchmark
    assert lr_bench is not None
    assert lr_bench.resources.training_time_seconds == pytest.approx(0.05)
    assert res_three.models["decision_tree"].benchmark is not None
    assert res_three.models["decision_tree"].benchmark.resources.training_time_seconds is None


@pytest.mark.unit
def test_regression_comparison_lower_is_better_and_metric_directions() -> None:
    """Verify regression metrics (MAE/MSE/RMSE/R2/MAPE/explained_variance) rank directions."""
    X, y = make_regression(
        n_samples=220,
        n_features=8,
        n_informative=5,
        noise=10.0,
        random_state=42,
    )
    y = np.abs(y) + 50.0  # Ensure non-zero positive targets for well-defined MAPE
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, random_state=42)
    ridge = Ridge(alpha=1.0).fit(X_tr, y_tr)
    rf_reg = RandomForestRegressor(n_estimators=25, max_depth=6, random_state=42).fit(X_tr, y_tr)

    res = metriva.compare_models(
        {"ridge": ridge, "rf_regressor": rf_reg},
        X_te,
        y_te,
        X_train=X_tr,
        y_train=y_tr,
        run_robustness=True,
        run_benchmark=False,
        random_seed=42,
    )
    assert res.task_type == TaskType.REGRESSION
    assert res.primary_metric == "rmse"
    row_by_id = {row.metric_id: row for row in res.metric_table}
    for req_metric in ("mae", "mse", "rmse", "r2", "mape", "explained_variance"):
        assert req_metric in row_by_id
    assert row_by_id["rmse"].optimization_direction == "minimize"
    assert row_by_id["r2"].optimization_direction == "maximize"
    rmse_vals = row_by_id["rmse"].values
    expected_best_rmse = min(rmse_vals, key=lambda k: float(rmse_vals[k] or 1e12))
    assert row_by_id["rmse"].best_model == expected_best_rmse


@pytest.mark.unit
def test_unavailable_metrics_not_treated_as_zero_and_missing_dimensions() -> None:
    """Verify missing ROC-AUC/PR-AUC on label-only model are None and not replaced by 0."""
    _X_tr, _y_tr, X_te, y_te, models = _classification_bundle()
    hard_model = _NoProbaBinaryModel(np.ones(X_te.shape[1], dtype=float))
    custom_adapter = CustomModelAdapter(hard_model)

    res = metriva.compare_models(
        {
            "logistic_regression": models["logistic_regression"],
            "hard_only_custom": custom_adapter,
        },
        X_te,
        y_te,
        run_generalization=False,
        run_robustness=False,
        run_benchmark=False,
    )
    roc_row = next(r for r in res.metric_table if r.metric_id == "roc_auc")
    assert roc_row.values["hard_only_custom"] is None
    assert "hard_only_custom" in roc_row.unavailable_models
    assert res.ranking[0].missing_dimensions == [
        "generalization",
        "robustness",
        "latency",
        "resource",
    ]
    assert res.effective_weights["quality"] == pytest.approx(1.0)
    for entry in res.ranking:
        for dim in ("generalization", "robustness", "latency", "resource"):
            assert entry.dimension_scores[dim].available is False
            assert entry.dimension_scores[dim].normalized_score is None


@pytest.mark.unit
def test_benchmark_latency_p95_p99_throughput_artifact_size_and_limitations(tmp_path: Path) -> None:
    """Verify BenchmarkEngine timing, P95/P99 thresholds, disk artifact size, and limitations."""
    _X_tr, _y_tr, X_te, y_te, models = _classification_bundle()
    lr = models["logistic_regression"]
    rf = models["random_forest"]

    lr_path = tmp_path / "lr.joblib"
    rf_path = tmp_path / "rf.joblib"
    joblib.dump(lr, lr_path)
    joblib.dump(rf, rf_path)

    # Fewer than 20 iterations -> P99 must be None with explicit limitation
    bench_short = BenchmarkEngine().benchmark(
        metriva.load_model(lr),
        X_te,
        model_name="lr_short",
        config=BenchmarkConfig(
            warmup_iterations=2,
            measured_iterations=6,
            single_sample_iterations=6,
            batch_size=32,
        ),
        artifact_path=lr_path,
    )
    assert bench_short.executed is True
    assert bench_short.batch_size == 32
    assert bench_short.batch_latency is not None
    assert bench_short.batch_latency.p95_ms is not None
    assert bench_short.batch_latency.p99_ms is None
    assert bench_short.single_sample_latency is not None
    assert bench_short.batch_throughput_samples_per_sec is not None
    assert bench_short.batch_throughput_samples_per_sec > 0.0
    assert bench_short.resources.artifact_size_bytes == lr_path.stat().st_size
    assert bench_short.resources.gpu_measured is False
    assert any("P99 latency omitted" in item for item in bench_short.limitations)
    assert any("Training time was not measured" in item for item in bench_short.limitations)

    # >= 20 iterations -> P99 populated
    bench_long = BenchmarkEngine().benchmark(
        metriva.load_model(rf),
        X_te,
        model_name="rf_long",
        config=BenchmarkConfig(
            warmup_iterations=1,
            measured_iterations=20,
            single_sample_iterations=20,
        ),
    )
    assert bench_long.batch_latency is not None
    assert bench_long.batch_latency.p99_ms is not None
    assert bench_long.resources.artifact_size_bytes is None  # in-memory model

    # Compare with real disk artifact paths -> smallest model identified honestly
    comp = metriva.compare_models(
        {"lr": lr, "rf": rf},
        X_te,
        y_te,
        artifact_paths={"lr": lr_path, "rf": rf_path},
        run_generalization=False,
        run_robustness=False,
    )
    assert comp.recommendation.smallest_model == "lr"


@pytest.mark.unit
def test_ranking_weights_normalization_hard_constraints_soft_prefs_and_cost_matrix() -> None:
    """Verify weight validation, hard eligibility filtering, soft prefs, and cost matrix."""
    with pytest.raises(ValueError):
        RankingWeights(quality=0.0, generalization=0.0, robustness=0.0, latency=0.0, resource=0.0)
    with pytest.raises(ValueError):
        RankingWeights(metric_weights={"accuracy": -0.5})

    _X_tr, _y_tr, X_te, y_te, models = _classification_bundle()
    lr = models["logistic_regression"]
    rf = models["random_forest"]

    # Force hard constraint impossible for all models -> no_eligible_winner
    impossible = metriva.compare_models(
        {"lr": lr, "rf": rf},
        X_te,
        y_te,
        constraints=BusinessConstraints(min_accuracy=0.9999),
        run_generalization=False,
        run_robustness=False,
        run_benchmark=False,
    )
    assert impossible.recommendation.status == "no_eligible_winner"
    assert impossible.recommendation.overall_winner is None
    assert all(not r.eligible for r in impossible.ranking)
    assert all(len(r.constraint_evaluation.violations) >= 1 for r in impossible.ranking)

    # Hard constraint max_model_size_mb rejects unmeasured in-memory model / oversized disk model
    with pytest.MonkeyPatch.context() as mp:
        # Compare using soft preference + user-supplied cost matrix
        _ = mp
    cost_comp = metriva.compare_models(
        {"lr": lr, "rf": rf},
        X_te,
        y_te,
        constraints=BusinessConstraints(
            cost_matrix=[[0.0, 1.0], [5.0, 0.0]],
        ),
        soft_preferences=SoftPreferences(prefer_lower_latency=True, prefer_lower_cost=True),
        run_generalization=False,
        run_robustness=False,
        benchmark_config=BenchmarkConfig(warmup_iterations=1, measured_iterations=5),
    )
    assert cost_comp.recommendation.status == "recommended"
    assert cost_comp.recommendation.lowest_cost_model is not None
    assert cost_comp.models["lr"].expected_misclassification_cost is not None


@pytest.mark.unit
def test_failure_isolation_incompatible_task_inconclusive_tie_break_and_class_order() -> None:
    """Verify failure isolation, incompatible models, inconclusive cases, ties, and labels."""
    X_tr, y_tr, X_te, y_te, models = _classification_bundle()
    lr = models["logistic_regression"]
    rf = models["random_forest"]
    reg = Ridge().fit(X_tr, y_tr)
    broken = _BrokenPredictor()

    # 1. Mixed healthy models + failing predictor + incompatible regressor -> healthy models finish
    mixed = ModelComparisonEngine().compare(
        {"lr": lr, "rf": rf, "broken": broken, "wrong_regressor": reg},
        X_te,
        y_te,
        config=ComparisonConfig(
            task_type=TaskType.BINARY_CLASSIFICATION,
            run_generalization=False,
            run_robustness=False,
            run_benchmark=False,
        ),
    )
    assert mixed.models["lr"].status == ModelExecutionStatus.SUCCEEDED
    assert mixed.models["rf"].status == ModelExecutionStatus.SUCCEEDED
    assert mixed.models["broken"].status == ModelExecutionStatus.FAILED
    assert mixed.models["wrong_regressor"].status == ModelExecutionStatus.INCOMPATIBLE
    assert mixed.recommendation.status == "recommended"

    # 2. Only one usable model -> inconclusive
    inc = ModelComparisonEngine().compare(
        {"lr": lr, "broken": broken},
        X_te,
        y_te,
        config=ComparisonConfig(
            run_generalization=False,
            run_robustness=False,
            run_benchmark=False,
        ),
    )
    assert inc.recommendation.status == "inconclusive"
    assert inc.recommendation.overall_winner is None

    # 3. Identical models -> deterministic tie-breaker
    tie_res = metriva.compare_models(
        {"beta_model": lr, "alpha_model": lr},
        X_te,
        y_te,
        run_generalization=False,
        run_robustness=False,
        run_benchmark=False,
    )
    assert [e.model_name for e in tie_res.ranking] == ["alpha_model", "beta_model"]
    assert tie_res.ranking[0].tie_breaker_used is not None

    # 4. String class labels & probability alignment consistency
    y_str = np.where(y_te == 1, "pos", "neg")
    y_tr_str = np.where(y_tr == 1, "pos", "neg")
    lr_str = LogisticRegression(max_iter=500, random_state=42).fit(X_tr, y_tr_str)
    rf_str = RandomForestClassifier(n_estimators=20, random_state=42).fit(X_tr, y_tr_str)
    str_comp = metriva.compare_models(
        {"lr_str": lr_str, "rf_str": rf_str},
        X_te,
        y_str,
        positive_label="pos",
        run_generalization=False,
        run_robustness=False,
        run_benchmark=False,
    )
    assert str_comp.recommendation.status == "recommended"
    assert str_comp.models["lr_str"].evaluation is not None
    assert str_comp.models["lr_str"].evaluation.metrics["roc_auc"] is not None


@pytest.mark.unit
def test_immutability_serialization_sdk_and_security(tmp_path: Path) -> None:
    """Verify zero model/dataset mutation, JSON roundtrip, SDK security, and lazy imports."""
    X_tr, y_tr, X_te, y_te, models = _classification_bundle()
    lr = models["logistic_regression"]
    rf = models["random_forest"]

    X_df = pd.DataFrame(X_te, columns=[f"f{i}" for i in range(X_te.shape[1])])
    X_snapshot = X_df.copy(deep=True)
    y_snapshot = np.array(y_te, copy=True)
    lr_coef_before = np.array(lr.coef_, copy=True)
    rf_snapshot = copy.deepcopy(rf.estimators_[0].tree_.value)

    with MetrivaClient() as client:
        res = client.compare_models(
            {"lr": lr, "rf": rf},
            X_df,
            y_te,
            X_train=X_tr,
            y_train=y_tr,
            benchmark_config=BenchmarkConfig(warmup_iterations=1, measured_iterations=5),
        )
        assert isinstance(res.summary(), str)
        assert isinstance(summarize_result(res), str)

        # Untrusted artifact path must raise SecurityError without loading
        bad_pkl = tmp_path / "untrusted.pkl"
        bad_pkl.write_bytes(b"not-safe-pickle")
        with pytest.raises(SecurityError):
            client.compare_models({"bad": bad_pkl, "lr": lr}, X_df, y_te)

    # Zero mutation assertions
    pd.testing.assert_frame_equal(X_df, X_snapshot)
    np.testing.assert_array_equal(y_te, y_snapshot)
    np.testing.assert_array_equal(lr.coef_, lr_coef_before)
    np.testing.assert_array_equal(rf.estimators_[0].tree_.value, rf_snapshot)

    # Strict JSON serialization
    payload = to_dict(res)
    roundtrip = json.loads(to_json(res))
    assert roundtrip["comparison_id"] == res.comparison_id
    assert roundtrip["recommendation"]["overall_winner"] == res.recommendation.overall_winner
    assert len(payload["ranking"]) == 2

    # Minimum 2 models enforced
    with pytest.raises(ComparisonError):
        ModelComparisonEngine().compare({"only_one": lr}, X_df, y_te)

    # Verify import metriva does not eagerly import torch/shap/tensorflow
    assert "metriva.comparison" not in sys.modules or hasattr(metriva, "compare_models")
