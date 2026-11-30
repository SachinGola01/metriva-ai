"""Unit tests for dataset profiling, missingness, duplicates, outliers, and imbalance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metriva.core.enums import SeverityLevel, TaskType
from metriva.data_quality import (
    ColumnDType,
    DataQualityConfig,
    DataQualityEngine,
    ImbalanceThresholds,
    OutlierMethod,
    QualityScoreWeights,
)


@pytest.mark.unit
def test_clean_dataset_profile_and_high_score() -> None:
    """Verify profiling and high DataQualityScore on a clean mixed-type dataset."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 65, size=50),
            "income": rng.normal(50000.0, 5000.0, size=50),
            "segment": rng.choice(["A", "B", "C"], size=50),
            "is_active": rng.choice([True, False], size=50),
            "signup_at": pd.date_range("2026-01-01", periods=50, freq="D"),
            "target": rng.choice([0, 1], size=50),
        }
    )
    df_copy = df.copy(deep=True)

    cfg = DataQualityConfig(target_column="target", task_type=TaskType.BINARY_CLASSIFICATION)
    result = DataQualityEngine().audit(df, config=cfg)

    pd.testing.assert_frame_equal(df, df_copy)
    assert result.profile.row_count == 50
    assert result.profile.column_count == 5
    assert result.profile.numerical_column_count == 2
    assert result.profile.categorical_column_count == 1
    assert result.profile.boolean_column_count == 1
    assert result.profile.datetime_column_count == 1
    assert result.profile.memory_usage_bytes > 0
    assert result.missing_values.total_missing_cells == 0
    assert result.duplicates.duplicate_row_count == 0
    assert result.score.overall_score >= 85.0


@pytest.mark.unit
def test_missing_values_including_empty_strings_and_all_missing() -> None:
    """Verify NaN, None, empty/whitespace strings, and all-missing columns are detected."""
    df = pd.DataFrame(
        {
            "num": [1.0, np.nan, 3.0, 4.0, 5.0],
            "text": ["ok", None, "", "   ", "valid"],
            "all_null": [np.nan, np.nan, np.nan, np.nan, np.nan],
        }
    )
    df_orig = df.copy(deep=True)

    cfg = DataQualityConfig(excessive_missing_threshold=0.50)
    result = DataQualityEngine().audit(df, config=cfg)

    pd.testing.assert_frame_equal(df, df_orig)
    assert result.missing_values.total_missing_cells == 9
    assert result.missing_values.rows_with_missing_count == 5
    assert result.missing_values.empty_columns == ["all_null"]
    assert "text" in result.missing_values.excessive_missing_columns
    text_miss = next(c for c in result.missing_values.columns if c.column == "text")
    assert text_miss.nan_or_none_count == 1
    assert text_miss.empty_string_count == 2
    assert any(f.category == "missing_values" for f in result.findings)
    assert len(result.recommendations) >= 2


@pytest.mark.unit
def test_duplicate_rows_and_duplicate_columns() -> None:
    """Verify exact duplicate row detection, subset option, and duplicate columns."""
    df = pd.DataFrame(
        {
            "a": [1, 2, 1, 3],
            "b": ["x", "y", "x", "z"],
            "a_dup": [1, 2, 1, 3],
        }
    )
    result = DataQualityEngine().audit(df)
    assert result.duplicates.duplicate_row_count == 1
    assert result.duplicates.duplicate_row_pct == pytest.approx(0.25)
    assert result.duplicates.duplicate_column_groups == [["a", "a_dup"]]

    # Subset duplicates
    cfg_sub = DataQualityConfig(duplicate_subset=["a"])
    res_sub = DataQualityEngine().audit(df, config=cfg_sub)
    assert res_sub.duplicates.duplicate_row_count == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "method",
    [OutlierMethod.IQR, OutlierMethod.Z_SCORE, OutlierMethod.MODIFIED_Z_SCORE],
)
def test_outlier_detection_methods_and_zero_variance_safety(method: OutlierMethod) -> None:
    """Verify IQR, Z-score, and Modified Z-score handle outliers and constant columns."""
    vals = [10.0] * 18 + [11.0, 1000.0]
    df = pd.DataFrame(
        {
            "metric": vals,
            "constant": [5.0] * 20,
        }
    )
    # Give metric slight spread so IQR and MAD are non-zero for all 3 methods.
    df["metric"] = [
        8.0, 9.0, 10.0, 11.0, 12.0,
        8.5, 9.5, 10.5, 11.5, 10.2,
        9.2, 10.1, 11.1, 8.8, 9.8,
        10.7, 11.3, 9.4, 10.6, 500.0,
    ]
    cfg = DataQualityConfig(outlier_method=method)
    result = DataQualityEngine().audit(df, config=cfg)

    assert result.outliers.method == method
    assert "metric" in result.outliers.affected_columns
    metric_res = next(c for c in result.outliers.columns if c.column == "metric")
    assert metric_res.outlier_count >= 1
    assert "constant" in result.outliers.skipped_columns


@pytest.mark.unit
def test_constant_near_constant_and_high_cardinality_columns() -> None:
    """Verify constant, near-constant, and high-cardinality profiling flags."""
    n = 25
    df = pd.DataFrame(
        {
            "const_col": ["same"] * n,
            "near_const_col": ["mostly"] * 24 + ["rare"],
            "high_card_cat": [f"cat_{i}" for i in range(n)],
        }
    )
    result = DataQualityEngine().audit(df)
    assert result.profile.constant_columns == ["const_col"]
    assert result.profile.near_constant_columns == ["near_const_col"]
    assert "high_card_cat" in result.profile.high_cardinality_columns


@pytest.mark.unit
def test_binary_and_multiclass_imbalance_and_continuous_exclusion() -> None:
    """Verify binary/multiclass imbalance and continuous target non-penalization."""
    # Binary severe imbalance (19:1)
    df_bin = pd.DataFrame({"x": np.arange(20, dtype=float), "y": [0] * 19 + [1]})
    res_bin = DataQualityEngine().audit(
        df_bin,
        config=DataQualityConfig(target_column="y", task_type=TaskType.BINARY_CLASSIFICATION),
    )
    assert res_bin.class_imbalance.applicable is True
    assert res_bin.class_imbalance.majority_to_minority_ratio == pytest.approx(19.0)
    assert res_bin.class_imbalance.severity == SeverityLevel.HIGH

    # Multiclass imbalance with custom thresholds
    df_multi = pd.DataFrame(
        {
            "x": np.arange(30, dtype=float),
            "y": ["A"] * 20 + ["B"] * 8 + ["C"] * 2,
        }
    )
    cfg_multi = DataQualityConfig(
        target_column="y",
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        imbalance_thresholds=ImbalanceThresholds(
            mild_ratio=2.0, moderate_ratio=5.0, severe_ratio=8.0
        ),
    )
    res_multi = DataQualityEngine().audit(df_multi, config=cfg_multi)
    assert res_multi.class_imbalance.n_classes == 3
    assert res_multi.class_imbalance.majority_to_minority_ratio == pytest.approx(10.0)
    assert res_multi.class_imbalance.severity == SeverityLevel.HIGH

    # Continuous regression target must NOT be treated as imbalanced and must NOT penalize score.
    df_reg = pd.DataFrame(
        {"x": np.linspace(0.0, 10.0, 30), "y": np.linspace(1.1, 99.7, 30)}
    )
    res_reg = DataQualityEngine().audit(
        df_reg, config=DataQualityConfig(target_column="y")
    )
    assert res_reg.class_imbalance.applicable is False
    assert res_reg.score.components["class_imbalance"].available is False
    assert res_reg.score.components["class_imbalance"].effective_weight == 0.0
    assert res_reg.score.overall_score >= 85.0


@pytest.mark.unit
def test_score_custom_weights_and_unavailable_check_handling() -> None:
    """Verify DataQualityScore stays in [0, 100] and respects custom weights."""
    df = pd.DataFrame({"cat": ["a", "b", "c", "d"]})
    weights = QualityScoreWeights(
        missing_values=0.5,
        duplicates=0.5,
        outliers=0.0,
        constant_features=0.0,
        class_imbalance=0.0,
        schema_types=0.0,
        leakage=0.0,
    )
    res = DataQualityEngine().audit(df, config=DataQualityConfig(score_weights=weights))
    assert res.score.components["outliers"].available is False
    assert res.score.components["class_imbalance"].available is False
    assert res.score.overall_score == pytest.approx(100.0)
    assert ColumnDType.CATEGORICAL.value == "categorical"
