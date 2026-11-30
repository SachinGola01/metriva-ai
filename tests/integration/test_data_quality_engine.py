"""Integration tests for DataQualityEngine, SDK entry point, edge cases, and JSON."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import metriva
import metriva.data_quality._normalize as norm_mod
from metriva.data_quality import (
    DataQualityConfig,
    DataQualityEngine,
    DataQualityError,
    DataQualityResult,
)


@pytest.mark.integration
def test_numpy_single_column_empty_and_invalid_inputs() -> None:
    """Verify NumPy 1D/2D, empty datasets, and invalid input error handling."""
    engine = DataQualityEngine()

    # Single-column 1D NumPy input
    arr_1d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    arr_1d_copy = arr_1d.copy()
    res_1d = engine.audit(arr_1d, feature_names=["single_col"])
    assert np.array_equal(arr_1d, arr_1d_copy)
    assert res_1d.profile.row_count == 5
    assert res_1d.profile.column_count == 1

    # Empty 0-row DataFrame
    empty_df = pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="object")})
    res_empty = engine.audit(empty_df)
    assert res_empty.profile.row_count == 0
    assert res_empty.profile.column_count == 2
    assert res_empty.score.overall_score == 0.0
    assert any("empty" in f.title.lower() for f in res_empty.findings)

    # Invalid inputs must raise DataQualityError
    with pytest.raises(DataQualityError):
        engine.audit(None)
    with pytest.raises(DataQualityError):
        engine.audit(np.zeros((2, 2, 2)))
    with pytest.raises(DataQualityError):
        engine.audit(np.zeros((4, 2)), target=np.array([0, 1]))
    with pytest.raises(DataQualityError):
        engine.audit(pd.DataFrame({"a": [1, 2]}), config=DataQualityConfig(target_column="missing"))


@pytest.mark.integration
def test_deterministic_json_roundtrip_and_top_level_sdk_api() -> None:
    """Verify deterministic results, JSON compliance, and metriva.audit_data_quality()."""
    rng = np.random.default_rng(99)
    df = pd.DataFrame(
        {
            "f1": rng.normal(size=20),
            "f2": [1.0] * 19 + [50.0],
            "label": [0] * 12 + [1] * 8,
        }
    )

    r1 = metriva.audit_data_quality(df, target_column="label")
    r2 = metriva.audit_data_quality(df, target_column="label")

    assert r1.score.overall_score == r2.score.overall_score
    assert r1.profile.model_dump() == r2.profile.model_dump()
    assert r1.missing_values.model_dump() == r2.missing_values.model_dump()

    payload = r1.model_dump_json()
    json.loads(payload, parse_constant=lambda val: pytest.fail(f"Invalid JSON constant: {val}"))
    restored = DataQualityResult.model_validate_json(payload)
    assert restored.audit_id == r1.audit_id
    assert restored.score.overall_score == r1.score.overall_score


@pytest.mark.integration
def test_data_quality_works_without_pandas_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NumPy and record inputs succeed cleanly if pandas is unavailable."""
    monkeypatch.setattr(norm_mod, "is_pandas_dataframe", lambda obj: False)
    monkeypatch.setattr(norm_mod, "is_pandas_series", lambda obj: False)

    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    y = np.array([0, 0, 1, 1])
    res = DataQualityEngine().audit(X, target=y, feature_names=["x1", "x2"])
    assert res.profile.row_count == 4
    assert res.profile.column_count == 2
    assert res.class_imbalance.applicable is True
    assert res.score.overall_score > 70.0
