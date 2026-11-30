"""Unit tests for target, identifier, train/test, temporal, and metadata leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metriva.core.enums import SeverityLevel, TaskType
from metriva.data_quality import (
    DataQualityConfig,
    DataQualityEngine,
    FeatureMetadataSpec,
    LeakageType,
)


@pytest.mark.unit
def test_target_leakage_suspicious_patterns() -> None:
    """Verify target leakage flags exact/correlated/categorical proxies as suspicious."""
    rng = np.random.default_rng(7)
    y = rng.choice([0, 1], size=40)
    df = pd.DataFrame(
        {
            "legit_noise": rng.normal(size=40),
            "target_copy": y,
            "noisy_proxy": y.astype(float) + rng.normal(0.0, 0.01, size=40),
            "cat_proxy": ["yes" if v == 1 else "no" for v in y],
            "target": y,
        }
    )
    cfg = DataQualityConfig(target_column="target", task_type=TaskType.BINARY_CLASSIFICATION)
    res = DataQualityEngine().audit(df, config=cfg)

    target_leaks = [
        f for f in res.leakage.findings if f.leakage_type == LeakageType.TARGET_LEAKAGE
    ]
    flagged_cols = {c for f in target_leaks for c in f.affected_columns}
    assert "target_copy" in flagged_cols
    assert "noisy_proxy" in flagged_cols
    assert "cat_proxy" in flagged_cols
    assert "legit_noise" not in flagged_cols
    # Statistical correlation/association must never claim proven leakage.
    assert all(f.confirmed is False for f in target_leaks)


@pytest.mark.unit
def test_identifier_and_sequential_leakage_detection() -> None:
    """Verify unique IDs and sequential integer identifiers are flagged."""
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:04d}" for i in range(20)],
            "seq_num": list(range(1, 21)),
            "amount": np.linspace(10.0, 50.0, 20),
        }
    )
    res = DataQualityEngine().audit(df)
    id_leaks = [
        f for f in res.leakage.findings if f.leakage_type == LeakageType.IDENTIFIER_LEAKAGE
    ]
    assert len(id_leaks) == 1
    assert "customer_id" in id_leaks[0].affected_columns
    assert "seq_num" in id_leaks[0].affected_columns
    assert id_leaks[0].severity == SeverityLevel.HIGH


@pytest.mark.unit
def test_train_test_overlap_confirmed_leakage() -> None:
    """Verify exact overlapping rows across train/test splits are confirmed."""
    train_df = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["w", "x", "y", "z"]})
    test_df = pd.DataFrame({"a": [3, 4, 5], "b": ["y", "z", "k"]})

    res = DataQualityEngine().audit(train_df, test_data=test_df)
    assert res.leakage.train_test_overlap_count == 2
    assert res.leakage.train_test_overlap_pct == pytest.approx(2.0 / 3.0)
    overlap_findings = [
        f for f in res.leakage.findings if f.leakage_type == LeakageType.TRAIN_TEST_LEAKAGE
    ]
    assert len(overlap_findings) == 1
    assert overlap_findings[0].confirmed is True
    assert overlap_findings[0].severity == SeverityLevel.CRITICAL


@pytest.mark.unit
def test_temporal_leakage_via_split_metadata_and_test_data() -> None:
    """Verify temporal ordering violations across train/test splits are detected."""
    df = pd.DataFrame(
        {
            "event_ts": pd.to_datetime(
                ["2026-01-01", "2026-01-10", "2026-01-05", "2026-01-08"]
            ),
            "split": ["train", "train", "test", "test"],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    cfg = DataQualityConfig(timestamp_column="event_ts", split_column="split")
    res = DataQualityEngine().audit(df, config=cfg)

    assert res.leakage.temporal_violations_count == 1
    temp_findings = [
        f for f in res.leakage.findings if f.leakage_type == LeakageType.TEMPORAL_LEAKAGE
    ]
    assert len(temp_findings) == 1
    assert temp_findings[0].confirmed is True
    assert temp_findings[0].severity == SeverityLevel.CRITICAL


@pytest.mark.unit
def test_metadata_based_post_outcome_leakage() -> None:
    """Verify user-supplied metadata flags post-outcome and unavailable features."""
    df = pd.DataFrame(
        {
            "age": [25, 30, 35, 40],
            "refund_amount": [0.0, 50.0, 0.0, 20.0],
            "settlement_note": ["ok", "paid", "ok", "paid"],
        }
    )
    cfg = DataQualityConfig(
        feature_metadata={
            "refund_amount": FeatureMetadataSpec(
                is_post_outcome=True,
                available_at_prediction_time=False,
                description="Amount refunded after claim decision",
            ),
            "settlement_note": FeatureMetadataSpec(
                description="Note added at post_outcome settlement stage",
            ),
        }
    )
    res = DataQualityEngine().audit(df, config=cfg)
    meta_findings = [
        f for f in res.leakage.findings if f.leakage_type == LeakageType.METADATA_LEAKAGE
    ]
    assert len(meta_findings) == 2
    by_col = {f.affected_columns[0]: f for f in meta_findings}
    assert by_col["refund_amount"].confirmed is True
    assert by_col["refund_amount"].severity == SeverityLevel.HIGH
    assert by_col["settlement_note"].confirmed is False
    assert by_col["settlement_note"].severity == SeverityLevel.MEDIUM
