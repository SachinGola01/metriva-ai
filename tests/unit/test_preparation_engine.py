"""Unit tests for metriva.preparation, compatibility, errors, and profiling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from metriva.data_quality import ColumnDType, DataQualityConfig, DataQualityEngine
from metriva.preparation import (
    DataPreparationEngine,
    EncodingStrategy,
    ErrorRecoveryTranslator,
    ImbalanceStrategy,
    MissingCategoricalStrategy,
    MissingNumericStrategy,
    ModelCompatibilityStatus,
    OutlierStrategy,
    PreparationConfig,
    PreparationMode,
    ProblemCategory,
    ScalingStrategy,
    TransformationSafety,
)
from metriva.sdk import infer_task_and_metrics


def _make_messy_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [f"id_{i}" for i in range(12)],
            "age": [25.0, np.nan, 32.0, np.inf, 45.0, 29.0, 31.0, 28.0, 300.0, 27.0, 25.0, 25.0],
            "income": [
                "50000",
                "62000",
                "bad_num",
                "48000",
                "N/A",
                "70000",
                "52000",
                "51000",
                "61000",
                "55000",
                "50000",
                "50000",
            ],
            "active_flag": [
                "yes",
                "no",
                "yes",
                "yes",
                "no",
                "yes",
                "no",
                "yes",
                "no",
                "yes",
                "yes",
                "yes",
            ],
            "segment": [
                "retail",
                " pro ",
                "?",
                "retail",
                "enterprise",
                "pro",
                "retail",
                "enterprise",
                "pro",
                "retail",
                "retail",
                "retail",
            ],
            "constant_col": ["same"] * 12,
            "future_leak": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
            "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
        }
    )


def test_data_quality_detects_text_inf_invalid_numeric_id_and_conflicting_labels() -> None:
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u3", "u4", "u5", "u6"],
            "review_text": [
                "Amazing customer service and fast shipping on every single order",
                "Terrible build quality broke on first day very disappointed indeed",
                "Decent value for money works reasonably well after minor setup",
                "Exceeded expectations smooth setup clear instructions and great design",
                "Amazing customer service and fast shipping on every single order",
                "Okay overall packaging was damaged though inner item survived fine",
            ],
            "score": [5.0, np.inf, 3.0, 4.5, 5.0, 3.5],
            "num_str": ["10", "20", "corrupt", "40", "10", "50"],
            "target": [1, 0, 1, 1, 0, 1],
        }
    )
    dq = DataQualityEngine().audit(df, config=DataQualityConfig(target_column="target"))
    by_name = {c.name: c for c in dq.profile.columns}

    assert by_name["review_text"].inferred_dtype == ColumnDType.TEXT
    assert dq.profile.text_column_count == 1
    assert by_name["score"].infinite_value_count == 1
    assert dq.profile.infinite_value_count == 1
    assert by_name["num_str"].invalid_numeric_count >= 1
    assert "user_id" in dq.profile.potential_id_columns
    # Rows 0 and 4 share features but target=1 vs target=0
    assert dq.duplicates.conflicting_label_duplicate_count == 2


def test_missing_inf_types_outliers_unseen_categories_and_non_mutation() -> None:
    raw = _make_messy_dataframe()
    snapshot_before = raw.copy(deep=True)

    train_df = raw.iloc[:9].copy()
    eval_df = pd.DataFrame(
        {
            "customer_id": ["e1", "e2"],
            "age": [np.nan, -np.inf],
            "income": ["bad", "64000"],
            "active_flag": ["no", "yes"],
            "segment": ["unseen_brand_new_tier", "retail"],
            "constant_col": ["same", "same"],
            "future_leak": [1, 0],
            "target": [1, 0],
        }
    )

    cfg = PreparationConfig(
        mode=PreparationMode.ASSISTED,
        target_column="target",
        approved_step_ids=[
            "drop_id_columns",
            "drop_constant_columns",
            "drop_leakage_columns",
            "handle_outliers",
            "scale_numeric_features",
            "encode_categorical_features",
        ],
        numeric_missing_strategy=MissingNumericStrategy.MEDIAN,
        categorical_missing_strategy=MissingCategoricalStrategy.MISSING_TOKEN,
        scaling_strategy=ScalingStrategy.STANDARD,
        encoding_strategy=EncodingStrategy.ONEHOT,
        outlier_strategy=OutlierStrategy.WINSORIZE,
    )
    bundle = DataPreparationEngine().prepare(train_df, eval_data=eval_df, config=cfg)

    # Original DataFrame strictly unmutated
    pd.testing.assert_frame_equal(raw, snapshot_before)
    assert "customer_id" not in bundle.feature_columns
    assert "constant_col" not in bundle.feature_columns
    assert "future_leak" not in bundle.feature_columns
    assert bundle.outcome.prepared_summary.missing_cell_count == 0
    assert bundle.outcome.prepared_summary.infinite_value_count == 0

    # Unknown category in eval_df encodes cleanly into known columns without crash
    eval_mat = np.asarray(bundle.eval_features, dtype=float)
    assert eval_mat.shape[1] == np.asarray(bundle.train_features, dtype=float).shape[1]
    assert np.all(np.isfinite(eval_mat))


def test_ordinal_encoding_handles_unseen_eval_categories_without_crash() -> None:
    train = pd.DataFrame(
        {"city": ["NYC", "LA", "NYC", "SF"], "x": [1.0, 2.0, 3.0, 4.0], "target": [0, 1, 0, 1]}
    )
    test = pd.DataFrame({"city": ["Tokyo", "LA"], "x": [5.0, 6.0], "target": [1, 0]})

    cfg = PreparationConfig(
        mode=PreparationMode.ASSISTED,
        target_column="target",
        encoding_strategy=EncodingStrategy.ORDINAL,
        approved_step_ids=["encode_categorical_features"],
    )
    bundle = DataPreparationEngine().prepare(train, eval_data=test, config=cfg)
    assert bundle.eval_data["city"].tolist()[0] == -1
    assert bundle.eval_data["city"].tolist()[1] >= 0


def test_leakage_isolation_fit_only_on_train_split() -> None:
    train = pd.DataFrame({"x": [10.0, 20.0, 30.0, np.nan], "target": [0, 1, 0, 1]})
    test = pd.DataFrame({"x": [10000.0, np.nan], "target": [1, 0]})

    cfg = PreparationConfig(
        mode=PreparationMode.AUTOMATIC,
        target_column="target",
        numeric_missing_strategy=MissingNumericStrategy.MEAN,
        scaling_strategy=ScalingStrategy.STANDARD,
        approved_step_ids=["scale_numeric_features"],
    )
    bundle = DataPreparationEngine().prepare(train, eval_data=test, config=cfg)
    # Train mean of [10, 20, 30] is 20.0; eval NaN gets 20.0 (not distorted by eval's 10000.0!)
    assert bundle.outcome.fitted_parameters["numeric_imputers"]["x"] == pytest.approx(20.0)
    assert bundle.outcome.fitted_parameters["scalers"]["x"]["center"] == pytest.approx(20.0)


def test_smote_and_resampling_forbidden_on_eval_split_and_restricted_to_train() -> None:
    rng = np.random.default_rng(7)
    train = pd.DataFrame(
        {
            "f1": rng.normal(size=40),
            "f2": rng.normal(size=40),
            "target": [0] * 35 + [1] * 5,
        }
    )
    eval_df = pd.DataFrame(
        {
            "f1": rng.normal(size=12),
            "f2": rng.normal(size=12),
            "target": [0] * 10 + [1] * 2,
        }
    )
    cfg = PreparationConfig(
        mode=PreparationMode.ASSISTED,
        target_column="target",
        imbalance_strategy=ImbalanceStrategy.SMOTE,
        approved_step_ids=["rebalance_train_classes"],
    )
    # Single eval-only call MUST block SMOTE
    eval_only = DataPreparationEngine().prepare(eval_df, config=cfg, split_role="eval")
    assert any(
        op.step_id == "rebalance_train_classes" and op.status == "blocked"
        for op in eval_only.outcome.operations
    )
    assert eval_only.outcome.prepared_summary.row_count == 12

    # Train + Eval call resamples ONLY train split, leaving eval untouched at 12 rows!
    both = DataPreparationEngine().prepare(train, eval_data=eval_df, config=cfg)
    assert both.outcome.prepared_summary.row_count == 70
    assert len(both.eval_data) == 12


def test_modes_manual_assisted_automatic_and_conflicting_duplicate_block() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, 1.0, 2.0, np.nan],
            "b": [10.0, 10.0, 20.0, 30.0],
            "const": [1, 1, 1, 1],
            "target": [0, 1, 0, 1],  # row 0 and 1 have identical features but conflicting labels!
        }
    )
    engine = DataPreparationEngine()

    manual = engine.prepare(
        df, config=PreparationConfig(mode=PreparationMode.MANUAL, target_column="target")
    )
    assert all(op.status != "applied" for op in manual.outcome.operations)
    assert manual.outcome.prepared_summary.missing_cell_count == 1

    auto = engine.prepare(
        df, config=PreparationConfig(mode=PreparationMode.AUTOMATIC, target_column="target")
    )
    assert auto.outcome.prepared_summary.missing_cell_count == 0
    assert "const" in auto.feature_columns  # Constant drop requires approval!
    # Conflicting labels must block deduplication silently
    assert any(
        op.step_id == "drop_exact_duplicates" and op.status == "blocked"
        for op in auto.outcome.operations
    )


def test_feature_count_mismatch_3_vs_4_features_and_pipeline_double_scaling_guard() -> None:
    X_train = np.array(
        [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0], [4.0, 5.0, 6.0, 7.0]]
    )
    y_train = np.array([0, 1, 0, 1])
    pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))]
    ).fit(X_train, y_train)

    # Exact 3 vs 4 features incompatibility
    df_3_feat = pd.DataFrame(
        {"f0": [1.0, 2.0], "f1": [2.0, 3.0], "f2": [3.0, 4.0], "target": [0, 1]}
    )
    compat_3v4 = DataPreparationEngine().check_compatibility(data=df_3_feat, model=pipe)
    assert compat_3v4.status == ModelCompatibilityStatus.INCOMPATIBLE
    assert compat_3v4.expected_feature_count == 4
    assert compat_3v4.actual_feature_count == 3
    assert compat_3v4.is_pipeline is True
    assert compat_3v4.has_internal_scaler is True

    # Double scaling & double encoding prevention on ColumnTransformer + Pipeline
    df_mixed = pd.DataFrame(
        {"num": [1.0, 2.0, 3.0, 4.0], "cat": ["a", "b", "a", "b"], "target": [0, 1, 0, 1]}
    )
    ct = ColumnTransformer(
        [
            ("num", StandardScaler(), ["num"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["cat"]),
        ]
    )
    mixed_pipe = Pipeline([("prep", ct), ("clf", LogisticRegression(random_state=42))]).fit(
        df_mixed[["num", "cat"]], df_mixed["target"]
    )
    res = DataPreparationEngine().prepare(
        df_mixed,
        model=mixed_pipe,
        config=PreparationConfig(
            mode=PreparationMode.ASSISTED,
            target_column="target",
            scaling_strategy=ScalingStrategy.STANDARD,
            encoding_strategy=EncodingStrategy.ONEHOT,
            approved_step_ids=["scale_numeric_features", "encode_categorical_features"],
        ),
    )
    assert any(
        op.step_id == "scale_numeric_features" and op.status == "blocked"
        for op in res.outcome.operations
    )
    assert any(
        op.step_id == "encode_categorical_features" and op.status == "blocked"
        for op in res.outcome.operations
    )


def test_feature_name_order_mismatch_and_problem_abc_separation() -> None:
    df_train = pd.DataFrame(
        {"alpha": [1.0, 2.0, 3.0, 4.0], "beta": [5.0, 6.0, 7.0, 8.0], "target": [0, 1, 0, 1]}
    )
    svc_no_proba = SVC(kernel="linear").fit(df_train[["alpha", "beta"]], df_train["target"])

    # Swapped column order + missing cell + SVM lacking predict_proba -> tests A, B, C cleanly!
    df_swapped = pd.DataFrame({"beta": [5.0, np.nan], "alpha": [1.0, 2.0], "target": [0, 1]})
    compat = DataPreparationEngine().check_compatibility(data=df_swapped, model=svc_no_proba)
    assert compat.status == ModelCompatibilityStatus.REQUIRES_PREPROCESSING
    assert compat.order_mismatch is True
    assert len(compat.data_quality_issues) >= 1  # Problem A: NaN
    assert len(compat.model_compatibility_issues) >= 1  # Problem B: order mismatch
    assert any(
        i.category == ProblemCategory.MODEL_LIMITATION for i in compat.model_limitations
    )  # Problem C

    # Missing required feature must stay INCOMPATIBLE and NEVER be fabricated
    df_missing_col = pd.DataFrame({"beta": [5.0, 6.0], "target": [0, 1]})
    compat_missing = DataPreparationEngine().check_compatibility(
        data=df_missing_col, model=svc_no_proba
    )
    assert compat_missing.status == ModelCompatibilityStatus.INCOMPATIBLE
    assert "alpha" in compat_missing.missing_required_features


def test_error_translator_and_rich_multi_metrics_and_exports(tmp_path: Path) -> None:
    err_3v4 = ErrorRecoveryTranslator.translate(
        "X has 3 features, but StandardScaler is expecting 4 features as input."
    )
    assert err_3v4.error_code == "FEATURE_COUNT_MISMATCH"
    assert err_3v4.problem_category == ProblemCategory.MODEL_COMPATIBILITY
    assert err_3v4.can_auto_repair is False

    err_xgb = ErrorRecoveryTranslator.translate("No module named 'xgboost'")
    assert err_xgb.error_code == "MISSING_OPTIONAL_DEPENDENCY"
    assert err_xgb.install_command == "pip install metriva-ai[xgboost]"

    err_nan = ErrorRecoveryTranslator.translate("Input X contains NaN.")
    assert err_nan.can_auto_repair is True
    assert err_nan.problem_category == ProblemCategory.DATA_QUALITY

    # Imbalanced task metric inference must NOT return accuracy-only
    _task, primary, extras = infer_task_and_metrics(y=[0] * 18 + [1] * 2, is_imbalanced=True)
    assert primary == "f1"
    assert {"roc_auc", "pr_auc", "balanced_accuracy", "mcc"}.issubset(set(extras))

    # Multi-format export preserving original untouched file
    src_csv = tmp_path / "original.csv"
    src_text = "x1,x2,target\n1,bad,0\n2,4,1\n3,6,0\n4,8,1\n"
    src_csv.write_text(src_text, encoding="utf-8")
    out_dir = tmp_path / "exports"

    for fmt in ("csv", "json", "npz", "npy"):
        bundle = DataPreparationEngine().prepare(
            pd.read_csv(src_csv),
            config=PreparationConfig(
                mode=PreparationMode.AUTOMATIC,
                target_column="target",
                export_format=fmt,
                export_dir=str(out_dir),
                random_seed=99,
            ),
            export_stem=f"prep_{fmt}",
        )
        assert Path(bundle.outcome.exported_paths["dataset"]).exists()
        assert Path(bundle.outcome.exported_paths["metadata"]).exists()
        meta = json.loads(
            Path(bundle.outcome.exported_paths["metadata"]).read_text(encoding="utf-8")
        )
        assert meta["random_seed"] == 99

    assert src_csv.read_text(encoding="utf-8") == src_text


def test_time_series_sorting_regression_and_vision_domains() -> None:
    # Unsorted timestamps sorted chronologically without cross-split leak
    ts_df = pd.DataFrame(
        {
            "timestamp": ["2025-01-03", "2025-01-01", "2025-01-02", "2025-01-04"],
            "val": [30.0, 10.0, np.nan, 40.0],
            "target": [3.0, 1.0, 2.0, 4.0],
        }
    )
    ts_res = DataPreparationEngine().prepare(
        ts_df,
        config=PreparationConfig(
            mode=PreparationMode.AUTOMATIC,
            domain="time_series",
            time_column="timestamp",
            target_column="target",
            sort_by_time=True,
        ),
    )
    assert ts_res.train_data["timestamp"].tolist() == [
        "2025-01-01",
        "2025-01-02",
        "2025-01-03",
        "2025-01-04",
    ]
    assert ts_res.outcome.prepared_summary.missing_cell_count == 0

    # Regression scaling + Ridge sanity
    reg_df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, np.nan, 4.0],
            "x2": [100.0, 200.0, 300.0, 400.0],
            "target": [10.0, 20.0, 30.0, 40.0],
        }
    )
    ridge = Ridge().fit(
        [[1.0, 100.0], [2.0, 200.0], [3.0, 300.0], [4.0, 400.0]], [10.0, 20.0, 30.0, 40.0]
    )
    reg_res = DataPreparationEngine().prepare(
        reg_df,
        model=ridge,
        config=PreparationConfig(mode=PreparationMode.AUTOMATIC, target_column="target"),
    )
    assert reg_res.outcome.compatibility_after is not None
    assert reg_res.outcome.compatibility_after.ready_for_audit is True

    # Vision flattened tensor numeric array sanity (no NaNs/Infs after prep)
    img_X = np.array([[[0.0, 255.0], [128.0, np.nan]], [[64.0, 192.0], [10.0, 20.0]]])
    img_y = np.array([0, 1])
    vis_res = DataPreparationEngine().prepare(
        img_X,
        target=img_y,
        config=PreparationConfig(mode=PreparationMode.AUTOMATIC, domain="vision"),
    )
    assert vis_res.outcome.prepared_summary.missing_cell_count == 0
    _ = (RandomForestClassifier, TransformationSafety)
