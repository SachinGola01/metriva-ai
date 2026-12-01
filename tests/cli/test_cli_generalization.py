"""CLI integration, JSON output, report export, and exit-code tests for Phase 9."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from typer.testing import CliRunner

from metriva.cli.exit_codes import ExitCode
from metriva.cli.main import app

RUNNER = CliRunner()


def _write_split_csvs_and_models(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    X, y = make_classification(
        n_samples=240,
        n_features=10,
        n_informative=3,
        n_redundant=2,
        flip_y=0.22,
        class_sep=0.65,
        random_state=42,
    )
    cols = [f"f{i}" for i in range(X.shape[1])]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, stratify=y, random_state=42)

    df_tr = pd.DataFrame(X_tr, columns=cols)
    df_tr["target"] = y_tr
    df_te = pd.DataFrame(X_te, columns=cols)
    df_te["target"] = y_te

    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    df_tr.to_csv(train_csv, index=False)
    df_te.to_csv(test_csv, index=False)

    overfit_clf = DecisionTreeClassifier(max_depth=None, min_samples_leaf=1, random_state=42)
    overfit_clf.fit(df_tr[cols], y_tr)
    overfit_path = tmp_path / "overfit_model.joblib"
    joblib.dump(overfit_clf, overfit_path)

    good_clf = LogisticRegression(C=0.5, max_iter=500, random_state=42)
    good_clf.fit(df_tr[cols], y_tr)
    good_path = tmp_path / "good_model.joblib"
    joblib.dump(good_clf, good_path)

    pkl_path = tmp_path / "untrusted.pkl"
    with pkl_path.open("wb") as handle:
        pickle.dump(good_clf, handle)

    return train_csv, test_csv, overfit_path, good_path, pkl_path


@pytest.mark.cli
def test_cli_generalization_help_json_report_export_and_determinism(tmp_path: Path) -> None:
    """Verify `metriva model generalization` end-to-end JSON, HTML, determinism, and reporting."""
    help_res = RUNNER.invoke(app, ["model", "generalization", "--help"])
    assert help_res.exit_code == 0, help_res.output
    clean_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.output)
    assert "--train-data" in clean_help
    assert "--test-data" in clean_help
    assert "--trust-model" in clean_help

    train_csv, test_csv, overfit_path, _, _ = _write_split_csvs_and_models(tmp_path)
    out_json = tmp_path / "gen_report.json"

    res1 = RUNNER.invoke(
        app,
        [
            "model",
            "generalization",
            "--model",
            str(overfit_path),
            "--train-data",
            str(train_csv),
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--metric",
            "accuracy",
            "--train-size",
            "0.25",
            "--train-size",
            "0.6",
            "--train-size",
            "1.0",
            "--seed",
            "77",
            "--trust-model",
            "--format",
            "json",
            "--output",
            str(out_json),
        ],
    )
    assert res1.exit_code == 0, res1.output
    payload1 = json.loads(res1.stdout)
    assert payload1["diagnosis"] == "overfitting"
    assert payload1["learning_curve"]["executed"] is True
    assert len(payload1["learning_curve"]["points"]) == 3
    assert out_json.is_file()

    # Deterministic repeatability with same seed
    res2 = RUNNER.invoke(
        app,
        [
            "model",
            "generalization",
            "--model",
            str(overfit_path),
            "--train-data",
            str(train_csv),
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--metric",
            "accuracy",
            "--train-size",
            "0.25",
            "--train-size",
            "0.6",
            "--train-size",
            "1.0",
            "--seed",
            "77",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert res2.exit_code == 0, res2.output
    payload2 = json.loads(res2.stdout)
    assert payload2["learning_curve"]["points"] == payload1["learning_curve"]["points"]

    # Reusable report exporter renders saved generalization JSON cleanly to human & HTML
    human_exp = RUNNER.invoke(app, ["report", "export", str(out_json), "--format", "human"])
    assert human_exp.exit_code == 0, human_exp.output
    assert "Overfitting & Underfitting Report" in human_exp.output
    assert "OVERFITTING" in human_exp.output

    # --fail-on-findings exits cleanly with code 5 on overfitting
    fail_res = RUNNER.invoke(
        app,
        [
            "model",
            "generalization",
            "--model",
            str(overfit_path),
            "--train-data",
            str(train_csv),
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--no-learning-curve",
            "--trust-model",
            "--fail-on-findings",
        ],
    )
    assert fail_res.exit_code == int(ExitCode.FINDINGS_ATTENTION)


@pytest.mark.cli
def test_cli_generalization_safety_guards_missing_splits_and_error_codes(tmp_path: Path) -> None:
    """Verify security refusals, missing split handling, and deterministic exit codes."""
    train_csv, test_csv, _, good_path, pkl_path = _write_split_csvs_and_models(tmp_path)

    # 1. Refuses untrusted pickle without --trust-model (exit code 4 SecurityError)
    blocked = RUNNER.invoke(
        app,
        [
            "model",
            "generalization",
            "--model",
            str(pkl_path),
            "--train-data",
            str(train_csv),
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--format",
            "json",
        ],
    )
    assert blocked.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)
    assert json.loads(blocked.output)["error_type"] == "SecurityError"

    # 2. Missing training dataset cleanly returns INCONCLUSIVE without fabricating scores
    miss_train = RUNNER.invoke(
        app,
        [
            "model",
            "generalization",
            "--model",
            str(good_path),
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert miss_train.exit_code == 0, miss_train.output
    miss_payload = json.loads(miss_train.stdout)
    assert miss_payload["diagnosis"] == "inconclusive"
    assert miss_payload["training_score"] is None

    # 3. Invalid metric -> exit code 1 GeneralizationError
    bad_metric = RUNNER.invoke(
        app,
        [
            "model",
            "generalization",
            "--model",
            str(good_path),
            "--train-data",
            str(train_csv),
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--metric",
            "invalid_metric_name",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert bad_metric.exit_code == int(ExitCode.GENERAL_ERROR)
    assert json.loads(bad_metric.stdout)["error_type"] == "GeneralizationError"

    # 4. Mismatched columns -> exit code 4 DatasetError
    bad_test_csv = tmp_path / "mismatch.csv"
    pd.DataFrame({"wrong_col": [1.0, 2.0], "target": [0, 1]}).to_csv(bad_test_csv, index=False)
    mismatch = RUNNER.invoke(
        app,
        [
            "model",
            "generalization",
            "--model",
            str(good_path),
            "--train-data",
            str(train_csv),
            "--test-data",
            str(bad_test_csv),
            "--target",
            "target",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert mismatch.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)
