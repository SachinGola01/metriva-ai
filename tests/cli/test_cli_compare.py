"""CLI integration, JSON output, security guard, and exit-code tests for Phase 10."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import joblib
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from typer.testing import CliRunner

from metriva.cli.exit_codes import ExitCode
from metriva.cli.main import app

RUNNER = CliRunner()


def _prepare_cli_artifacts(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    X, y = make_classification(
        n_samples=200,
        n_features=8,
        n_informative=4,
        n_redundant=1,
        random_state=42,
    )
    cols = [f"f{i}" for i in range(X.shape[1])]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, stratify=y, random_state=42)

    df_tr = __import__("pandas").DataFrame(X_tr, columns=cols)
    df_tr["target"] = y_tr
    df_te = __import__("pandas").DataFrame(X_te, columns=cols)
    df_te["target"] = y_te

    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    df_tr.to_csv(train_csv, index=False)
    df_te.to_csv(test_csv, index=False)

    lr = LogisticRegression(max_iter=500, random_state=42).fit(df_tr[cols], y_tr)
    rf = RandomForestClassifier(
        n_estimators=20, max_depth=5, random_state=42
    ).fit(df_tr[cols], y_tr)

    lr_path = tmp_path / "logistic_regression.joblib"
    rf_path = tmp_path / "random_forest.joblib"
    joblib.dump(lr, lr_path)
    joblib.dump(rf, rf_path)

    pkl_path = tmp_path / "untrusted.pkl"
    with pkl_path.open("wb") as handle:
        pickle.dump(lr, handle)

    return train_csv, test_csv, lr_path, rf_path, pkl_path


@pytest.mark.cli
def test_cli_compare_help_json_report_export_and_constraints(tmp_path: Path) -> None:
    """Verify `metriva compare --help`, `metriva compare models`, JSON output, and export."""
    root_help = RUNNER.invoke(app, ["compare", "--help"])
    assert root_help.exit_code == 0, root_help.output
    clean_root = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", root_help.output)
    assert "models" in clean_root

    sub_help = RUNNER.invoke(app, ["compare", "models", "--help"])
    assert sub_help.exit_code == 0, sub_help.output
    clean_sub = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", sub_help.output)
    assert "--model" in clean_sub
    assert "--test-data" in clean_sub
    assert "--trust-model" in clean_sub

    train_csv, test_csv, lr_path, rf_path, _ = _prepare_cli_artifacts(tmp_path)
    out_json = tmp_path / "comparison.json"

    res = RUNNER.invoke(
        app,
        [
            "compare",
            "models",
            "--model",
            f"lr={lr_path}",
            "--model",
            f"rf={rf_path}",
            "--train-data",
            str(train_csv),
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--warmup-iterations",
            "1",
            "--benchmark-iterations",
            "5",
            "--trust-model",
            "--format",
            "json",
            "--output",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["task_type"] == "binary_classification"
    assert payload["recommendation"]["status"] == "recommended"
    assert len(payload["ranking"]) == 2
    assert payload["models"]["lr"]["benchmark"]["resources"]["artifact_size_bytes"] > 0
    assert out_json.is_file()

    # Reusable report exporter renders saved comparison JSON to human text
    human_exp = RUNNER.invoke(app, ["report", "export", str(out_json), "--format", "human"])
    assert human_exp.exit_code == 0, human_exp.output
    assert "Model Comparison Report" in human_exp.output
    assert "Ranking:" in human_exp.output

    # Impossible hard constraint + --fail-on-findings exits with ExitCode.FINDINGS_ATTENTION (5)
    no_elig = RUNNER.invoke(
        app,
        [
            "compare",
            "models",
            "--model",
            f"lr={lr_path}",
            "--model",
            f"rf={rf_path}",
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--no-generalization",
            "--no-robustness",
            "--no-benchmark",
            "--min-accuracy",
            "0.9999",
            "--trust-model",
            "--fail-on-findings",
            "--format",
            "json",
        ],
    )
    assert no_elig.exit_code == int(ExitCode.FINDINGS_ATTENTION)
    assert json.loads(no_elig.stdout)["recommendation"]["status"] == "no_eligible_winner"


@pytest.mark.cli
def test_cli_compare_security_guard_and_validation_errors(tmp_path: Path) -> None:
    """Verify untrusted pickle refusal (exit 4) and <2 models error handling."""
    _, test_csv, lr_path, _, pkl_path = _prepare_cli_artifacts(tmp_path)

    blocked = RUNNER.invoke(
        app,
        [
            "compare",
            "models",
            "--model",
            f"lr={pkl_path}",
            "--model",
            f"lr2={lr_path}",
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

    only_one = RUNNER.invoke(
        app,
        [
            "compare",
            "models",
            "--model",
            f"lr={lr_path}",
            "--test-data",
            str(test_csv),
            "--target",
            "target",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert only_one.exit_code == int(ExitCode.INVALID_ARGUMENTS)
    assert json.loads(only_one.stdout)["error_type"] == "ValidationError"
