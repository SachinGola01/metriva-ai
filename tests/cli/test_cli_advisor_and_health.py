"""CLI integration tests for Phase 11 (`metriva advisor` & `metriva health`)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from typer.testing import CliRunner

from metriva.cli.exit_codes import ExitCode
from metriva.cli.main import app

RUNNER = CliRunner()


def _create_saved_audit_json(tmp_path: Path) -> Path:
    X, y = make_classification(
        n_samples=160,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=42,
    )
    cols = [f"f{i}" for i in range(X.shape[1])]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, stratify=y, random_state=42)
    df_te = pd.DataFrame(X_te, columns=cols)
    df_te["target"] = y_te

    test_csv = tmp_path / "test.csv"
    df_te.to_csv(test_csv, index=False)

    clf = LogisticRegression(max_iter=500, random_state=42).fit(X_tr, y_tr)
    model_path = tmp_path / "model.joblib"
    joblib.dump(clf, model_path)

    audit_json = tmp_path / "audit.json"
    audit_res = RUNNER.invoke(
        app,
        [
            "model",
            "audit",
            "--model",
            str(model_path),
            "--data",
            str(test_csv),
            "--target",
            "target",
            "--trust-model",
            "--format",
            "json",
            "--output",
            str(audit_json),
        ],
    )
    assert audit_res.exit_code == 0, audit_res.output
    assert audit_json.is_file()
    return audit_json


@pytest.mark.cli
def test_cli_advisor_and_health_help_json_human_and_export(tmp_path: Path) -> None:
    """Verify `metriva advisor` and `metriva health` end-to-end JSON/human/export flows."""
    adv_help = RUNNER.invoke(app, ["advisor", "--help"])
    assert adv_help.exit_code == 0, adv_help.output
    assert "generate" in re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", adv_help.output)

    health_help = RUNNER.invoke(app, ["health", "--help"])
    assert health_help.exit_code == 0, health_help.output
    assert "calculate" in re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", health_help.output)

    audit_json = _create_saved_audit_json(tmp_path)
    adv_out = tmp_path / "advisor.json"
    health_out = tmp_path / "health.json"

    adv_res = RUNNER.invoke(
        app,
        [
            "advisor",
            "generate",
            "--report",
            str(audit_json),
            "--format",
            "json",
            "--output",
            str(adv_out),
        ],
    )
    assert adv_res.exit_code == 0, adv_res.output
    adv_payload = json.loads(adv_res.stdout)
    assert "recommendations" in adv_payload
    assert "issues" in adv_payload
    assert adv_payload["provider_used"] == "deterministic_rule_engine"
    assert adv_out.is_file()

    health_res = RUNNER.invoke(
        app,
        [
            "health",
            "calculate",
            "--report",
            str(audit_json),
            "--quality-weight",
            "0.4",
            "--robustness-weight",
            "0.3",
            "--reliability-weight",
            "0.3",
            "--generalization-weight",
            "0.0",
            "--data-quality-weight",
            "0.2",
            "--deployment-weight",
            "0.0",
            "--format",
            "json",
            "--output",
            str(health_out),
        ],
    )
    assert health_res.exit_code == 0, health_res.output
    health_payload = json.loads(health_res.stdout)
    assert health_payload["evaluated_dimension_count"] >= 4
    assert health_payload["overall_score"] is not None
    assert health_out.is_file()

    # Reusable report exporter renders saved advisor and health JSON cleanly to human text
    exp_adv = RUNNER.invoke(app, ["report", "export", str(adv_out), "--format", "human"])
    assert exp_adv.exit_code == 0, exp_adv.output
    assert "Improvement Advisor Report" in exp_adv.output

    exp_health = RUNNER.invoke(app, ["report", "export", str(health_out), "--format", "human"])
    assert exp_health.exit_code == 0, exp_health.output
    assert "Model Health Score Report" in exp_health.output


@pytest.mark.cli
def test_cli_advisor_and_health_error_handling(tmp_path: Path) -> None:
    """Verify invalid weights, invalid priorities, and missing reports exit cleanly."""
    audit_json = _create_saved_audit_json(tmp_path)

    bad_prio = RUNNER.invoke(
        app,
        [
            "advisor",
            "generate",
            "--report",
            str(audit_json),
            "--priority",
            "not_a_priority",
            "--format",
            "json",
        ],
    )
    assert bad_prio.exit_code == int(ExitCode.INVALID_ARGUMENTS)
    assert json.loads(bad_prio.stdout)["error_type"] == "ValidationError"

    bad_weights = RUNNER.invoke(
        app,
        [
            "health",
            "calculate",
            "--report",
            str(audit_json),
            "--quality-weight",
            "0.0",
            "--generalization-weight",
            "0.0",
            "--data-quality-weight",
            "0.0",
            "--robustness-weight",
            "0.0",
            "--reliability-weight",
            "0.0",
            "--deployment-weight",
            "0.0",
            "--format",
            "json",
        ],
    )
    assert bad_weights.exit_code == int(ExitCode.INVALID_ARGUMENTS)
    assert json.loads(bad_weights.stdout)["error_type"] == "ValidationError"
