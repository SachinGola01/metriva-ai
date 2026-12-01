"""Tests for CLI `data` and `model` command suites including security and exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

from metriva.cli.exit_codes import ExitCode
from metriva.cli.main import app

RUNNER = CliRunner()


def _write_classification_artifacts(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path]:
    """Create deterministic train CSV, shifted CSV, clean LogisticRegression joblib & dummy pkl."""
    rng = np.random.default_rng(42)
    n = 60
    df_ref = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": rng.normal(5.0, 1.0, size=n),
        }
    )
    df_ref["target"] = (df_ref["f1"] > 0.0).astype(int)

    df_cur = pd.DataFrame(
        {
            "f1": rng.normal(2.0, 1.0, size=n),
            "f2": rng.normal(5.0, 1.0, size=n),
        }
    )
    df_cur["target"] = (df_cur["f1"] < 1.5).astype(int)

    ref_csv = tmp_path / "ref.csv"
    cur_csv = tmp_path / "cur.csv"
    df_ref.to_csv(ref_csv, index=False)
    df_cur.to_csv(cur_csv, index=False)

    model = LogisticRegression(random_state=42).fit(df_ref[["f1", "f2"]], df_ref["target"])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    untrusted_pkl = tmp_path / "untrusted.pkl"
    untrusted_pkl.write_bytes(b"\x80\x04\x95malformed_untrusted_payload")

    return ref_csv, cur_csv, model_path, untrusted_pkl


@pytest.mark.cli
def test_cli_data_audit_csv_edge_cases_immutability_and_findings(tmp_path: Path) -> None:
    """Verify `metriva data audit` across valid CSV, missing target, empty CSV, bad extension."""
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 1.0, np.nan, 2.0],
            "dup": [1.0, 2.0, 3.0, 1.0, np.nan, 2.0],
            "target": [0, 1, 1, 0, 0, 1],
        }
    )
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)
    orig_bytes = csv_path.read_bytes()

    ok_res = RUNNER.invoke(
        app,
        ["data", "audit", str(csv_path), "--target", "target", "--format", "json"],
    )
    assert ok_res.exit_code == int(ExitCode.SUCCESS), ok_res.output
    payload = json.loads(ok_res.output)
    assert payload["profile"]["row_count"] == 6
    assert payload["profile"]["column_count"] == 2
    assert payload["score"]["overall_score"] >= 0.0
    # Source dataset file must never be mutated
    assert csv_path.read_bytes() == orig_bytes

    # Identical column triggers duplicate/high finding -> --fail-on-findings exits with code 5
    fail_res = RUNNER.invoke(
        app,
        [
            "data",
            "audit",
            str(csv_path),
            "--target",
            "target",
            "--format",
            "json",
            "--fail-on-findings",
        ],
    )
    assert fail_res.exit_code == int(ExitCode.FINDINGS_ATTENTION)

    # Missing target column -> exit code 4
    miss_target = RUNNER.invoke(
        app,
        ["data", "audit", str(csv_path), "--target", "nonexistent", "--format", "json"],
    )
    assert miss_target.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)

    # Header-only 0-row CSV produces valid critical empty-dataset finding cleanly
    header_empty = tmp_path / "empty_rows.csv"
    header_empty.write_text("x,target\n", encoding="utf-8")
    emp_res = RUNNER.invoke(app, ["data", "audit", str(header_empty), "--format", "json"])
    assert emp_res.exit_code == int(ExitCode.SUCCESS), emp_res.output
    assert json.loads(emp_res.output)["profile"]["row_count"] == 0

    # Unsupported file extension -> exit code 4
    bad_ext = tmp_path / "data.xlsx"
    bad_ext.write_text("dummy", encoding="utf-8")
    ext_res = RUNNER.invoke(app, ["data", "audit", str(bad_ext), "--format", "json"])
    assert ext_res.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)

    # Missing file -> exit code 4
    missing_file = RUNNER.invoke(app, ["data", "audit", str(tmp_path / "nope.csv")])
    assert missing_file.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)


@pytest.mark.cli
def test_cli_model_inspect_and_security_guards(tmp_path: Path) -> None:
    """Verify safe non-deserializing inspect and refusal to load untrusted artifacts by default."""
    ref_csv, _, _, untrusted_pkl = _write_classification_artifacts(tmp_path)

    # Inspecting an untrusted malformed pickle must succeed safely without running pickle.load
    insp = RUNNER.invoke(app, ["model", "inspect", str(untrusted_pkl), "--format", "json"])
    assert insp.exit_code == int(ExitCode.SUCCESS), insp.output
    data = json.loads(insp.output)
    assert data["detected_format"] == "pickle"
    assert data["requires_trust_opt_in"] is True

    # Missing artifact path -> exit code 4
    miss_insp = RUNNER.invoke(
        app, ["model", "inspect", str(tmp_path / "missing.pkl"), "--format", "json"]
    )
    assert miss_insp.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)

    # Attempting to evaluate a pickle/joblib artifact WITHOUT --trust-model is blocked (code 4)
    blocked = RUNNER.invoke(
        app,
        [
            "model",
            "evaluate",
            "--model",
            str(untrusted_pkl),
            "--data",
            str(ref_csv),
            "--target",
            "target",
            "--format",
            "json",
        ],
    )
    assert blocked.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)
    err_payload = json.loads(blocked.output)
    assert err_payload["error_type"] == "SecurityError"


@pytest.mark.cli
def test_cli_model_evaluate_robustness_perturbation_drift_explain_test_audit(
    tmp_path: Path,
) -> None:
    """End-to-end verification of all CLI model commands on a saved trusted sklearn model."""
    ref_csv, cur_csv, model_path, _ = _write_classification_artifacts(tmp_path)

    # 1. evaluate
    eval_res = RUNNER.invoke(
        app,
        [
            "model",
            "evaluate",
            "--model",
            str(model_path),
            "--data",
            str(ref_csv),
            "--target",
            "target",
            "--task-type",
            "binary_classification",
            "--metric",
            "accuracy",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert eval_res.exit_code == 0, eval_res.output
    assert json.loads(eval_res.stdout)["metrics"]["accuracy"] > 0.85

    # 2. robustness
    rob_res = RUNNER.invoke(
        app,
        [
            "model",
            "robustness",
            "--model",
            str(model_path),
            "--data",
            str(ref_csv),
            "--target",
            "target",
            "--task-type",
            "binary_classification",
            "--intensity",
            "0.1",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert rob_res.exit_code == 0, rob_res.output
    assert json.loads(rob_res.stdout)["score"]["overall_score"] >= 0.0

    # 3. perturbation
    pert_res = RUNNER.invoke(
        app,
        [
            "model",
            "perturbation",
            "--model",
            str(model_path),
            "--data",
            str(ref_csv),
            "--target",
            "target",
            "--intensity",
            "0.2",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert pert_res.exit_code == 0, pert_res.output
    assert json.loads(pert_res.stdout)["most_sensitive_features"][0] == "f1"

    # 4. drift
    drift_res = RUNNER.invoke(
        app,
        [
            "model",
            "drift",
            "--reference",
            str(ref_csv),
            "--current",
            str(cur_csv),
            "--model",
            str(model_path),
            "--target",
            "target",
            "--task-type",
            "binary_classification",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert drift_res.exit_code == 0, drift_res.output
    drift_data = json.loads(drift_res.stdout)
    assert "f1" in drift_data["data_drift"]["drifted_features"]
    assert drift_data["concept_drift"]["concept_drift_suspected"] is True

    # 5. explain
    exp_res = RUNNER.invoke(
        app,
        [
            "model",
            "explain",
            "--model",
            str(model_path),
            "--data",
            str(ref_csv),
            "--target",
            "target",
            "--task-type",
            "binary_classification",
            "--n-repeats",
            "3",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert json.loads(exp_res.stdout)["global_importances"][0]["feature"] == "f1"

    # 6. test (unified AdvancedTestingEngine)
    test_res = RUNNER.invoke(
        app,
        [
            "model",
            "test",
            "--model",
            str(model_path),
            "--data",
            str(ref_csv),
            "--target",
            "target",
            "--current",
            str(cur_csv),
            "--task-type",
            "binary_classification",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert test_res.exit_code == 0, test_res.output
    assert json.loads(test_res.stdout)["check_statuses"]["drift"] == "completed"

    # 7. audit (unified audit_model + write JSON file)
    audit_out = tmp_path / "audit.json"
    audit_res = RUNNER.invoke(
        app,
        [
            "model",
            "audit",
            "--model",
            str(model_path),
            "--data",
            str(ref_csv),
            "--target",
            "target",
            "--current",
            str(cur_csv),
            "--task-type",
            "binary_classification",
            "--trust-model",
            "--format",
            "json",
            "--output",
            str(audit_out),
        ],
    )
    assert audit_res.exit_code == 0, audit_res.output
    assert audit_out.is_file()
    assert json.loads(audit_out.read_text(encoding="utf-8"))["scores"]["robustness_score"] >= 0.0
