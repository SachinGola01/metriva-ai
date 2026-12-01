"""CLI integration tests for Phase 13 (`metriva deployment assess`)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

from metriva.cli.exit_codes import ExitCode
from metriva.cli.main import app

RUNNER = CliRunner()


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)


def _create_cli_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    X, y = make_classification(
        n_samples=64,
        n_features=5,
        n_informative=3,
        random_state=42,
    )
    cols = [f"f{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    clf = LogisticRegression(max_iter=300, random_state=42).fit(X, y)
    model_path = tmp_path / "clf.joblib"
    joblib.dump(clf, model_path)
    return model_path, csv_path


@pytest.mark.cli
def test_cli_deployment_help_and_trust_model_guard(tmp_path: Path) -> None:
    """Verify help output and safe refusal on untrusted artifact without --trust-model."""
    help_top = RUNNER.invoke(app, ["deployment", "--help"])
    assert help_top.exit_code == 0, help_top.output
    assert "assess" in _strip_ansi(help_top.output)

    help_assess = RUNNER.invoke(app, ["deployment", "assess", "--help"])
    assert help_assess.exit_code == 0, help_assess.output
    plain = _strip_ansi(help_assess.output)
    assert "--trust-model" in plain
    assert "--max-p95" in plain
    assert "--concurrency" in plain

    model_path, csv_path = _create_cli_fixtures(tmp_path)
    refused = RUNNER.invoke(
        app,
        [
            "deployment",
            "assess",
            "--model",
            str(model_path),
            "--data",
            str(csv_path),
            "--target",
            "target",
        ],
    )
    assert refused.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)


@pytest.mark.cli
def test_cli_deployment_assess_json_html_concurrency_and_fail_flag(tmp_path: Path) -> None:
    """Verify CLI JSON/HTML outputs, concurrency flags, and --fail-on-not-ready behavior."""
    model_path, csv_path = _create_cli_fixtures(tmp_path)
    out_json = tmp_path / "deployment.json"

    res_ok = RUNNER.invoke(
        app,
        [
            "deployment",
            "assess",
            "--model",
            str(model_path),
            "--data",
            str(csv_path),
            "--target",
            "target",
            "--trust-model",
            "--batch-sizes",
            "1,8,16",
            "--warmup-iterations",
            "1",
            "--measured-iterations",
            "5",
            "--concurrency",
            "--workers",
            "2",
            "--requests",
            "6",
            "--max-model-size-mb",
            "25.0",
            "--format",
            "json",
            "--output",
            str(out_json),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["readiness_status"] in ("ready", "ready_with_warnings")
    assert payload["concurrency"]["executed"] is True
    assert payload["concurrency"]["completed_requests"] == 6
    assert payload["batch_sweep"]["tested_batch_sizes"] == [1, 8, 16]

    out_html = tmp_path / "deployment.html"
    res_html = RUNNER.invoke(
        app,
        [
            "deployment",
            "assess",
            "--model",
            str(model_path),
            "--data",
            str(csv_path),
            "--target",
            "target",
            "--trust-model",
            "--batch-sizes",
            "1,8",
            "--format",
            "html",
            "--output",
            str(out_html),
        ],
    )
    assert res_html.exit_code == 0, res_html.output
    assert "Deployment Readiness Diagnosis" in out_html.read_text(encoding="utf-8")

    # Force hard failure via impossible model size gate + --fail-on-not-ready -> ExitCode 5
    res_fail = RUNNER.invoke(
        app,
        [
            "deployment",
            "assess",
            "--model",
            str(model_path),
            "--data",
            str(csv_path),
            "--target",
            "target",
            "--trust-model",
            "--batch-sizes",
            "1,8",
            "--max-model-size-mb",
            "0.0000001",
            "--fail-on-not-ready",
        ],
    )
    assert res_fail.exit_code == int(ExitCode.FINDINGS_ATTENTION)
