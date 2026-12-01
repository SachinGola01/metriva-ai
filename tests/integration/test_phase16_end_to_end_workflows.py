"""Phase 16 End-to-End integration tests covering Workflows A-E and cross-surface parity."""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from typer.testing import CliRunner
from web.backend.app import BackendSettings, create_backend_app

import metriva
from metriva.cli.main import app as cli_app
from metriva.local_agent import LocalAgentConfig, LocalAgentExecutor
from metriva.sdk import DeploymentConfig, MetrivaClient

RUNNER = CliRunner()


def _make_classification_fixture(
    root: Path,
) -> tuple[LogisticRegression, RandomForestClassifier, Path, Path, Path, pd.DataFrame]:
    rng = np.random.default_rng(101)
    n = 80
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.5, 1.2, size=n)
    y = ((0.9 * x1 + 0.4 * x2) > 0.1).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    ds_path = root / "clf_eval.csv"
    df.to_csv(ds_path, index=False)

    X_arr = df[["x1", "x2"]].to_numpy()
    lr = LogisticRegression(random_state=101).fit(X_arr, y)
    rf = RandomForestClassifier(n_estimators=12, random_state=101).fit(X_arr, y)
    lr_path = root / "lr_clf.joblib"
    rf_path = root / "rf_clf.joblib"
    joblib.dump(lr, lr_path)
    joblib.dump(rf, rf_path)
    return lr, rf, lr_path, rf_path, ds_path, df


@pytest.mark.integration
@pytest.mark.sdk
def test_workflow_a_python_sdk_full_lifecycle_and_non_mutation(tmp_path: Path) -> None:
    """Verify Workflow A end-to-end via Python SDK without mutating user models/data."""
    lr, _, lr_path, _, _, df = _make_classification_fixture(tmp_path)
    X_cls = df[["x1", "x2"]].to_numpy(copy=True)
    X_snapshot = X_cls.copy()
    y_cls = df["target"].to_numpy(copy=True)
    y_snapshot = y_cls.copy()
    coef_snapshot = lr.coef_.copy()

    # Regression fixture
    rng = np.random.default_rng(7)
    X_reg = rng.normal(0.0, 1.0, size=(60, 3))
    y_reg = 2.0 * X_reg[:, 0] - 0.5 * X_reg[:, 1] + rng.normal(0.0, 0.1, size=60)
    reg = Ridge(random_state=7).fit(X_reg, y_reg)

    with MetrivaClient(overrides={"evaluation": {"random_seed": 42}}) as client:
        meta = client.inspect_artifact(lr_path)
        assert meta.exists is True
        assert meta.requires_trust_opt_in is True

        adapter = client.load_model(lr)
        assert adapter.framework.value == "scikit_learn"

        eval_cls = client.evaluate_model(
            adapter,
            X_cls,
            y_cls,
            task_type="binary_classification",
            primary_metric="accuracy",
        )
        assert 0.0 <= eval_cls.metrics["accuracy"] <= 1.0

        eval_reg = client.evaluate_model(
            reg,
            X_reg,
            y_reg,
            task_type="regression",
            primary_metric="rmse",
        )
        assert eval_reg.metrics["rmse"] >= 0.0

        dq = client.audit_data_quality(X_cls, target=y_cls, feature_names=("x1", "x2"))
        assert dq.score.overall_score >= 0.0

        rob = client.run_robustness_test(adapter, X_cls, y_cls)
        assert 0.0 <= rob.score.overall_score <= 100.0

        drift = client.detect_model_drift(X_cls[:40], X_cls[40:], model=adapter)
        assert len(drift.data_drift.feature_results) == 2

        exp = client.explain_model(adapter, X_cls, y=y_cls, feature_names=("x1", "x2"))
        assert len(exp.global_importances) == 2

        audit = client.audit_model(
            adapter,
            X_cls,
            y=y_cls,
            X_reference=X_cls[:40],
            y_reference=y_cls[:40],
            X_current=X_cls[40:],
            y_current=y_cls[40:],
            task_type="binary_classification",
            primary_metric="accuracy",
            feature_names=("x1", "x2"),
            include_advisor=True,
            include_health=True,
        )
        assert audit.health is not None
        assert audit.health.overall_score is not None
        assert audit.advisor is not None

        dep = client.assess_deployment(
            adapter,
            X_cls,
            config=DeploymentConfig(),
            artifact_path=lr_path,
            model_name="lr_cls",
        )
        assert dep.readiness_status is not None

        structured = metriva.build_report(audit)
        json_out = tmp_path / "sdk_audit.json"
        html_out = tmp_path / "sdk_audit.html"
        csv_out = tmp_path / "sdk_audit.csv"
        metriva.export_report(structured, json_out, format="json", overwrite=True)
        metriva.export_report(structured, html_out, format="html", overwrite=True)
        metriva.export_report(structured, csv_out, format="csv", overwrite=True)
        assert json.loads(json_out.read_text(encoding="utf-8"))["executive_summary"]
        assert "<html" in html_out.read_text(encoding="utf-8").lower()
        assert csv_out.is_file()

    # Non-mutation contract
    np.testing.assert_array_equal(X_cls, X_snapshot)
    np.testing.assert_array_equal(y_cls, y_snapshot)
    np.testing.assert_array_equal(lr.coef_, coef_snapshot)


@pytest.mark.integration
@pytest.mark.cli
def test_workflow_b_cli_commands_and_invalid_inputs(tmp_path: Path) -> None:
    """Verify Workflow B across all documented CLI commands + invalid input errors."""
    _, _, lr_path, rf_path, ds_path, _ = _make_classification_fixture(tmp_path)

    audit_json = tmp_path / "cli_audit.json"
    res_audit = RUNNER.invoke(
        cli_app,
        [
            "model",
            "audit",
            "--model",
            str(lr_path),
            "--data",
            str(ds_path),
            "--target",
            "target",
            "--trust-model",
            "--output",
            str(audit_json),
            "--overwrite",
            "--format",
            "json",
        ],
    )
    assert res_audit.exit_code == 0, res_audit.output
    assert audit_json.is_file()

    for cmd in (
        ["--help"],
        ["doctor", "--format", "json"],
        ["config", "show", "--format", "json"],
        ["data", "audit", str(ds_path), "--target", "target", "--format", "json"],
        ["model", "inspect", str(lr_path), "--format", "json"],
        [
            "model",
            "evaluate",
            "--model",
            str(lr_path),
            "--data",
            str(ds_path),
            "--target",
            "target",
            "--task-type",
            "binary_classification",
            "--trust-model",
            "--format",
            "json",
        ],
        [
            "compare",
            "models",
            "--model",
            str(lr_path),
            "--model",
            str(rf_path),
            "--test-data",
            str(ds_path),
            "--target",
            "target",
            "--trust-model",
            "--format",
            "json",
        ],
        ["advisor", "generate", "--report", str(audit_json), "--format", "json"],
        ["health", "calculate", "--report", str(audit_json), "--format", "json"],
        [
            "deployment",
            "assess",
            "--model",
            str(lr_path),
            "--data",
            str(ds_path),
            "--target",
            "target",
            "--trust-model",
            "--format",
            "json",
        ],
        ["agent", "status", "--db", str(tmp_path / "agent.db"), "--format", "json"],
        ["agent", "pair", "--format", "json"],
        ["web", "start", "--help"],
    ):
        res = RUNNER.invoke(cli_app, cmd)
        assert res.exit_code == 0, f"CLI failed for {cmd}: {res.output}"

    exported_html = tmp_path / "cli_report.html"
    res_exp = RUNNER.invoke(
        cli_app,
        [
            "report",
            "export",
            "--input",
            str(audit_json),
            "--output",
            str(exported_html),
            "--format",
            "html",
            "--overwrite",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    assert exported_html.is_file()

    # Invalid input error checks
    bad_target = RUNNER.invoke(
        cli_app,
        [
            "model",
            "evaluate",
            "--model",
            str(lr_path),
            "--data",
            str(ds_path),
            "--target",
            "nonexistent_col",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert bad_target.exit_code != 0

    untrusted_cli = RUNNER.invoke(
        cli_app,
        [
            "model",
            "audit",
            "--model",
            str(lr_path),
            "--data",
            str(ds_path),
            "--target",
            "target",
        ],
    )
    assert untrusted_cli.exit_code != 0


@pytest.mark.integration
@pytest.mark.web
@pytest.mark.security
def test_workflows_c_d_e_web_agent_local_first_security_and_cross_surface_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Workflows C, D, E plus SDK == CLI == Web/Local Agent metric parity."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _, _, lr_path, rf_path, ds_path, df = _make_classification_fixture(workspace)

    # SDK reference accuracy
    lr_loaded = joblib.load(lr_path)
    with MetrivaClient(overrides={"evaluation": {"random_seed": 42}}) as sdk_client:
        sdk_eval = sdk_client.evaluate_model(
            lr_loaded,
            df[["x1", "x2"]].to_numpy(),
            df["target"].to_numpy(),
            task_type="binary_classification",
            primary_metric="accuracy",
        )
    sdk_acc = float(sdk_eval.metrics["accuracy"])

    # CLI accuracy
    cli_eval_out = RUNNER.invoke(
        cli_app,
        [
            "model",
            "evaluate",
            "--model",
            str(lr_path),
            "--data",
            str(ds_path),
            "--target",
            "target",
            "--task-type",
            "binary_classification",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert cli_eval_out.exit_code == 0, cli_eval_out.output
    cli_acc = float(json.loads(cli_eval_out.stdout)["metrics"]["accuracy"])
    assert cli_acc == pytest.approx(sdk_acc, abs=1e-9)

    # Disallow real outbound network connections during local-first Web + Agent audit
    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Local-first execution attempted unexpected network connection.")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    agent_exec = LocalAgentExecutor(
        config=LocalAgentConfig(
            approved_directories=[workspace],
            storage_db_path=tmp_path / "agent.db",
            report_output_dir=tmp_path / "agent_reports",
        ),
        pairing_secret="phase16-pair-secret",
    )
    settings = BackendSettings(
        db_path=tmp_path / "web.db",
        upload_dir=tmp_path / "uploads",
        report_dir=tmp_path / "web_reports",
        allow_server_execution=False,
    )
    backend_app = create_backend_app(settings, local_agent_executor=agent_exec)

    try:
        with TestClient(backend_app) as client:
            health = client.get("/api/v1/health").json()
            assert health["execution_mode_default"] == "local_first"
            assert health["server_execution_enabled"] is False
            assert health["telemetry_enabled"] is False

            # Without paired agent or server opt-in, no silent cloud fallback
            unreg_upload = client.post(
                "/api/v1/models/upload",
                files={"file": ("lr.joblib", lr_path.read_bytes(), "application/octet-stream")},
            )
            assert unreg_upload.status_code == 403

            pair = client.post(
                "/api/v1/agent/register",
                json={"pairing_secret": "phase16-pair-secret", "host": "127.0.0.1", "port": 8765},
            )
            assert pair.status_code == 201
            assert client.get("/api/v1/agent/status").json()["connected"] is True

            # Token hash-only persisted in SQLite (no plaintext secret)
            db_bytes = (tmp_path / "web.db").read_text(encoding="latin-1", errors="ignore")
            assert "phase16-pair-secret" not in db_bytes

            # Register approved local artifacts
            m1 = client.post(
                "/api/v1/models",
                json={"local_path": str(lr_path), "trust_model": True},
            ).json()
            m2 = client.post(
                "/api/v1/models",
                json={"local_path": str(rf_path), "trust_model": True},
            ).json()
            ds = client.post(
                "/api/v1/datasets",
                json={"local_path": str(ds_path), "target_column": "target"},
            ).json()
            # Dataset DB record holds metadata only, never raw CSV rows
            assert not (tmp_path / "uploads").exists()

            aud = client.post(
                "/api/v1/audits",
                json={
                    "model_id": m1["model_id"],
                    "dataset_id": ds["dataset_id"],
                    "trust_model": True,
                    "primary_metric": "accuracy",
                    "include_robustness": True,
                    "include_explainability": True,
                },
            )
            assert aud.status_code == 202
            audit_id = aud.json()["audit_id"]

            st: dict[str, Any] = {}
            for _ in range(150):
                st = client.get(f"/api/v1/audits/{audit_id}/status").json()
                if st["status"] in {"completed", "completed_with_warnings", "failed"}:
                    break
                time.sleep(0.05)
            assert st["status"] in {"completed", "completed_with_warnings"}

            rep = client.get(f"/api/v1/audits/{audit_id}/report").json()
            web_acc = float(rep["performance"]["metrics"]["accuracy"])
            assert web_acc == pytest.approx(sdk_acc, abs=1e-9)

            comp = client.post(
                "/api/v1/comparisons",
                json={
                    "model_ids": [m1["model_id"], m2["model_id"]],
                    "dataset_id": ds["dataset_id"],
                    "trust_model": True,
                    "primary_metric": "accuracy",
                },
            )
            assert comp.status_code == 201
            assert comp.json()["winner_name"] is not None
    finally:
        backend_app.state.service.shutdown()
        agent_exec.shutdown()
