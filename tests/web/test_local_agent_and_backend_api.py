"""End-to-end tests for MetrivaAI Local Agent, FastAPI Web Backend API, and CLI commands."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner
from web.backend.app import BackendSettings, create_backend_app

from metriva.cli.main import app as cli_app
from metriva.local_agent import LocalAgentConfig, LocalAgentExecutor, create_local_agent_app
from metriva.storage import SQLiteMetadataRepository

RUNNER = CliRunner()


def _create_workspace_artifacts(root: Path) -> tuple[Path, Path, Path]:
    """Write deterministic sklearn models & CSV dataset inside workspace."""
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(1.0, 1.0, size=n)
    y = (x1 + 0.5 * x2 > 0.3).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    ds_path = root / "eval.csv"
    df.to_csv(ds_path, index=False)

    lr = LogisticRegression(random_state=42).fit(df[["x1", "x2"]], df["target"])
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(
        df[["x1", "x2"]], df["target"]
    )

    lr_path = root / "lr.joblib"
    rf_path = root / "rf.joblib"
    joblib.dump(lr, lr_path)
    joblib.dump(rf, rf_path)
    return lr_path, rf_path, ds_path


@pytest.mark.web
def test_local_agent_security_execution_cancellation_and_logs(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    lr_path, _, ds_path = _create_workspace_artifacts(workspace)
    outside_model = outside / "evil.joblib"
    outside_model.write_bytes(b"evil")

    cfg = LocalAgentConfig(
        approved_directories=[workspace],
        storage_db_path=tmp_path / "agent.db",
        report_output_dir=tmp_path / "agent_reports",
    )
    executor = LocalAgentExecutor(config=cfg, pairing_secret="test-pair-secret")
    agent_app = create_local_agent_app(executor)

    try:
        with TestClient(agent_app) as client:
            assert client.get("/health").json()["local_only"] is True
            assert client.get("/version").status_code == 200

            # DNS rebinding & cross-origin rejection
            bad_host = client.get("/health", headers={"host": "attacker.example.com:8765"})
            assert bad_host.status_code == 403
            bad_origin = client.get("/health", headers={"origin": "https://evil.example.com"})
            assert bad_origin.status_code == 403

            # Unauthenticated request rejected
            assert client.post("/heartbeat").status_code == 401

            # Wrong pairing secret rejected
            bad_pair = client.post(
                "/pair",
                json={"client_name": "ui", "pairing_secret": "wrong"},
            )
            assert bad_pair.status_code in {401, 403}

            # Valid pairing issues ephemeral bearer token
            pair_resp = client.post(
                "/pair",
                json={"client_name": "ui", "pairing_secret": "test-pair-secret"},
            )
            assert pair_resp.status_code == 200
            token = pair_resp.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # Path traversal / outside directory refused
            trav = client.post(
                "/inspect/model",
                json={"model_path": "../outside/evil.joblib"},
                headers=headers,
            )
            assert trav.status_code == 403

            # Inspect model & dataset safely
            insp_m = client.post(
                "/inspect/model",
                json={"model_path": str(lr_path)},
                headers=headers,
            )
            assert insp_m.status_code == 200
            assert insp_m.json()["requires_trust_opt_in"] is True

            # Refuses untrusted pickle without trust_model=True
            untrusted = client.post(
                "/audits",
                json={
                    "model_path": str(lr_path),
                    "dataset_path": str(ds_path),
                    "target_column": "target",
                    "trust_model": False,
                },
                headers=headers,
            )
            assert untrusted.status_code == 403

            # Execute real Core Engine audit through Local Agent
            sub = client.post(
                "/audits",
                json={
                    "model_path": str(lr_path),
                    "dataset_path": str(ds_path),
                    "target_column": "target",
                    "trust_model": True,
                    "include_robustness": True,
                    "include_explainability": True,
                },
                headers=headers,
            )
            assert sub.status_code == 202
            audit_id = sub.json()["audit_id"]

            final_status = None
            for _ in range(300):
                st = client.get(f"/audits/{audit_id}/status", headers=headers).json()
                if st["status"] in {"completed", "completed_with_warnings", "failed", "cancelled"}:
                    final_status = st
                    break
                time.sleep(0.05)
            assert final_status is not None
            assert final_status["status"] in {"completed", "completed_with_warnings"}

            res = client.get(f"/audits/{audit_id}", headers=headers).json()
            assert res["health_score"] is not None
            assert res["structured_report"]["executive_summary"]["overall_health_score"] is not None
            assert Path(res["report_dir"], "audit.json").is_file()

            # Logs contain zero plaintext secret
            logs = client.get("/logs", headers=headers).json()["logs"]
            assert len(logs) > 0
            assert "test-pair-secret" not in json.dumps(logs)

            # Cancellation endpoint works cleanly
            c_sub = client.post(
                "/audits",
                json={
                    "model_path": str(lr_path),
                    "dataset_path": str(ds_path),
                    "target_column": "target",
                    "trust_model": True,
                },
                headers=headers,
            )
            c_id = c_sub.json()["audit_id"]
            c_resp = client.post(f"/audits/{c_id}/cancel", headers=headers)
            assert c_resp.status_code == 200
    finally:
        executor.shutdown()


@pytest.mark.web
def test_backend_api_local_first_workflow_reports_and_comparisons(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    lr_path, rf_path, ds_path = _create_workspace_artifacts(workspace)

    agent_exec = LocalAgentExecutor(
        config=LocalAgentConfig(
            approved_directories=[workspace],
            storage_db_path=tmp_path / "agent.db",
            report_output_dir=tmp_path / "agent_reports",
        ),
        pairing_secret="pair-abc",
    )
    settings = BackendSettings(
        db_path=tmp_path / "web.db",
        report_dir=tmp_path / "web_reports",
        upload_dir=tmp_path / "uploads",
        allow_server_execution=False,
    )
    backend_app = create_backend_app(settings, local_agent_executor=agent_exec)

    try:
        with TestClient(backend_app) as client:
            assert client.get("/api/v1/health").json()["execution_mode_default"] == "local_first"
            assert client.get("/api/v1/version").status_code == 200

            # Pair & heartbeat
            reg = client.post(
                "/api/v1/agent/register",
                json={"pairing_secret": "pair-abc", "host": "127.0.0.1", "port": 8765},
            )
            assert reg.status_code == 201
            agent_id = reg.json()["agent_id"]
            hb = client.post(
                "/api/v1/agent/heartbeat",
                json={"agent_id": agent_id, "status": "online", "active_jobs": 0},
            )
            assert hb.status_code == 200
            assert client.get("/api/v1/agent/status").json()["connected"] is True

            # Register two models & dataset (Local-First)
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

            # Server upload blocked cleanly when allow_server_execution=False
            up_blocked = client.post(
                "/api/v1/models/upload",
                files={"file": ("m.onnx", b"onnx", "application/octet-stream")},
            )
            assert up_blocked.status_code == 403

            # Start real async Local-First audit
            aud = client.post(
                "/api/v1/audits",
                json={
                    "model_id": m1["model_id"],
                    "dataset_id": ds["dataset_id"],
                    "trust_model": True,
                    "include_deployment": True,
                },
            )
            assert aud.status_code == 202
            audit_id = aud.json()["audit_id"]

            for _ in range(100):
                st = client.get(f"/api/v1/audits/{audit_id}/status").json()
                if st["status"] in {"completed", "completed_with_warnings", "failed"}:
                    break
                time.sleep(0.05)
            assert st["status"] in {"completed", "completed_with_warnings"}

            # Report endpoints & exports
            rep_json = client.get(f"/api/v1/audits/{audit_id}/report")
            assert rep_json.status_code == 200
            assert rep_json.json()["performance"]["available"] is True
            assert client.get(f"/api/v1/audits/{audit_id}/report/html").status_code == 200
            assert client.get(f"/api/v1/audits/{audit_id}/report/human").status_code == 200
            assert client.get(f"/api/v1/audits/{audit_id}/report/csv").status_code == 200

            # Multi-model comparison
            comp = client.post(
                "/api/v1/comparisons",
                json={
                    "model_ids": [m1["model_id"], m2["model_id"]],
                    "dataset_id": ds["dataset_id"],
                    "trust_model": True,
                },
            )
            assert comp.status_code == 201
            comp_id = comp.json()["comparison_id"]
            fetched_comp = client.get(f"/api/v1/comparisons/{comp_id}")
            assert fetched_comp.status_code == 200
            assert len(fetched_comp.json()["payload"]["ranking"]) == 2

            # Dashboard & Pagination & Settings & Cleanup & Cancel & Delete
            dash = client.get("/api/v1/dashboard").json()
            assert dash["total_audits"] >= 1
            assert dash["average_health_score"] is not None
            hist = client.get("/api/v1/audits?limit=1&offset=0&search=lr").json()
            assert len(hist["items"]) == 1 and hist["total"] >= 1

            assert client.get("/api/v1/settings").json()["allow_server_execution"] is False
            c_aud = client.post(
                "/api/v1/audits",
                json={
                    "model_id": m1["model_id"],
                    "dataset_id": ds["dataset_id"],
                    "trust_model": True,
                },
            ).json()
            c_res = client.post(f"/api/v1/audits/{c_aud['audit_id']}/cancel")
            assert c_res.status_code == 200
            assert client.post("/api/v1/storage/cleanup").status_code == 200
            assert client.delete(f"/api/v1/models/{m2['model_id']}").status_code == 200
            m_temp = client.post(
                "/api/v1/models", json={"local_path": str(rf_path), "trust_model": True}
            ).json()
            assert client.delete(f"/api/v1/models/{m_temp['model_id']}").status_code == 200
    finally:
        backend_app.state.service.shutdown()
        agent_exec.shutdown()


@pytest.mark.web
def test_backend_opt_in_server_mode_upload_and_execution(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    lr_path, _, ds_path = _create_workspace_artifacts(src_dir)

    repo = SQLiteMetadataRepository(tmp_path / "server.db")
    settings = BackendSettings(
        db_path=tmp_path / "server.db",
        upload_dir=tmp_path / "uploads",
        report_dir=tmp_path / "reports",
        allow_server_execution=True,
    )
    app = create_backend_app(settings, repository=repo)
    try:
        with TestClient(app) as client:
            m_resp = client.post(
                "/api/v1/models/upload",
                files={"file": ("lr.joblib", lr_path.read_bytes(), "application/octet-stream")},
                data={"domain": "tabular", "trust_model": "true"},
            )
            assert m_resp.status_code == 201
            d_resp = client.post(
                "/api/v1/datasets/upload",
                files={"file": ("eval.csv", ds_path.read_bytes(), "text/csv")},
                data={"domain": "tabular", "target_column": "target"},
            )
            assert d_resp.status_code == 201

            sub = client.post(
                "/api/v1/audits",
                json={
                    "model_id": m_resp.json()["model_id"],
                    "dataset_id": d_resp.json()["dataset_id"],
                    "execution_mode": "server",
                    "trust_model": True,
                },
            )
            assert sub.status_code == 202
            audit_id = sub.json()["audit_id"]

            for _ in range(100):
                st = client.get(f"/api/v1/audits/{audit_id}/status").json()
                if st["status"] in {"completed", "completed_with_warnings", "failed"}:
                    break
                time.sleep(0.05)
            assert st["status"] in {"completed", "completed_with_warnings"}
    finally:
        app.state.service.shutdown()


@pytest.mark.cli
def test_cli_agent_and_web_commands(tmp_path: Path) -> None:
    st_res = RUNNER.invoke(
        cli_app,
        ["agent", "status", "--db", str(tmp_path / "a.db"), "--format", "json"],
    )
    assert st_res.exit_code == 0, st_res.output
    assert json.loads(st_res.stdout)["local_only_default"] is True

    pair_res = RUNNER.invoke(cli_app, ["agent", "pair", "--format", "json"])
    assert pair_res.exit_code == 0, pair_res.output
    assert "pairing_secret" in json.loads(pair_res.stdout)

    web_help = RUNNER.invoke(cli_app, ["web", "start", "--help"])
    assert web_help.exit_code == 0
    assert "local-first" in web_help.stdout.lower()
