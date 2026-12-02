"""Tests for target-optional datasets, target suggestions, Mode A/B audits, and exports."""

from __future__ import annotations

import importlib.util
import io
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from web.backend.app import BackendSettings, create_backend_app

from metriva.local_agent import LocalAgentConfig, LocalAgentExecutor, create_local_agent_app
from metriva.storage import SQLiteMetadataRepository


def _poll_audit_completion(client: TestClient, audit_id: str) -> dict[str, Any]:
    final: dict[str, Any] = {}
    for _ in range(180):
        resp = client.get(f"/api/v1/audits/{audit_id}/status")
        assert resp.status_code == 200
        final = resp.json()
        if final["status"] in {"completed", "completed_with_warnings", "failed", "cancelled"}:
            return final
        time.sleep(0.05)
    pytest.fail(f"Audit {audit_id} timed out waiting for completion; last status={final}")


def _build_local_fixtures(
    workspace: Path,
) -> dict[str, Path]:
    rng = np.random.default_rng(7)
    n = 80
    f1 = rng.normal(0.0, 1.0, size=n)
    f2 = rng.normal(0.5, 1.2, size=n)
    f3 = rng.uniform(-1.0, 1.0, size=n)
    y_cls = (0.8 * f1 - 0.5 * f2 + 0.3 * f3 > 0.0).astype(int)
    y_reg = 2.5 * f1 - 1.2 * f2 + 0.7 * f3 + rng.normal(0.0, 0.15, size=n)

    X_df = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3})
    clf = RandomForestClassifier(n_estimators=12, random_state=7).fit(X_df, y_cls)
    reg = RandomForestRegressor(n_estimators=12, random_state=7).fit(X_df, y_reg)

    clf_path = workspace / "clf.joblib"
    reg_path = workspace / "reg.joblib"
    joblib.dump(clf, clf_path)
    joblib.dump(reg, reg_path)

    # 1. Strictly unlabelled CSV (only numeric model features, ambiguous names, no target column)
    unlabelled_csv = workspace / "prod_unlabelled.csv"
    pd.DataFrame({"f1": f1, "f2": f2, "f3": f3}).to_csv(unlabelled_csv, index=False)

    # 2. Labelled CSV with a clear `target` column registered without specifying it
    labelled_hint_csv = workspace / "eval_with_hint.csv"
    pd.DataFrame({"f1": f1, "f2": f2, "f3": f3, "target": y_cls}).to_csv(
        labelled_hint_csv, index=False
    )

    # 3. Labelled CSV with a non-obvious domain name (`reg_score` continuous regression target)
    reg_csv = workspace / "reg_eval.csv"
    pd.DataFrame({"f1": f1, "f2": f2, "f3": f3, "reg_score": y_reg}).to_csv(reg_csv, index=False)

    return {
        "clf_path": clf_path,
        "reg_path": reg_path,
        "unlabelled_csv": unlabelled_csv,
        "labelled_hint_csv": labelled_hint_csv,
        "reg_csv": reg_csv,
    }


@pytest.mark.web
def test_local_agent_dataset_upload_target_optional_and_conservative_suggestion(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    paths = _build_local_fixtures(workspace)

    cfg = LocalAgentConfig(
        approved_directories=[workspace],
        storage_db_path=tmp_path / "agent.db",
        report_output_dir=tmp_path / "agent_reports",
    )
    executor = LocalAgentExecutor(config=cfg, pairing_secret="pair-secret-123")
    agent_app = create_local_agent_app(executor)

    try:
        with TestClient(agent_app) as client:
            pair = client.post(
                "/pair",
                json={"client_name": "ui", "pairing_secret": "pair-secret-123"},
            )
            assert pair.status_code == 200
            token = pair.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # Strictly unlabelled CSV uploads cleanly with no forced or hallucinated suggestion
            up_unlabelled = client.post(
                "/upload/dataset",
                headers=headers,
                files={
                    "file": (
                        "prod_unlabelled.csv",
                        paths["unlabelled_csv"].read_bytes(),
                        "text/csv",
                    )
                },
                data={"domain": "tabular"},
            )
            assert up_unlabelled.status_code == 201
            u_body = up_unlabelled.json()
            assert u_body["suggested_target_column"] is None
            assert u_body["suggested_target_reason"] is None
            assert u_body["available_columns"] == ["f1", "f2", "f3"]
            assert u_body["feature_names"] == ["f1", "f2", "f3"]

            # CSV with clear target column hint (`target`) registered WITHOUT specifying target:
            # suggests `target` conservatively without mutating target_column into forced selection.
            up_hint = client.post(
                "/upload/dataset",
                headers=headers,
                files={
                    "file": (
                        "eval_with_hint.csv",
                        paths["labelled_hint_csv"].read_bytes(),
                        "text/csv",
                    )
                },
                data={"domain": "tabular"},
            )
            assert up_hint.status_code == 201
            h_body = up_hint.json()
            assert h_body["suggested_target_column"] == "target"
            assert h_body["suggested_target_reason"]
            assert h_body["available_columns"] == ["f1", "f2", "f3", "target"]
    finally:
        executor.shutdown()


@pytest.mark.web
def test_mode_b_unlabelled_and_mode_a_labelled_classification_workflow(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    paths = _build_local_fixtures(workspace)
    hint_bytes_before = paths["labelled_hint_csv"].read_bytes()

    agent_exec = LocalAgentExecutor(
        config=LocalAgentConfig(
            approved_directories=[workspace],
            storage_db_path=tmp_path / "agent.db",
            report_output_dir=tmp_path / "agent_reports",
        ),
        pairing_secret="pair-mode-ab",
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
            reg = client.post(
                "/api/v1/agent/register",
                json={"pairing_secret": "pair-mode-ab", "host": "127.0.0.1", "port": 8765},
            )
            assert reg.status_code == 201

            model_rec = client.post(
                "/api/v1/models",
                json={"local_path": str(paths["clf_path"]), "trust_model": True},
            )
            assert model_rec.status_code == 201
            model_id = model_rec.json()["model_id"]

            # 1. Register strictly unlabelled CSV without target_column
            ds_unlabelled = client.post(
                "/api/v1/datasets",
                json={"local_path": str(paths["unlabelled_csv"]), "domain": "tabular"},
            )
            assert ds_unlabelled.status_code == 201
            u_ds = ds_unlabelled.json()
            assert u_ds["target_column"] is None
            assert u_ds["metadata"]["available_columns"] == ["f1", "f2", "f3"]
            assert u_ds["metadata"].get("suggested_target_column") is None

            # 2. Requesting `audit_mode="labelled"` without a target fails with 422
            bad_labelled = client.post(
                "/api/v1/audits",
                json={
                    "model_id": model_id,
                    "dataset_id": u_ds["dataset_id"],
                    "audit_mode": "labelled",
                    "trust_model": True,
                },
            )
            assert bad_labelled.status_code == 422

            # 3. Launch Mode B Unlabelled Model Audit (`audit_mode="auto"` with no target)
            sub_b = client.post(
                "/api/v1/audits",
                json={
                    "model_id": model_id,
                    "dataset_id": u_ds["dataset_id"],
                    "audit_mode": "auto",
                    "trust_model": True,
                    "include_deployment": True,
                },
            )
            assert sub_b.status_code == 202
            audit_b_id = sub_b.json()["audit_id"]
            st_b = _poll_audit_completion(client, audit_b_id)
            assert st_b["status"] in {"completed", "completed_with_warnings"}

            rep_b = client.get(f"/api/v1/audits/{audit_b_id}/report").json()
            perf_b = rep_b["performance"]
            assert perf_b["available"] is False
            assert perf_b["audit_mode"] == "unlabelled"
            # Critical invariant: ZERO fabricated supervised metrics!
            assert not (perf_b.get("metrics") or {})
            for metric_name in ("accuracy", "precision", "recall", "f1", "confusion_matrix"):
                assert metric_name in perf_b["unavailable_metrics"]

            # Genuine Mode B diagnostics must be populated
            diag_b = perf_b["inference_diagnostics"]
            assert diag_b["available"] is True
            assert diag_b["sample_count"] == 80
            pred_dist = diag_b["prediction_distribution"]
            assert pred_dist["kind"] == "discrete"
            assert sum(c["count"] for c in pred_dist["counts"]) == 80
            conf_dist = diag_b["confidence_distribution"]
            assert conf_dist["available"] is True
            assert len(conf_dist["bins"]) == 5

            # Measured latency & readiness & health score without inventing prediction_quality
            dep_b = rep_b["deployment"]
            assert dep_b["available"] is True
            assert isinstance(dep_b["mean_latency_ms"], float)
            assert dep_b["artifact_size_mb"] > 0
            assert rep_b["health"]["dimensions"]["prediction_quality"]["available"] is False
            assert rep_b["executive_summary"]["overall_health_score"] is not None

            # Exports preserve Mode B honesty cleanly without errors
            html_b = client.get(f"/api/v1/audits/{audit_b_id}/report/html")
            assert html_b.status_code == 200
            assert "unlabelled" in html_b.text.lower() or "unavailable" in html_b.text.lower()
            csv_b = client.get(f"/api/v1/audits/{audit_b_id}/report/csv")
            assert csv_b.status_code == 200
            human_b = client.get(f"/api/v1/audits/{audit_b_id}/report/human")
            assert human_b.status_code == 200
            if importlib.util.find_spec("reportlab") is not None:
                pdf_b = client.get(f"/api/v1/audits/{audit_b_id}/report/pdf")
                assert pdf_b.status_code == 200
                assert pdf_b.content[:4] == b"%PDF"

            # 4. Register CSV with target hint WITHOUT specifying target_column
            ds_hint = client.post(
                "/api/v1/datasets",
                json={"local_path": str(paths["labelled_hint_csv"]), "domain": "tabular"},
            )
            assert ds_hint.status_code == 201
            h_ds = ds_hint.json()
            assert h_ds["target_column"] is None
            assert h_ds["metadata"]["suggested_target_column"] == "target"

            # Running Mode B explicitly on the CSV containing `target` drops `target` in memory only
            sub_b2 = client.post(
                "/api/v1/audits",
                json={
                    "model_id": model_id,
                    "dataset_id": h_ds["dataset_id"],
                    "target_column": "target",
                    "audit_mode": "unlabelled",
                    "trust_model": True,
                },
            )
            assert sub_b2.status_code == 202
            st_b2 = _poll_audit_completion(client, sub_b2.json()["audit_id"])
            assert st_b2["status"] in {"completed", "completed_with_warnings"}
            rep_b2 = client.get(f"/api/v1/audits/{sub_b2.json()['audit_id']}/report").json()
            assert rep_b2["performance"]["available"] is False
            assert rep_b2["performance"]["audit_mode"] == "unlabelled"
            # Original dataset file on disk is strictly preserved!
            assert paths["labelled_hint_csv"].read_bytes() == hint_bytes_before

            # 5. Mode A Labelled Audit overriding optional target at launch time
            sub_a = client.post(
                "/api/v1/audits",
                json={
                    "model_id": model_id,
                    "dataset_id": h_ds["dataset_id"],
                    "target_column": "target",
                    "audit_mode": "auto",
                    "trust_model": True,
                    "include_deployment": True,
                },
            )
            assert sub_a.status_code == 202
            st_a = _poll_audit_completion(client, sub_a.json()["audit_id"])
            assert st_a["status"] in {"completed", "completed_with_warnings"}
            rep_a = client.get(f"/api/v1/audits/{sub_a.json()['audit_id']}/report").json()
            assert rep_a["performance"]["available"] is True
            assert rep_a["performance"]["audit_mode"] == "labelled"
            assert "accuracy" in rep_a["performance"]["metrics"]
            assert rep_a["performance"]["confusion_matrix"] is not None
            assert rep_a["health"]["dimensions"]["prediction_quality"]["available"] is True
            chart_ids = {c["chart_id"]: c for c in rep_a.get("visualizations", [])}
            assert chart_ids["metrics_comparison"]["status"] == "available"
            assert chart_ids["prediction_distribution"]["status"] == "available"
            assert chart_ids["confidence_distribution"]["status"] == "available"
    finally:
        backend_app.state.service.shutdown()
        agent_exec.shutdown()


@pytest.mark.web
def test_mode_a_regression_workflow_in_server_mode(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    paths = _build_local_fixtures(workspace)

    settings = BackendSettings(
        db_path=tmp_path / "server.db",
        upload_dir=tmp_path / "uploads",
        report_dir=tmp_path / "reports",
        allow_server_execution=True,
    )
    repo = SQLiteMetadataRepository(tmp_path / "server.db")
    app = create_backend_app(settings, repository=repo)

    try:
        with TestClient(app) as client:
            m_up = client.post(
                "/api/v1/models/upload",
                files={
                    "file": (
                        "reg.joblib",
                        io.BytesIO(paths["reg_path"].read_bytes()),
                        "application/octet-stream",
                    )
                },
                data={"domain": "tabular", "trust_model": "true"},
            )
            assert m_up.status_code == 201

            d_up = client.post(
                "/api/v1/datasets/upload",
                files={
                    "file": (
                        "reg_eval.csv",
                        io.BytesIO(paths["reg_csv"].read_bytes()),
                        "text/csv",
                    )
                },
                data={"domain": "tabular"},
            )
            assert d_up.status_code == 201
            # `reg_score` does not match hint tokens, so suggestion stays None
            assert d_up.json()["target_column"] is None
            assert d_up.json()["metadata"].get("suggested_target_column") is None

            sub = client.post(
                "/api/v1/audits",
                json={
                    "model_id": m_up.json()["model_id"],
                    "dataset_id": d_up.json()["dataset_id"],
                    "target_column": "reg_score",
                    "execution_mode": "server",
                    "trust_model": True,
                },
            )
            assert sub.status_code == 202
            st = _poll_audit_completion(client, sub.json()["audit_id"])
            assert st["status"] in {"completed", "completed_with_warnings"}

            rep = client.get(f"/api/v1/audits/{sub.json()['audit_id']}/report").json()
            assert rep["performance"]["available"] is True
            assert "rmse" in rep["performance"]["metrics"]
            assert rep["performance"]["confusion_matrix"] is None
            pred_dist = rep["performance"]["inference_diagnostics"]["prediction_distribution"]
            assert pred_dist["kind"] == "continuous"
            assert len(pred_dist["bins"]) > 0
            assert "summary" in pred_dist
    finally:
        app.state.service.shutdown()
