"""End-to-end web tests for Local-First data preparation, compatibility checks, and exports."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from web.backend.app import BackendSettings, create_backend_app

from metriva.local_agent import LocalAgentConfig, LocalAgentExecutor, create_local_agent_app
from metriva.storage import SQLiteMetadataRepository


@pytest.mark.web
def test_local_agent_and_backend_prepare_messy_dataset_workflow(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()

    # Build 4-feature Pipeline model and BOTH matching messy CSV + mismatched 3-feature CSV
    rng = np.random.default_rng(12)
    X4 = rng.normal(size=(40, 4))
    y = ((X4[:, 0] + X4[:, 1]) > 0).astype(int)
    pipe = Pipeline(
        [("scaler", StandardScaler()), ("lr", LogisticRegression(random_state=12))]
    ).fit(X4, y)
    model_path = workspace / "pipe4.joblib"
    joblib.dump(pipe, model_path)

    messy_df = pd.DataFrame(
        {
            "f0": [0.5, np.nan, -0.3, 1.2, 0.1, -1.1, 0.8, 0.2] * 5,
            "f1": [1.0, 2.0, np.inf, -0.5, 0.4, 0.9, -0.8, 1.3] * 5,
            "f2": ["0.2", "bad_tok", "0.5", "1.1", "0.3", "-0.4", "0.7", "0.9"] * 5,
            "f3": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] * 5,
            "target": [1, 1, 0, 1, 0, 0, 1, 1] * 5,
        }
    )
    messy_csv = workspace / "messy_4f.csv"
    original_csv_bytes = messy_df.to_csv(index=False).encode("utf-8")
    messy_csv.write_bytes(original_csv_bytes)

    bad3_csv = workspace / "bad_3f.csv"
    pd.DataFrame({"f0": [1.0, 2.0], "f1": [2.0, 3.0], "f2": [3.0, 4.0], "target": [0, 1]}).to_csv(
        bad3_csv, index=False
    )

    agent_cfg = LocalAgentConfig(
        approved_directories=[workspace],
        storage_db_path=tmp_path / "agent.db",
        report_output_dir=tmp_path / "agent_reports",
    )
    agent_exec = LocalAgentExecutor(config=agent_cfg, pairing_secret="prep-secret")
    agent_app = create_local_agent_app(agent_exec)

    backend_settings = BackendSettings(
        db_path=tmp_path / "backend.db",
        upload_dir=tmp_path / "server_uploads",
        report_dir=tmp_path / "backend_reports",
    )
    repo = SQLiteMetadataRepository(backend_settings.db_path)
    backend_app = create_backend_app(
        settings=backend_settings,
        repository=repo,
        local_agent_executor=agent_exec,
    )

    try:
        with TestClient(agent_app) as agent_client, TestClient(backend_app) as web_client:
            # Verify Local Agent direct endpoints require auth & inspect cleanly
            assert (
                agent_client.post(
                    "/prepare/inspect", json={"dataset_path": str(messy_csv)}
                ).status_code
                == 401
            )
            token = agent_client.post(
                "/pair", json={"pairing_secret": "prep-secret", "client_name": "test"}
            ).json()["access_token"]
            direct_insp = agent_client.post(
                "/prepare/inspect",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "dataset_path": str(messy_csv),
                    "model_path": str(model_path),
                    "trust_model": True,
                },
            )
            assert direct_insp.status_code == 200
            assert direct_insp.json()["inspection"]["compatibility"]["has_internal_scaler"] is True

            # Register model & both datasets via Web Backend in Local-First mode
            mod_res = web_client.post(
                "/api/v1/models",
                json={
                    "name": "pipe4",
                    "domain": "tabular",
                    "framework": "scikit_learn",
                    "artifact_format": "joblib",
                    "local_path": str(model_path),
                    "execution_mode": "local_first",
                    "trust_model": True,
                },
            )
            assert mod_res.status_code == 201
            model_id = mod_res.json()["model_id"]

            ds_messy = web_client.post(
                "/api/v1/datasets",
                json={
                    "name": "messy_4f",
                    "domain": "tabular",
                    "local_path": str(messy_csv),
                    "target_column": "target",
                    "execution_mode": "local_first",
                },
            )
            assert ds_messy.status_code == 201
            messy_id = ds_messy.json()["dataset_id"]

            ds_3f = web_client.post(
                "/api/v1/datasets",
                json={
                    "name": "bad_3f",
                    "domain": "tabular",
                    "local_path": str(bad3_csv),
                    "target_column": "target",
                    "execution_mode": "local_first",
                },
            )
            assert ds_3f.status_code == 201
            bad3_id = ds_3f.json()["dataset_id"]

            # Inspect incompatible 3-feature dataset -> caught cleanly as INCOMPATIBLE
            insp_bad = web_client.post(
                f"/api/v1/datasets/{bad3_id}/prepare/inspect",
                json={"model_id": model_id, "trust_model": True},
            )
            assert insp_bad.status_code == 200
            assert insp_bad.json()["inspection"]["compatibility"]["status"] == "incompatible"
            assert insp_bad.json()["inspection"]["compatibility"]["expected_feature_count"] == 4
            assert insp_bad.json()["inspection"]["compatibility"]["actual_feature_count"] == 3

            # Prepare messy 4-feature dataset -> writes separate copy, original untouched
            applied = web_client.post(
                f"/api/v1/datasets/{messy_id}/prepare/apply",
                json={
                    "model_id": model_id,
                    "trust_model": True,
                    "mode": "automatic",
                    "register_prepared": True,
                },
            )
            assert applied.status_code == 200
            app_body = applied.json()
            assert app_body["outcome"]["prepared_summary"]["missing_cell_count"] == 0
            assert app_body["outcome"]["prepared_summary"]["infinite_value_count"] == 0
            assert app_body["prepared_dataset"] is not None
            assert Path(app_body["prepared_path"]).exists()
            assert messy_csv.read_bytes() == original_csv_bytes

            # Download prepared CSV via backend endpoint cleanly
            dl = web_client.get(
                f"/api/v1/datasets/prepared/{app_body['prepared_filename']}/download"
            )
            assert dl.status_code == 200
            assert b"f0,f1,f2,f3,target" in dl.content

            # Run real Local-First Audit on prepared dataset!
            audit_res = web_client.post(
                "/api/v1/audits",
                json={
                    "model_id": model_id,
                    "dataset_id": app_body["prepared_dataset"]["dataset_id"],
                    "execution_mode": "local_first",
                    "trust_model": True,
                },
            )
            assert audit_res.status_code == 202
            audit_id = audit_res.json()["audit_id"]

            for _ in range(80):
                st = web_client.get(f"/api/v1/audits/{audit_id}/status").json()
                if st["status"] in {"completed", "completed_with_warnings", "failed"}:
                    break
                import time

                time.sleep(0.1)
            assert st["status"] in {"completed", "completed_with_warnings"}

            # Confirm raw dataset text/cells were NEVER persisted in backend SQLite DB
            db_dump = repo.list_datasets(limit=50, offset=0)[0]
            for rec in db_dump:
                assert "bad_tok" not in rec.model_dump_json()
    finally:
        agent_exec.shutdown()
        repo.close()
