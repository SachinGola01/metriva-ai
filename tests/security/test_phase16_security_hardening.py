"""Phase 16 Security Hardening regression tests covering tokens, CSRF, uploads, and exports."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from web.backend.app import BackendSettings, create_backend_app

from metriva.core.exceptions import SecurityError
from metriva.local_agent import LocalAgentConfig, LocalAgentExecutor, create_local_agent_app
from metriva.security import EphemeralTokenManager, hash_token


def _make_sample_files(folder: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(19)
    df = pd.DataFrame(
        {
            "f1": rng.normal(size=30),
            "f2": rng.normal(size=30),
            "target": ([0, 1] * 15),
        }
    )
    ds_path = folder / "sample.csv"
    df.to_csv(ds_path, index=False)
    clf = LogisticRegression(random_state=19).fit(df[["f1", "f2"]], df["target"])
    model_path = folder / "clf.joblib"
    joblib.dump(clf, model_path)
    return model_path, ds_path


@pytest.mark.security
def test_token_expiry_rotation_and_agent_revocation_endpoint(tmp_path: Path) -> None:
    """Verify short-lived token expiry, rotation, immediate HTTP revocation, and redaction."""
    mgr = EphemeralTokenManager(default_ttl_seconds=60)
    raw_old, rec_old = mgr.issue(agent_id="a1", ttl_seconds=60)
    assert mgr.authenticate(raw_old).token_id == rec_old.token_id

    # Force expired hash record rejected
    expired_hash = hash_token("already-expired-token")
    mgr.register_existing_hash(
        expired_hash,
        agent_id="a1",
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=5),
    )
    with pytest.raises(SecurityError):
        mgr.authenticate("already-expired-token")

    workspace = tmp_path / "ws"
    workspace.mkdir()
    model_path, _ = _make_sample_files(workspace)

    executor = LocalAgentExecutor(
        config=LocalAgentConfig(
            approved_directories=[workspace],
            storage_db_path=tmp_path / "agent.db",
            report_output_dir=tmp_path / "agent_reports",
        ),
        pairing_secret="secret-rotate-01",
    )
    agent_app = create_local_agent_app(executor)

    try:
        with TestClient(agent_app) as client:
            p1 = client.post(
                "/pair", json={"client_name": "ui", "pairing_secret": "secret-rotate-01"}
            ).json()
            h1 = {"Authorization": f"Bearer {p1['access_token']}"}
            assert client.post("/heartbeat", headers=h1).status_code == 200

            # Revoke active tokens via authenticated endpoint
            rev = client.post("/tokens/revoke", headers=h1)
            assert rev.status_code == 200
            assert rev.json()["revoked_count"] >= 1

            # Revoked token immediately rejected with 401
            assert client.post("/heartbeat", headers=h1).status_code == 401

            # Re-pairing rotates to a new valid token
            p2 = client.post(
                "/pair", json={"client_name": "ui", "pairing_secret": "secret-rotate-01"}
            ).json()
            assert p2["access_token"] != p1["access_token"]
            h2 = {"Authorization": f"Bearer {p2['access_token']}"}
            assert (
                client.post(
                    "/inspect/model", json={"model_path": str(model_path)}, headers=h2
                ).status_code
                == 200
            )

            # Log redaction scrubs inline bearer tokens even in log message body
            executor._record_log("info", f"Probe header Bearer {p2['access_token']} scrubbed")
            logs_dump = json.dumps(client.get("/logs", headers=h2).json())
            assert p2["access_token"] not in logs_dump
            assert "secret-rotate-01" not in logs_dump
    finally:
        executor.shutdown()


@pytest.mark.security
@pytest.mark.web
def test_backend_dns_rebinding_sec_fetch_csrf_upload_cleanup_and_export_headers(
    tmp_path: Path,
) -> None:
    """Verify Host rebinding, Sec-Fetch-Site CSRF, upload cleanup, and report export headers."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    model_path, ds_path = _make_sample_files(src_dir)
    upload_dir = tmp_path / "uploads"

    settings = BackendSettings(
        db_path=tmp_path / "web.db",
        upload_dir=upload_dir,
        report_dir=tmp_path / "reports",
        allow_server_execution=True,
        max_upload_size_mb=1,
    )
    app = create_backend_app(settings)

    try:
        with TestClient(app) as client:
            # DNS rebinding Host guard + whitespace host injection blocked
            assert (
                client.get("/api/v1/health", headers={"host": "evil.rebind.test:8000"}).status_code
                == 403
            )
            assert (
                client.get("/api/v1/health", headers={"host": "localhost evil.com"}).status_code
                == 403
            )

            # Sec-Fetch-Site cross-site mutation blocked even without Origin header
            csrf_block = client.post(
                "/api/v1/storage/cleanup",
                headers={"sec-fetch-site": "cross-site"},
            )
            assert csrf_block.status_code == 403

            # Disallowed file extension & oversized upload rejected without leaving file behind
            bad_ext = client.post(
                "/api/v1/models/upload",
                files={"file": ("payload.exe", b"mz", "application/octet-stream")},
            )
            assert bad_ext.status_code == 403

            too_big = client.post(
                "/api/v1/datasets/upload",
                files={"file": ("huge.csv", b"a" * (1024 * 1024 + 64), "text/csv")},
            )
            assert too_big.status_code == 403

            # Empty/corrupt CSV upload fails registration AND cleans up uploaded file on disk
            bad_csv = client.post(
                "/api/v1/datasets/upload",
                files={"file": ("bad.csv", b"not,valid\n", "text/csv")},
                data={"domain": "tabular", "target_column": "missing_target"},
            )
            assert bad_csv.status_code >= 400
            ds_dir = upload_dir / "datasets"
            ds_uploads = list(ds_dir.glob("*")) if ds_dir.exists() else []
            assert ds_uploads == []

            # Valid server upload -> delete removes ONLY scoped uploaded file
            ok_m = client.post(
                "/api/v1/models/upload",
                files={"file": ("clf.joblib", model_path.read_bytes(), "application/octet-stream")},
                data={"domain": "tabular", "trust_model": "true"},
            )
            assert ok_m.status_code == 201
            m_data = ok_m.json()
            uploaded_model_path = Path(m_data["local_path"])
            assert uploaded_model_path.is_file()

            ok_d = client.post(
                "/api/v1/datasets/upload",
                files={"file": ("sample.csv", ds_path.read_bytes(), "text/csv")},
                data={"domain": "tabular", "target_column": "target"},
            )
            assert ok_d.status_code == 201

            # Delete removes uploaded file inside upload_dir
            del_m = client.delete(f"/api/v1/models/{m_data['model_id']}")
            assert del_m.status_code == 200
            assert not uploaded_model_path.exists()

            # Re-upload to run an audit & verify security headers on HTML export
            ok_m2 = client.post(
                "/api/v1/models/upload",
                files={"file": ("clf.joblib", model_path.read_bytes(), "application/octet-stream")},
                data={"domain": "tabular", "trust_model": "true"},
            ).json()

            aud = client.post(
                "/api/v1/audits",
                json={
                    "model_id": ok_m2["model_id"],
                    "dataset_id": ok_d.json()["dataset_id"],
                    "execution_mode": "server",
                    "trust_model": True,
                },
            ).json()
            audit_id = aud["audit_id"]
            import time

            for _ in range(100):
                st = client.get(f"/api/v1/audits/{audit_id}/status").json()
                if st["status"] in {"completed", "completed_with_warnings", "failed"}:
                    break
                time.sleep(0.05)

            html_resp = client.get(f"/api/v1/audits/{audit_id}/report/html")
            assert html_resp.status_code == 200
            assert html_resp.headers.get("x-content-type-options") == "nosniff"
            assert "frame-ancestors 'none'" in (
                html_resp.headers.get("content-security-policy") or ""
            )
    finally:
        app.state.service.shutdown()
