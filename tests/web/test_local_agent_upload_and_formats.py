"""Tests for Local-First browser upload endpoints, security guards, and all 11 model formats."""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from web.backend.app import BackendSettings, create_backend_app

from metriva.adapters import ArtifactFormat, MissingDependencyError
from metriva.core.exceptions import SecurityError
from metriva.local_agent import LocalAgentConfig, LocalAgentExecutor, create_local_agent_app
from metriva.storage import SQLiteMetadataRepository


def _train_sample_lr(tmp_path: Path) -> tuple[LogisticRegression, pd.DataFrame]:
    rng = np.random.default_rng(7)
    n = 40
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.5, 1.0, size=n)
    y = (x1 + 0.6 * x2 > 0.1).astype(int)
    df = pd.DataFrame({"f1": x1, "f2": x2, "target": y})
    model = LogisticRegression(random_state=7).fit(df[["f1", "f2"]], df["target"])
    return model, df


def _minimal_valid_onnx_bytes() -> bytes:
    """Create minimal valid ONNX bytes if onnx is installed, else deterministic ONNX stub."""
    if importlib.util.find_spec("onnx") is not None:
        onnx = importlib.import_module("onnx")
        helper = onnx.helper
        tensor_proto = onnx.TensorProto
        x_info = helper.make_tensor_value_info("X", tensor_proto.FLOAT, [None, 2])
        y_info = helper.make_tensor_value_info("Y", tensor_proto.FLOAT, [None, 2])
        node = helper.make_node("Identity", ["X"], ["Y"])
        graph = helper.make_graph([node], "id_graph", [x_info], [y_info])
        opset = helper.make_opsetid("", 13)
        model = helper.make_model(graph, opset_imports=[opset], ir_version=8)
        return bytes(model.SerializeToString())
    return b"\x08\x07\x12\x07metriva\x1a\x02id"


def _minimal_keras_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("config.json", json.dumps({"class_name": "Sequential", "config": {}}))
    return buf.getvalue()


@pytest.mark.web
def test_local_agent_upload_security_validation_and_duplicate_guard(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    model, df = _train_sample_lr(tmp_path)
    model_buf = io.BytesIO()
    joblib.dump(model, model_buf)
    model_bytes = model_buf.getvalue()
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    cfg = LocalAgentConfig(
        approved_directories=[workspace],
        storage_db_path=tmp_path / "agent.db",
        report_output_dir=tmp_path / "reports",
        max_model_size_mb=1,
        max_dataset_size_mb=1,
    )
    executor = LocalAgentExecutor(config=cfg, pairing_secret="pair-secret-123")
    app = create_local_agent_app(executor)

    try:
        with TestClient(app) as client:
            # 1. Unauthenticated upload rejected
            assert (
                client.post(
                    "/upload/model",
                    files={"file": ("model.joblib", model_bytes, "application/octet-stream")},
                ).status_code
                == 401
            )

            token = client.post(
                "/pair",
                json={"client_name": "ui", "pairing_secret": "pair-secret-123"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # 2. Empty file rejected
            empty_resp = client.post(
                "/upload/model",
                files={"file": ("empty.joblib", b"", "application/octet-stream")},
                headers=headers,
            )
            assert empty_resp.status_code == 422

            # 3. Unsupported extension rejected
            bad_ext = client.post(
                "/upload/model",
                files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
                headers=headers,
            )
            assert bad_ext.status_code == 403

            # 4. Path traversal filename rejected
            traversal = client.post(
                "/upload/model",
                files={"file": ("../../escape.joblib", model_bytes, "application/octet-stream")},
                headers=headers,
            )
            assert traversal.status_code == 403

            # 5. Oversized payload (> 1 MB) rejected
            oversized = b"x" * (1024 * 1024 + 32)
            too_big = client.post(
                "/upload/model",
                files={"file": ("huge.joblib", oversized, "application/octet-stream")},
                headers=headers,
            )
            assert too_big.status_code == 403

            # 6. Valid model upload stored strictly under approved workspace/.metriva_uploads/models
            ok = client.post(
                "/upload/model",
                files={"file": ("churn model.joblib", model_bytes, "application/octet-stream")},
                headers=headers,
            )
            assert ok.status_code == 201
            payload = ok.json()
            saved_path = Path(payload["resolved_path"])
            assert saved_path.exists()
            assert saved_path.is_relative_to(workspace / ".metriva_uploads" / "models")
            assert payload["detected_format"] == ArtifactFormat.JOBLIB.value
            assert payload["requires_trust_opt_in"] is True
            assert payload["overwritten"] is False

            # 7. Duplicate upload blocked unless overwrite=true
            dup = client.post(
                "/upload/model",
                files={"file": ("churn model.joblib", model_bytes, "application/octet-stream")},
                headers=headers,
            )
            assert dup.status_code == 409

            rep = client.post(
                "/upload/model",
                files={"file": ("churn model.joblib", model_bytes, "application/octet-stream")},
                data={"overwrite": "true"},
                headers=headers,
            )
            assert rep.status_code == 201
            rep_payload = rep.json()
            assert rep_payload["overwritten"] is True
            assert Path(rep_payload["resolved_path"]).exists()
            assert not saved_path.exists()

            # 8. Valid dataset upload returns 5-row preview + metadata inside approved workspace
            ds_ok = client.post(
                "/upload/dataset",
                files={"file": ("eval.csv", csv_bytes, "text/csv")},
                data={"domain": "tabular", "target_column": "target"},
                headers=headers,
            )
            assert ds_ok.status_code == 201
            ds_payload = ds_ok.json()
            ds_saved = Path(ds_payload["resolved_path"])
            assert ds_saved.exists()
            assert ds_saved.is_relative_to(workspace / ".metriva_uploads" / "datasets")
            assert ds_payload["row_count"] == len(df)
            assert len(ds_payload["preview_rows"]) == 5

            ds_dup = client.post(
                "/upload/dataset",
                files={"file": ("eval.csv", csv_bytes, "text/csv")},
                data={"domain": "tabular"},
                headers=headers,
            )
            assert ds_dup.status_code == 409

            ds_bad = client.post(
                "/upload/dataset",
                files={"file": ("bad.bin", b"123", "application/octet-stream")},
                headers=headers,
            )
            assert ds_bad.status_code == 403
    finally:
        executor.shutdown()


@pytest.mark.web
def test_all_11_model_formats_upload_detection_and_loader_dispatch(tmp_path: Path) -> None:
    workspace = tmp_path / "ws_formats"
    workspace.mkdir()
    model, _ = _train_sample_lr(tmp_path)

    joblib_buf = io.BytesIO()
    joblib.dump(model, joblib_buf)
    pkl_bytes = pickle.dumps(model)
    onnx_bytes = _minimal_valid_onnx_bytes()
    keras_bytes = _minimal_keras_zip_bytes()
    h5_bytes = b"\x89HDF\r\n\x1a\n" + b"\x00" * 32
    xgb_json_bytes = json.dumps({"learner": {"attributes": {}}}).encode("utf-8")
    xgb_ubj_bytes = b"\x7b\x01xgb\x00"
    lgb_txt_bytes = b"tree\nversion=v3\nnum_class=1\n"

    torch_pt_bytes = b"PK\x03\x04dummy-torch"
    has_torch = importlib.util.find_spec("torch") is not None
    if has_torch:
        torch = importlib.import_module("torch")
        traced = torch.jit.trace(torch.nn.Linear(2, 2), torch.zeros(1, 2))
        pt_buf = io.BytesIO()
        torch.jit.save(traced, pt_buf)
        torch_pt_bytes = pt_buf.getvalue()

    format_samples: list[tuple[str, bytes, str, bool]] = [
        ("m.joblib", joblib_buf.getvalue(), ArtifactFormat.JOBLIB.value, True),
        ("m.pkl", pkl_bytes, ArtifactFormat.PICKLE.value, True),
        ("m.pickle", pkl_bytes, ArtifactFormat.PICKLE.value, True),
        ("m.onnx", onnx_bytes, ArtifactFormat.ONNX.value, False),
        ("m.pt", torch_pt_bytes, ArtifactFormat.TORCH_CHECKPOINT.value, True),
        ("m.pth", torch_pt_bytes, ArtifactFormat.TORCH_CHECKPOINT.value, True),
        ("m.h5", h5_bytes, ArtifactFormat.HDF5.value, True),
        ("m.keras", keras_bytes, ArtifactFormat.KERAS.value, True),
        ("m.json", xgb_json_bytes, ArtifactFormat.XGBOOST_JSON.value, False),
        ("m.ubj", xgb_ubj_bytes, ArtifactFormat.XGBOOST_UBJ.value, False),
        ("m.txt", lgb_txt_bytes, ArtifactFormat.LIGHTGBM_TEXT.value, False),
    ]

    cfg = LocalAgentConfig(
        approved_directories=[workspace],
        storage_db_path=tmp_path / "fmt_agent.db",
        report_output_dir=tmp_path / "fmt_reports",
    )
    executor = LocalAgentExecutor(config=cfg, pairing_secret="fmt-secret")
    app = create_local_agent_app(executor)

    try:
        saved_by_name: dict[str, Path] = {}
        with TestClient(app) as client:
            token = client.post(
                "/pair",
                json={"client_name": "ui", "pairing_secret": "fmt-secret"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            for fname, content, expected_fmt, expected_trust in format_samples:
                resp = client.post(
                    "/upload/model",
                    files={"file": (fname, content, "application/octet-stream")},
                    headers=headers,
                )
                assert resp.status_code == 201, f"Upload failed for {fname}: {resp.text}"
                body = resp.json()
                assert body["detected_format"] == expected_fmt
                assert body["requires_trust_opt_in"] is expected_trust
                saved_by_name[fname] = Path(body["resolved_path"])

        # Trust gate blocks untrusted deserialization for pickle/joblib/pt/h5/keras
        for fname in ("m.joblib", "m.pkl", "m.pickle", "m.pt", "m.pth", "m.h5", "m.keras"):
            with pytest.raises(SecurityError):
                executor._load_agent_model_artifact(saved_by_name[fname], trust_model=False)

        # Executable sklearn formats load cleanly once trust_model=True
        for fname in ("m.joblib", "m.pkl", "m.pickle"):
            adapter = executor._load_agent_model_artifact(saved_by_name[fname], trust_model=True)
            assert adapter is not None

        # PyTorch loads cleanly when torch installed (else raises explicit MissingDependencyError)
        if has_torch:
            for fname in ("m.pt", "m.pth"):
                adapter = executor._load_agent_model_artifact(
                    saved_by_name[fname], trust_model=True
                )
                assert adapter is not None
        else:
            with pytest.raises(MissingDependencyError):
                executor._load_agent_model_artifact(saved_by_name["m.pt"], trust_model=True)

        # Uninstalled optional extras raise clear MissingDependencyError (not generic crash)
        if (
            importlib.util.find_spec("tensorflow") is None
            and importlib.util.find_spec("keras") is None
        ):
            for fname in ("m.h5", "m.keras"):
                with pytest.raises(MissingDependencyError, match="tensorflow"):
                    executor._load_agent_model_artifact(saved_by_name[fname], trust_model=True)

        if importlib.util.find_spec("xgboost") is None:
            for fname in ("m.json", "m.ubj"):
                with pytest.raises(MissingDependencyError, match="xgboost"):
                    executor._load_agent_model_artifact(saved_by_name[fname], trust_model=False)

        if importlib.util.find_spec("lightgbm") is None:
            with pytest.raises(MissingDependencyError, match="lightgbm"):
                executor._load_agent_model_artifact(saved_by_name["m.txt"], trust_model=False)

        if (
            importlib.util.find_spec("onnx") is not None
            and importlib.util.find_spec("onnxruntime") is not None
        ):
            adapter = executor._load_agent_model_artifact(
                saved_by_name["m.onnx"], trust_model=False
            )
            assert adapter is not None
    finally:
        executor.shutdown()


@pytest.mark.web
def test_local_first_session_upload_registration_and_zero_server_fallback(tmp_path: Path) -> None:
    workspace = tmp_path / "local_ws"
    workspace.mkdir()
    model, df = _train_sample_lr(tmp_path)
    model_buf = io.BytesIO()
    joblib.dump(model, model_buf)

    npz_path_buf = io.BytesIO()
    np.savez(npz_path_buf, X=df[["f1", "f2"]].to_numpy(), y=df["target"].to_numpy())

    repo = SQLiteMetadataRepository(tmp_path / "platform.db")
    agent_cfg = LocalAgentConfig(
        approved_directories=[workspace],
        storage_db_path=tmp_path / "platform.db",
        report_output_dir=tmp_path / "agent_reports",
    )
    agent_exec = LocalAgentExecutor(
        config=agent_cfg, pairing_secret="e2e-pair-secret", repository=repo
    )
    agent_app = create_local_agent_app(agent_exec)

    backend_settings = BackendSettings(
        db_path=tmp_path / "platform.db",
        upload_dir=tmp_path / "forbidden_server_uploads",
        report_dir=tmp_path / "backend_reports",
        allow_server_execution=False,
    )
    backend_app = create_backend_app(
        backend_settings, repository=repo, local_agent_executor=agent_exec
    )

    try:
        with TestClient(backend_app) as backend_client, TestClient(agent_app) as agent_client:
            # Server upload MUST remain blocked in local_first mode
            srv_upload = backend_client.post(
                "/api/v1/models/upload",
                files={"file": ("lr.joblib", model_buf.getvalue(), "application/octet-stream")},
                data={"domain": "tabular", "trust_model": "true"},
            )
            assert srv_upload.status_code == 403
            assert not (tmp_path / "forbidden_server_uploads").exists()

            # Frontend fetches localhost upload session from backend (never cached)
            session_resp = backend_client.get("/api/v1/agent/session")
            assert session_resp.status_code == 200
            assert "no-store" in session_resp.headers.get("cache-control", "")
            session = session_resp.json()
            assert session["execution_mode"] == "local_first"
            agent_headers = {"Authorization": f"Bearer {session['access_token']}"}

            # Direct upload to Local Agent
            m_up = agent_client.post(
                "/upload/model",
                files={"file": ("lr.joblib", model_buf.getvalue(), "application/octet-stream")},
                headers=agent_headers,
            )
            assert m_up.status_code == 201
            m_info = m_up.json()

            d_up = agent_client.post(
                "/upload/dataset",
                files={"file": ("eval.npz", npz_path_buf.getvalue(), "application/octet-stream")},
                data={"domain": "tabular"},
                headers=agent_headers,
            )
            assert d_up.status_code == 201
            d_info = d_up.json()
            assert d_info["row_count"] == len(df)

            # Register metadata ONLY on backend
            reg_m = backend_client.post(
                "/api/v1/models",
                json={
                    "name": "uploaded_lr",
                    "domain": "tabular",
                    "framework": m_info["inferred_framework"],
                    "artifact_format": m_info["detected_format"],
                    "local_path": m_info["resolved_path"],
                    "execution_mode": "local_first",
                    "trust_model": True,
                },
            )
            assert reg_m.status_code == 201
            reg_d = backend_client.post(
                "/api/v1/datasets",
                json={
                    "name": "uploaded_eval",
                    "domain": "tabular",
                    "local_path": d_info["resolved_path"],
                    "execution_mode": "local_first",
                },
            )
            assert reg_d.status_code == 201

            # Launch audit via Core Engine
            audit_resp = backend_client.post(
                "/api/v1/audits",
                json={
                    "model_id": reg_m.json()["model_id"],
                    "dataset_id": reg_d.json()["dataset_id"],
                    "execution_mode": "local_first",
                    "trust_model": True,
                    "include_robustness": True,
                    "include_explainability": True,
                },
            )
            assert audit_resp.status_code == 202
            audit_id = audit_resp.json()["audit_id"]

            import time

            status_data: dict[str, Any] = {}
            for _ in range(100):
                status_data = backend_client.get(f"/api/v1/audits/{audit_id}/status").json()
                if status_data["status"] in {"completed", "completed_with_warnings", "failed"}:
                    break
                time.sleep(0.05)

            assert status_data["status"] in {"completed", "completed_with_warnings"}
            rep = backend_client.get(f"/api/v1/audits/{audit_id}/report").json()
            assert rep["executive_summary"]["overall_health_score"] is not None
    finally:
        backend_app.state.service.shutdown()
        agent_exec.shutdown()


@pytest.mark.security
@pytest.mark.web
def test_browser_localhost_to_127_0_0_1_csrf_and_joblib_upload(tmp_path: Path) -> None:
    """Reproduce exact Chrome preflight + Sec-Fetch-Site: cross-site upload to Local Agent."""
    workspace = tmp_path / "browser_ws"
    workspace.mkdir()
    model, _ = _train_sample_lr(tmp_path)
    model_buf = io.BytesIO()
    joblib.dump(model, model_buf)
    joblib_bytes = model_buf.getvalue()

    cfg = LocalAgentConfig(
        approved_directories=[workspace],
        # Asymmetric single-entry config expands to include 127.0.0.1 automatically.
        allowed_origins=["http://localhost:5173"],
        storage_db_path=tmp_path / "browser_agent.db",
        report_output_dir=tmp_path / "browser_reports",
    )
    assert "http://127.0.0.1:5173" in cfg.allowed_origins
    executor = LocalAgentExecutor(config=cfg, pairing_secret="browser-pair-secret")
    agent_app = create_local_agent_app(executor)

    try:
        with TestClient(agent_app) as client:
            token = client.post(
                "/pair",
                json={"client_name": "chrome-ui", "pairing_secret": "browser-pair-secret"},
            ).json()["access_token"]

            # 1. Chrome CORS preflight OPTIONS from http://localhost:5173 -> 127.0.0.1:8765
            preflight = client.options(
                "/upload/model",
                headers={
                    "Host": "127.0.0.1:8765",
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "authorization",
                    "Sec-Fetch-Site": "cross-site",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"

            # 2. Chrome POST .joblib from http://localhost:5173 -> 127.0.0.1:8765
            #    (Chrome sends Sec-Fetch-Site: cross-site between localhost and 127.0.0.1)
            browser_upload = client.post(
                "/upload/model",
                files={"file": ("browser_model.joblib", joblib_bytes, "application/octet-stream")},
                data={"overwrite": "false"},
                headers={
                    "Host": "127.0.0.1:8765",
                    "Origin": "http://localhost:5173",
                    "Sec-Fetch-Site": "cross-site",
                    "Authorization": f"Bearer {token}",
                },
            )
            assert browser_upload.status_code == 201, browser_upload.text
            assert (
                browser_upload.headers.get("access-control-allow-origin")
                == "http://localhost:5173"
            )
            up_body = browser_upload.json()
            assert up_body["detected_format"] == ArtifactFormat.JOBLIB.value
            assert Path(up_body["resolved_path"]).exists()

            # 3. Symmetric direction: http://127.0.0.1:5173 -> localhost:8765 works consistently
            sym_upload = client.post(
                "/upload/model",
                files={"file": ("sym_model.joblib", joblib_bytes, "application/octet-stream")},
                data={"overwrite": "false"},
                headers={
                    "Host": "localhost:8765",
                    "Origin": "http://127.0.0.1:5173",
                    "Sec-Fetch-Site": "cross-site",
                    "Authorization": f"Bearer {token}",
                },
            )
            assert sym_upload.status_code == 201, sym_upload.text

            # 4. Security invariants: block untrusted/missing Origin & evil Host
            # 4a. Missing Origin + Sec-Fetch-Site: cross-site -> 403
            assert (
                client.post(
                    "/upload/model",
                    files={"file": ("x.joblib", joblib_bytes, "application/octet-stream")},
                    headers={
                        "Host": "127.0.0.1:8765",
                        "Sec-Fetch-Site": "cross-site",
                        "Authorization": f"Bearer {token}",
                    },
                ).status_code
                == 403
            )

            # 4b. Origin: null + Sec-Fetch-Site: cross-site -> 403
            assert (
                client.post(
                    "/upload/model",
                    files={"file": ("x.joblib", joblib_bytes, "application/octet-stream")},
                    headers={
                        "Host": "127.0.0.1:8765",
                        "Origin": "null",
                        "Sec-Fetch-Site": "cross-site",
                        "Authorization": f"Bearer {token}",
                    },
                ).status_code
                == 403
            )

            # 4c. Untrusted external Origin -> 403
            assert (
                client.post(
                    "/upload/model",
                    files={"file": ("x.joblib", joblib_bytes, "application/octet-stream")},
                    headers={
                        "Host": "127.0.0.1:8765",
                        "Origin": "https://evil.example.com",
                        "Sec-Fetch-Site": "cross-site",
                        "Authorization": f"Bearer {token}",
                    },
                ).status_code
                == 403
            )

            # 4d. Unlisted local port Origin -> 403
            assert (
                client.post(
                    "/upload/model",
                    files={"file": ("x.joblib", joblib_bytes, "application/octet-stream")},
                    headers={
                        "Host": "127.0.0.1:8765",
                        "Origin": "http://localhost:9999",
                        "Sec-Fetch-Site": "cross-site",
                        "Authorization": f"Bearer {token}",
                    },
                ).status_code
                == 403
            )

            # 4e. DNS-rebinding Host header -> 403
            assert (
                client.post(
                    "/upload/model",
                    files={"file": ("x.joblib", joblib_bytes, "application/octet-stream")},
                    headers={
                        "Host": "evil.rebind.test:8765",
                        "Origin": "http://localhost:5173",
                        "Sec-Fetch-Site": "cross-site",
                        "Authorization": f"Bearer {token}",
                    },
                ).status_code
                == 403
            )

            # 4f. Missing Bearer auth still fails with 401
            assert (
                client.post(
                    "/upload/model",
                    files={"file": ("x.joblib", joblib_bytes, "application/octet-stream")},
                    headers={
                        "Host": "127.0.0.1:8765",
                        "Origin": "http://localhost:5173",
                        "Sec-Fetch-Site": "cross-site",
                    },
                ).status_code
                == 401
            )
    finally:
        executor.shutdown()
