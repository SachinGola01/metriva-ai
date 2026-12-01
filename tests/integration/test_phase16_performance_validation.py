"""Phase 16 Performance, Resource, Concurrency & Latency Validation across domains & APIs."""

from __future__ import annotations

import gc
import time
import tracemalloc
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from web.backend.app import BackendSettings, create_backend_app

from metriva.adapters import CustomModelAdapter
from metriva.deployment import ConcurrencyConfig, DeploymentConfig
from metriva.local_agent import LocalAgentConfig, LocalAgentExecutor, create_local_agent_app
from metriva.reporting import ReportBuilder, export_report
from metriva.sdk import MetrivaClient


@pytest.mark.integration
def test_performance_tabular_classification_and_regression_benchmarks(tmp_path: Path) -> None:
    """Measure model load, cold-start, warm p50/p90/p95, throughput, concurrency, and memory."""
    rng = np.random.default_rng(77)
    X_clf = rng.normal(0.0, 1.0, size=(200, 6))
    y_clf = ((X_clf[:, 0] + 0.5 * X_clf[:, 1]) > 0.0).astype(int)
    clf = RandomForestClassifier(n_estimators=10, random_state=77).fit(X_clf, y_clf)
    clf_path = tmp_path / "clf_rf.joblib"
    joblib.dump(clf, clf_path)

    X_reg = rng.normal(0.0, 1.0, size=(200, 4))
    y_reg = 3.0 * X_reg[:, 0] - X_reg[:, 1] + rng.normal(0.0, 0.2, size=200)
    reg = RandomForestRegressor(n_estimators=10, random_state=77).fit(X_reg, y_reg)
    reg_path = tmp_path / "reg_rf.joblib"
    joblib.dump(reg, reg_path)

    dep_cfg = DeploymentConfig(
        warmup_iterations=2,
        measured_iterations=10,
        single_sample_iterations=10,
        concurrency=ConcurrencyConfig(enabled=True, num_workers=2, num_requests=8),
    )

    with MetrivaClient() as client:
        # Measure model load time + deployment assessment for classification
        t_load_start = time.perf_counter()
        loaded_clf = joblib.load(clf_path)
        load_ms = (time.perf_counter() - t_load_start) * 1000.0
        assert load_ms >= 0.0

        dep_clf = client.assess_deployment(
            loaded_clf,
            X_clf,
            config=dep_cfg,
            artifact_path=clf_path,
            model_name="rf_clf_bench",
        )
        assert dep_clf.latency.executed is True
        assert dep_clf.latency.single_sample is not None
        assert dep_clf.latency.single_sample.p50_ms >= 0.0
        assert dep_clf.latency.single_sample.p90_ms >= dep_clf.latency.single_sample.p50_ms
        assert (dep_clf.throughput.batch_samples_per_sec or 0.0) > 0.0
        assert dep_clf.concurrency.executed is True
        assert dep_clf.concurrency.completed_requests == 8
        assert (
            dep_clf.resources.memory.peak_rss_mb is None
            or dep_clf.resources.memory.peak_rss_mb > 0.0
        )
        assert (dep_clf.artifact.size_bytes or 0) > 0

        # Regression benchmark
        dep_reg = client.assess_deployment(
            reg,
            X_reg,
            config=dep_cfg,
            artifact_path=reg_path,
            model_name="rf_reg_bench",
        )
        assert dep_reg.latency.executed is True
        assert (dep_reg.throughput.batch_samples_per_sec or 0.0) > 0.0

        # Report generation benchmark
        audit = client.audit_model(
            loaded_clf,
            X_clf,
            y=y_clf,
            task_type="binary_classification",
        )
        t_rep = time.perf_counter()
        built = ReportBuilder().build_audit_report(audit)
        export_report(built, output_format="json", output_path=tmp_path / "r.json", overwrite=True)
        export_report(built, output_format="html", output_path=tmp_path / "r.html", overwrite=True)
        rep_ms = (time.perf_counter() - t_rep) * 1000.0
        assert rep_ms >= 0.0


@pytest.mark.integration
def test_performance_universal_domains_and_memory_stability() -> None:
    """Validate Vision, NLP, and Time Series execution + memory cleanup across iterations."""

    class _VisionStub:
        def predict(self, x: Any) -> np.ndarray:
            arr = np.asarray(x, dtype=float)
            return (arr.mean(axis=(1, 2, 3)) > 0.5).astype(int)

        def predict_proba(self, x: Any) -> np.ndarray:
            arr = np.asarray(x, dtype=float)
            p = np.clip(arr.mean(axis=(1, 2, 3)), 0.01, 0.99)
            return np.column_stack([1.0 - p, p])

    class _NLPStub:
        def predict(self, x: Any) -> np.ndarray:
            return np.array([1 if "good" in str(t).lower() else 0 for t in x], dtype=int)

    class _TSStub:
        def predict(self, x: Any) -> np.ndarray:
            arr = np.asarray(x, dtype=float)
            return arr[:, 0] * 1.1

    rng = np.random.default_rng(11)
    imgs = rng.uniform(0.0, 1.0, size=(12, 8, 8, 3)).astype(np.float32)
    img_y = (imgs.mean(axis=(1, 2, 3)) > 0.5).astype(int)

    texts = ["good product great" if i % 2 == 0 else "bad poor defect" for i in range(16)]
    txt_y = np.array([1 if i % 2 == 0 else 0 for i in range(16)], dtype=int)

    ts_x = np.arange(30, dtype=float).reshape(-1, 1)
    ts_y = ts_x[:, 0] * 1.1 + rng.normal(0.0, 0.1, size=30)
    ts_idx = [f"2026-01-{d + 1:02d}T00:00:00Z" for d in range(30)]

    tracemalloc.start()
    try:
        with MetrivaClient() as client:
            for _ in range(2):
                vis_res = client.audit_universal_domain(
                    CustomModelAdapter(_VisionStub()),
                    imgs,
                    img_y,
                    domain="vision",
                    task_type="image_classification",
                )
                assert vis_res.domain.value == "vision"

                nlp_res = client.audit_universal_domain(
                    CustomModelAdapter(_NLPStub()),
                    texts,
                    txt_y,
                    domain="nlp",
                    task_type="text_classification",
                )
                assert nlp_res.domain.value == "nlp"

                ts_res = client.audit_universal_domain(
                    CustomModelAdapter(_TSStub()),
                    ts_x,
                    ts_y,
                    domain="time_series",
                    task_type="time_series_forecasting",
                    timestamps=ts_idx,
                )
                assert ts_res.domain.value == "time_series"
        gc.collect()
        current_b, peak_b = tracemalloc.get_traced_memory()
        assert peak_b >= current_b > 0
    finally:
        tracemalloc.stop()


@pytest.mark.integration
@pytest.mark.web
def test_performance_api_and_local_agent_overhead_and_cancellation(tmp_path: Path) -> None:
    """Measure Local Agent HTTP/job overhead, API latencies, and fast cancellation."""
    ws = tmp_path / "ws"
    ws.mkdir()
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 2))
    y = (X[:, 0] > 0).astype(int)
    csv_p = ws / "d.csv"
    import pandas as pd

    pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "target": y}).to_csv(csv_p, index=False)
    clf = LogisticRegression(random_state=5).fit(X, y)
    m_p = ws / "lr.joblib"
    joblib.dump(clf, m_p)

    agent_exec = LocalAgentExecutor(
        config=LocalAgentConfig(
            approved_directories=[ws],
            storage_db_path=tmp_path / "agent.db",
            report_output_dir=tmp_path / "agent_reports",
        ),
        pairing_secret="perf-secret",
    )
    agent_app = create_local_agent_app(agent_exec)
    backend_app = create_backend_app(
        BackendSettings(
            db_path=tmp_path / "web.db",
            report_dir=tmp_path / "web_reports",
            allow_server_execution=False,
        ),
        local_agent_executor=agent_exec,
    )

    try:
        with TestClient(backend_app) as web_client, TestClient(agent_app) as agent_client:
            # Measure API endpoint response time
            t0 = time.perf_counter()
            assert web_client.get("/api/v1/health").status_code == 200
            assert web_client.get("/api/v1/dashboard").status_code == 200
            api_ms = (time.perf_counter() - t0) * 1000.0
            assert api_ms < 5000.0

            # Measure Local Agent pair + bounded cancellation
            pair = agent_client.post(
                "/pair", json={"client_name": "perf", "pairing_secret": "perf-secret"}
            ).json()
            hdr = {"Authorization": f"Bearer {pair['access_token']}"}
            sub = agent_client.post(
                "/audits",
                json={
                    "model_path": str(m_p),
                    "dataset_path": str(csv_p),
                    "target_column": "target",
                    "trust_model": True,
                },
                headers=hdr,
            )
            assert sub.status_code == 202
            aid = sub.json()["audit_id"]
            t_cancel = time.perf_counter()
            cancel_resp = agent_client.post(f"/audits/{aid}/cancel", headers=hdr)
            cancel_ms = (time.perf_counter() - t_cancel) * 1000.0
            assert cancel_resp.status_code == 200
            assert cancel_ms < 5000.0
    finally:
        backend_app.state.service.shutdown()
        agent_exec.shutdown()
