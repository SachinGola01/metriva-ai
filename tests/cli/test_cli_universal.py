"""CLI integration tests for Phase 14 Vision, NLP, and Time Series domain commands."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from typer.testing import CliRunner

from metriva.cli.exit_codes import ExitCode
from metriva.cli.main import app

RUNNER = CliRunner()


def _write_minimal_png(path: Path, width: int = 8, height: int = 8) -> None:
    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + b"\x10\x40\x90" * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )


@pytest.mark.cli
def test_cli_data_audit_vision_directory_with_corrupt_image(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    _write_minimal_png(img_dir / "img_1.png")
    (img_dir / "bad.png").write_bytes(b"corrupted")

    res = RUNNER.invoke(
        app,
        ["data", "audit", str(img_dir), "--domain", "vision", "--format", "json"],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["domain"] == "vision"
    assert payload["image_quality"]["valid_image_count"] == 1
    assert payload["image_quality"]["corrupted_image_count"] == 1


@pytest.mark.cli
def test_cli_model_audit_nlp_pipeline_with_adversarial(tmp_path: Path) -> None:
    texts = [
        "good product works great",
        "excellent fast service",
        "great reliable item",
        "happy with quality",
        "bad slow broken item",
        "terrible poor service",
        "awful slow experience",
        "poor build hate it",
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    df = pd.DataFrame({"text": texts, "label": labels})
    csv_path = tmp_path / "nlp.csv"
    df.to_csv(csv_path, index=False)

    pipe = make_pipeline(CountVectorizer(), LogisticRegression(random_state=42)).fit(texts, labels)
    model_path = tmp_path / "nlp_model.joblib"
    joblib.dump(pipe, model_path)

    res = RUNNER.invoke(
        app,
        [
            "model",
            "audit",
            "--model",
            str(model_path),
            "--data",
            str(csv_path),
            "--target",
            "label",
            "--domain",
            "nlp",
            "--task-type",
            "sentiment_analysis",
            "--text-col",
            "text",
            "--adversarial",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["universal_domain"]["domain"] == "nlp"
    assert payload["universal_domain"]["adversarial"]["is_formal_certification"] is False


@pytest.mark.cli
def test_cli_model_and_data_audit_time_series(tmp_path: Path) -> None:
    n = 30
    ts = pd.date_range("2025-01-01", periods=n, freq="h").astype(str)
    lag1 = np.arange(n, dtype=float)
    target = 2.5 * lag1 + 1.0
    df = pd.DataFrame({"timestamp": ts, "lag1": lag1, "target": target})
    ts_csv = tmp_path / "ts.csv"
    df.to_csv(ts_csv, index=False)

    model = Ridge(random_state=42).fit(df[["lag1"]].to_numpy(), df["target"].to_numpy())
    model_path = tmp_path / "ts_model.joblib"
    joblib.dump(model, model_path)

    data_res = RUNNER.invoke(
        app,
        [
            "data",
            "audit",
            str(ts_csv),
            "--domain",
            "time_series",
            "--timestamp-col",
            "timestamp",
            "--format",
            "json",
        ],
    )
    assert data_res.exit_code == 0, data_res.output
    dq_payload = json.loads(data_res.stdout)
    assert dq_payload["domain"] == "time_series"
    assert dq_payload["time_series_quality"]["out_of_order_count"] == 0

    model_res = RUNNER.invoke(
        app,
        [
            "model",
            "audit",
            "--model",
            str(model_path),
            "--data",
            str(ts_csv),
            "--target",
            "target",
            "--domain",
            "time_series",
            "--task-type",
            "time_series_forecasting",
            "--timestamp-col",
            "timestamp",
            "--forecast-horizon",
            "3",
            "--trust-model",
            "--format",
            "json",
        ],
    )
    assert model_res.exit_code == 0, model_res.output
    m_payload = json.loads(model_res.stdout)
    assert m_payload["universal_domain"]["domain"] == "time_series"
    assert "forecast_bias" in m_payload["audit_result"]["metrics"]


@pytest.mark.cli
def test_cli_domain_security_refuses_untrusted_pickle(tmp_path: Path) -> None:
    pkl_path = tmp_path / "bad.pkl"
    pkl_path.write_bytes(b"dummy")
    csv_path = tmp_path / "nlp.csv"
    pd.DataFrame({"text": ["hello"], "label": [1]}).to_csv(csv_path, index=False)

    res = RUNNER.invoke(
        app,
        [
            "model",
            "audit",
            "--model",
            str(pkl_path),
            "--data",
            str(csv_path),
            "--target",
            "label",
            "--domain",
            "nlp",
        ],
    )
    assert res.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)
