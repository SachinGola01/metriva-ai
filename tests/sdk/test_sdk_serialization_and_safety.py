"""Tests for SDK serialization, artifact security, examples, and error translation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import metriva
from metriva.core.exceptions import ModelLoadError, SecurityError
from metriva.sdk import SerializationError, save_json, to_dict, to_json


@pytest.mark.sdk
def test_sdk_serialization_roundtrip_and_strict_nan_rejection(tmp_path: Path) -> None:
    """Verify .to_dict(), .to_json(), save_json(), and strict NaN/Infinity rejection."""
    rng = np.random.default_rng(3)
    X = rng.normal(0.0, 1.0, size=(40, 2))
    y = (X[:, 0] > 0.0).astype(int)
    clf = LogisticRegression(random_state=3).fit(X, y)

    eval_res = metriva.evaluate_model(
        clf,
        X,
        y,
        task_type="binary_classification",
        primary_metric="accuracy",
    )
    as_dict = eval_res.to_dict()
    assert isinstance(as_dict, dict)
    assert as_dict["metrics"]["accuracy"] == eval_res.metrics["accuracy"]
    assert "EvaluationResult" in eval_res.summary()

    json_str = to_json(eval_res, indent=2)
    parsed = json.loads(json_str)
    assert parsed["sample_count"] == 40

    saved_path = save_json(eval_res, tmp_path / "nested" / "eval.json")
    assert saved_path.is_file()
    assert json.loads(saved_path.read_text(encoding="utf-8"))["sample_count"] == 40

    # Non-finite floats must be strictly rejected
    with pytest.raises(SerializationError):
        to_dict({"bad": float("nan")})
    with pytest.raises(SerializationError):
        to_json({"bad": float("inf")})
    with pytest.raises(SerializationError):
        to_dict(object())


@pytest.mark.sdk
def test_sdk_safe_artifact_inspection_and_no_unsafe_deserialization(tmp_path: Path) -> None:
    """Verify load_model refuses disk artifacts while inspect_model_artifact succeeds."""
    fake_pkl = tmp_path / "untrusted.pkl"
    fake_pkl.write_bytes(b"\x80\x04\x95dummy_pickle_header")

    info = metriva.inspect_model_artifact(fake_pkl)
    assert info.exists is True
    assert info.requires_trust_opt_in is True

    with pytest.raises(SecurityError):
        metriva.load_model(fake_pkl)

    missing_pkl = tmp_path / "missing.pkl"
    with pytest.raises(ModelLoadError):
        metriva.load_model(missing_pkl)


@pytest.mark.sdk
@pytest.mark.parametrize(
    "script_name",
    [
        "01_basic_evaluation.py",
        "02_data_quality_audit.py",
        "03_robustness_testing.py",
        "04_drift_detection.py",
        "05_model_explainability.py",
        "06_full_advanced_testing.py",
    ],
)
def test_sdk_example_scripts_execute_cleanly(script_name: str) -> None:
    """Execute every documented Phase 7 example script to ensure API parity."""
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "examples" / script_name
    assert script_path.is_file()
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed:\n{proc.stderr}"
    assert len(proc.stdout.strip()) > 0
