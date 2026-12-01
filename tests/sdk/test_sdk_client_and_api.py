"""Comprehensive SDK client, delegation, configuration precedence, and lifecycle tests."""

from __future__ import annotations

import inspect
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import metriva
from metriva import MetrivaClient, MetrivaConfig
from metriva.core.enums import AuditStatus, TaskType
from metriva.sdk import (
    ModelAuditReport,
    SDKError,
    UnsupportedModelError,
    get_environment_info,
    load_sdk_config,
)
from metriva.sdk import (
    __all__ as sdk_all,
)


@pytest.mark.sdk
def test_public_exports_lightweight_import_and_signatures() -> None:
    """Verify explicit exports, lightweight top-level import, and backward-compatible APIs."""
    # Running a clean child Python process checks no eager torch/pandas imports occur.
    code = (
        "import sys, metriva; "
        "assert 'torch' not in sys.modules; "
        "assert 'pandas' not in sys.modules; "
        "assert 'tensorflow' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    for name in (
        "MetrivaClient",
        "MetrivaConfig",
        "SDKConfig",
        "ModelAuditReport",
        "load_model",
        "inspect_model_artifact",
        "evaluate_model",
        "audit_data_quality",
        "run_robustness_test",
        "run_perturbation_analysis",
        "detect_model_drift",
        "explain_model",
        "run_advanced_testing",
        "audit_model",
    ):
        assert name in metriva.__all__
        assert hasattr(metriva, name)
        assert name in sdk_all

    # Preserve Phase 2 guard ensuring no unimplemented bare `audit` function exists.
    assert not hasattr(metriva, "audit")

    sig_eval = inspect.signature(metriva.evaluate_model)
    assert "model" in sig_eval.parameters
    assert "X_test" in sig_eval.parameters
    assert "y_test" in sig_eval.parameters


@pytest.mark.sdk
def test_client_configuration_precedence_and_context_manager(tmp_path: Path) -> None:
    """Verify 4-tier config precedence and context-manager lifecycle in MetrivaClient."""
    cfg_file = tmp_path / "metriva.json"
    cfg_file.write_text(
        '{"project": {"name": "FromFile"}, "evaluation": {"random_seed": 11}}',
        encoding="utf-8",
    )

    # Env overrides file; explicit overrides env & file
    sdk_cfg = load_sdk_config(
        config_path=cfg_file,
        environ={"METRIVA_EVALUATION__RANDOM_SEED": "29"},
    )
    assert sdk_cfg.core.project.name == "FromFile"
    assert sdk_cfg.core.evaluation.random_seed == 29

    client = MetrivaClient(
        config_path=cfg_file,
        environ={"METRIVA_EVALUATION__RANDOM_SEED": "29"},
        overrides={"evaluation": {"random_seed": 99}},
    )
    with client as active:
        assert active is client
        assert active.closed is False
        assert active.core_config.evaluation.random_seed == 99
        assert active.sdk_config.robustness.random_seed == 99

    assert client.closed is True
    with pytest.raises(SDKError):
        client.to_dict({"a": 1})


@pytest.mark.sdk
def test_sdk_end_to_end_delegation_and_local_first_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MetrivaClient and functional wrappers delegate cleanly with zero network calls."""

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("SDK must execute locally without opening network sockets.")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    rng = np.random.default_rng(15)
    n = 80
    X_ref = pd.DataFrame(
        {
            "driver": rng.normal(0.0, 1.0, size=n),
            "aux": rng.normal(5.0, 1.0, size=n),
        }
    )
    y_ref = (X_ref["driver"] > 0.0).astype(int).to_numpy()
    clf = LogisticRegression(random_state=15).fit(X_ref, y_ref)

    X_cur = pd.DataFrame(
        {
            "driver": rng.normal(2.0, 1.0, size=n),
            "aux": rng.normal(5.0, 1.0, size=n),
        }
    )
    y_cur = (X_cur["driver"] < 1.5).astype(int).to_numpy()

    with MetrivaClient(config=MetrivaConfig()) as client:
        adapter = client.load_model(clf)
        eval_res = client.evaluate_model(
            adapter,
            X_ref,
            y_ref,
            task_type=TaskType.BINARY_CLASSIFICATION,
            primary_metric="accuracy",
            additional_metrics=["f1"],
        )
        assert eval_res.metrics["accuracy"] is not None
        assert eval_res.metrics["accuracy"] > 0.85

        dq_res = client.audit_data_quality(X_ref, target=y_ref)
        assert dq_res.score.overall_score > 70.0

        rob_res = client.run_robustness_test(
            clf, X_ref, y_ref, task_type="binary_classification", primary_metric="accuracy"
        )
        assert 0.0 <= rob_res.score.overall_score <= 100.0

        pert_res = client.run_perturbation_analysis(clf, X_ref)
        assert pert_res.sample_count == n

        drift_res = client.detect_model_drift(
            X_ref,
            X_cur,
            model=clf,
            y_reference=y_ref,
            y_current=y_cur,
            task_type="binary_classification",
        )
        assert "driver" in drift_res.data_drift.drifted_features
        assert drift_res.concept_drift.concept_drift_suspected is True

        exp_res = client.explain_model(
            clf, X_ref, y=y_ref, task_type="binary_classification", primary_metric="accuracy"
        )
        assert exp_res.global_importances[0].feature == "driver"

        audit_rep = client.audit_model(
            clf,
            X_ref,
            y=y_ref,
            X_reference=X_ref,
            y_reference=y_ref,
            X_current=X_cur,
            y_current=y_cur,
            task_type="binary_classification",
            primary_metric="accuracy",
        )
        assert isinstance(audit_rep, ModelAuditReport)
        assert audit_rep.audit_result.status in {
            AuditStatus.COMPLETED,
            AuditStatus.COMPLETED_WITH_WARNINGS,
        }
        assert audit_rep.evaluation is not None
        assert audit_rep.data_quality is not None
        assert audit_rep.advanced_testing is not None
        assert "ModelAuditReport" in audit_rep.summary()

    # Stateless functional wrapper sanity check (regression)
    reg_X = rng.normal(0.0, 2.0, size=(50, 2))
    reg_y = 2.5 * reg_X[:, 0]
    reg = LinearRegression().fit(reg_X, reg_y)
    reg_eval = metriva.evaluate_model(reg, reg_X, reg_y, task_type="regression")
    assert reg_eval.metrics["rmse"] == pytest.approx(0.0, abs=1e-6)

    env = get_environment_info()
    assert env["local_first"] is True
    assert "optional_dependencies" in env

    with pytest.raises(UnsupportedModelError):
        metriva.load_model(object())
