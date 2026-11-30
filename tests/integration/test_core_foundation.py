"""Integration tests for Phase 2 core module exports and config/domain workflows."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import metriva.core as core
from metriva.core import (
    AuditConfig,
    AuditResult,
    AuditStatus,
    DatasetFormat,
    DatasetMetadata,
    EvaluationConfig,
    FrameworkType,
    ModelMetadata,
    configure_logging,
    load_config,
)


@pytest.mark.integration
def test_core_public_exports_and_workflow_contract(tmp_path: Path) -> None:
    """Verify core contracts integrate cleanly from YAML config to AuditResult."""
    config_file = tmp_path / "metriva.yaml"
    config_file.write_text(
        """
project:
  name: MetrivaIntegration
  execution_mode: local
evaluation:
  default_task: regression
  random_seed: 123
logging:
  level: INFO
  format: structured
security:
  local_execution: true
reporting:
  default_format: json
""".strip(),
        encoding="utf-8",
    )

    cfg = load_config(config_path=config_file, environ={})
    logger = configure_logging(
        level=cfg.logging.level,
        log_format=cfg.logging.format,
        logger_name="metriva.integration_test",
    )
    assert logger.name == "metriva.integration_test"

    model = ModelMetadata(
        model_name="housing-regressor",
        framework=FrameworkType.SCIKIT_LEARN,
        model_path=tmp_path / "model.joblib",
        task_type=cfg.evaluation.default_task,
    )
    dataset = DatasetMetadata(
        dataset_name="housing-val",
        dataset_path=tmp_path / "val.parquet",
        row_count=250,
        feature_count=2,
        target_column="price",
        feature_names=["sqft", "rooms"],
        dataset_format=DatasetFormat.PARQUET,
    )
    eval_cfg = EvaluationConfig(
        task_type=cfg.evaluation.default_task,
        primary_metric="rmse",
        additional_metrics=["mae", "r2"],
        target_column="price",
        random_seed=cfg.evaluation.random_seed,
    )
    audit_cfg = AuditConfig(
        model=model,
        dataset=dataset,
        evaluation=eval_cfg,
        execution_mode=cfg.project.execution_mode,
    )

    started = datetime(2026, 11, 30, 15, 0, 0, tzinfo=timezone.utc)
    completed = started + timedelta(seconds=3)
    result = AuditResult(
        model=audit_cfg.model,
        dataset=audit_cfg.dataset,
        task_type=audit_cfg.evaluation.task_type,
        metrics={"rmse": 0.42, "mae": 0.31, "r2": 0.93},
        status=AuditStatus.COMPLETED,
        started_at=started,
        completed_at=completed,
    )
    assert result.duration_seconds == pytest.approx(3.0)
    assert hasattr(core, "MetrivaConfig")
    assert hasattr(core, "MetrivaError")
