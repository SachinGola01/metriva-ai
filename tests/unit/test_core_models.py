"""Unit tests for MetrivaAI core domain models, enums, and validation utilities."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath

import pytest
from pydantic import ValidationError as PydanticValidationError

import metriva
from metriva.core import (
    AuditConfig,
    AuditModule,
    AuditResult,
    AuditStatus,
    DatasetFormat,
    DatasetMetadata,
    EvaluationConfig,
    ExecutionMode,
    ExperimentStatus,
    FrameworkType,
    ModelMetadata,
    OptimizationExperiment,
    Recommendation,
    RecommendationCategory,
    SeverityLevel,
    TaskType,
    validate_path,
    validate_task_metric_compatibility,
    validate_timezone_aware,
)
from metriva.core import (
    ValidationError as MetrivaValidationError,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("task_type", "expected_value"),
    [
        (TaskType.BINARY_CLASSIFICATION, "binary_classification"),
        (TaskType.MULTICLASS_CLASSIFICATION, "multiclass_classification"),
        (TaskType.MULTILABEL_CLASSIFICATION, "multilabel_classification"),
        (TaskType.REGRESSION, "regression"),
        (TaskType.CLUSTERING, "clustering"),
    ],
)
def test_task_type_enum_values(task_type: TaskType, expected_value: str) -> None:
    """Verify TaskType exposes stable string enum values."""
    assert task_type.value == expected_value
    assert TaskType(expected_value) is task_type


@pytest.mark.unit
@pytest.mark.parametrize(
    ("framework", "expected_value"),
    [
        (FrameworkType.SCIKIT_LEARN, "scikit_learn"),
        (FrameworkType.PYTORCH, "pytorch"),
        (FrameworkType.TENSORFLOW, "tensorflow"),
        (FrameworkType.XGBOOST, "xgboost"),
        (FrameworkType.LIGHTGBM, "lightgbm"),
        (FrameworkType.ONNX, "onnx"),
        (FrameworkType.CUSTOM, "custom"),
    ],
)
def test_framework_type_enum_values(framework: FrameworkType, expected_value: str) -> None:
    """Verify FrameworkType exposes stable string enum values."""
    assert framework.value == expected_value
    assert FrameworkType(expected_value) is framework


@pytest.mark.unit
@pytest.mark.parametrize(
    ("task_type", "primary_metric", "additional_metrics"),
    [
        (TaskType.BINARY_CLASSIFICATION, "roc_auc", ["f1", "precision", "recall"]),
        (TaskType.MULTICLASS_CLASSIFICATION, "f1_macro", ["accuracy", "log_loss"]),
        (TaskType.MULTILABEL_CLASSIFICATION, "f1_micro", ["hamming_loss"]),
        (TaskType.REGRESSION, "rmse", ["mae", "r2"]),
        (TaskType.CLUSTERING, "silhouette", ["davies_bouldin"]),
    ],
)
def test_evaluation_config_valid_task_metrics(
    task_type: TaskType,
    primary_metric: str,
    additional_metrics: list[str],
) -> None:
    """Verify compatible task and metric combinations are accepted."""
    cfg = EvaluationConfig(
        task_type=task_type,
        primary_metric=primary_metric,
        additional_metrics=additional_metrics,
        random_seed=42,
    )
    assert cfg.task_type == task_type
    assert cfg.primary_metric == primary_metric
    assert cfg.additional_metrics == additional_metrics


@pytest.mark.unit
@pytest.mark.parametrize(
    ("task_type", "incompatible_metric"),
    [
        (TaskType.REGRESSION, "accuracy"),
        (TaskType.REGRESSION, "f1"),
        (TaskType.REGRESSION, "roc_auc"),
        (TaskType.BINARY_CLASSIFICATION, "rmse"),
        (TaskType.MULTICLASS_CLASSIFICATION, "r2"),
        (TaskType.CLUSTERING, "log_loss"),
    ],
)
def test_evaluation_config_rejects_incompatible_metrics(
    task_type: TaskType,
    incompatible_metric: str,
) -> None:
    """Verify classification/regression/clustering metric mismatches fail deterministically."""
    with pytest.raises(MetrivaValidationError):
        EvaluationConfig(task_type=task_type, primary_metric=incompatible_metric)


@pytest.mark.unit
def test_evaluation_config_custom_metrics_handling() -> None:
    """Verify custom metrics require explicit opt-in and incompatible built-ins remain guarded."""
    with pytest.raises(MetrivaValidationError):
        EvaluationConfig(task_type=TaskType.REGRESSION, primary_metric="business_loss")

    cfg = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="business_loss",
        allow_custom_metrics=True,
    )
    assert cfg.primary_metric == "business_loss"

    # Built-in classification metric on regression still requires explicit custom declaration.
    with pytest.raises(MetrivaValidationError):
        validate_task_metric_compatibility(
            TaskType.REGRESSION,
            "accuracy",
            allow_custom_metrics=True,
        )

    explicit = EvaluationConfig(
        task_type=TaskType.REGRESSION,
        primary_metric="custom_score",
        custom_metrics=["custom_score"],
    )
    assert explicit.primary_metric == "custom_score"


@pytest.mark.unit
def test_evaluation_config_rejects_positive_label_for_regression() -> None:
    """Verify positive_label is rejected on non-classification tasks."""
    with pytest.raises(MetrivaValidationError):
        EvaluationConfig(
            task_type=TaskType.REGRESSION,
            primary_metric="rmse",
            positive_label=1,
        )


@pytest.mark.unit
def test_model_and_dataset_metadata_paths_cross_platform(tmp_path: Path) -> None:
    """Verify ModelMetadata and DatasetMetadata store paths via pathlib.Path cleanly."""
    model_path_str = str(tmp_path / "models" / "classifier.joblib")
    dataset_path_str = "data/eval/holdout.parquet"
    now = datetime.now(timezone.utc)

    model = ModelMetadata(
        model_name="churn-classifier",
        framework=FrameworkType.SCIKIT_LEARN,
        model_version="1.2.0",
        model_path=model_path_str,
        task_type=TaskType.BINARY_CLASSIFICATION,
        input_features=["age", "tenure", "monthly_spend"],
        created_at=now,
        metadata={"owner": "ml-platform"},
    )
    dataset = DatasetMetadata(
        dataset_name="churn-holdout",
        dataset_path=dataset_path_str,
        row_count=500,
        feature_count=3,
        target_column="churned",
        feature_names=["age", "tenure", "monthly_spend"],
        dataset_format=DatasetFormat.PARQUET,
    )

    assert isinstance(model.model_path, Path)
    assert isinstance(dataset.dataset_path, Path)
    assert model.created_at == now
    assert dataset.feature_count == 3

    win_path = validate_path(PureWindowsPath(r"C:\models\model.onnx"))
    assert isinstance(win_path, Path)
    linux_path = validate_path("/var/data/eval.csv")
    assert isinstance(linux_path, Path)

    with pytest.raises(MetrivaValidationError):
        validate_path("   ")
    with pytest.raises(MetrivaValidationError):
        validate_path("bad\x00path")


@pytest.mark.unit
def test_dataset_metadata_rejects_inconsistent_features() -> None:
    """Verify DatasetMetadata rejects mismatched feature counts, duplicates, and target leaks."""
    with pytest.raises(MetrivaValidationError):
        DatasetMetadata(
            dataset_name="bad",
            feature_count=5,
            feature_names=["a", "b"],
        )

    with pytest.raises(MetrivaValidationError):
        DatasetMetadata(
            dataset_name="bad-dup",
            feature_names=["a", "a"],
        )

    with pytest.raises(MetrivaValidationError):
        DatasetMetadata(
            dataset_name="bad-target",
            target_column="label",
            feature_names=["a", "label"],
        )


@pytest.mark.unit
def test_audit_config_and_audit_result_serialization() -> None:
    """Verify AuditConfig validation and AuditResult JSON round-trip serialization."""
    started = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)
    completed = started + timedelta(seconds=12.5)

    model = ModelMetadata(
        model_name="credit-model",
        framework=FrameworkType.XGBOOST,
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    dataset = DatasetMetadata(
        dataset_name="credit-test",
        row_count=1000,
        feature_count=2,
        target_column="default",
        feature_names=["income", "utilization"],
    )
    evaluation = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="roc_auc",
        additional_metrics=["f1"],
        target_column="default",
        positive_label=1,
    )
    audit_cfg = AuditConfig(
        model=model,
        dataset=dataset,
        evaluation=evaluation,
        enabled_modules=[AuditModule.DATA_QUALITY, AuditModule.EVALUATION],
        execution_mode=ExecutionMode.LOCAL,
    )
    assert audit_cfg.execution_mode == ExecutionMode.LOCAL

    result = AuditResult(
        model=model,
        dataset=dataset,
        task_type=TaskType.BINARY_CLASSIFICATION,
        metrics={"roc_auc": 0.91, "f1": 0.84},
        status=AuditStatus.COMPLETED,
        started_at=started,
        completed_at=completed,
        report_paths={"json": "reports/audit.json"},
    )
    assert result.duration_seconds == pytest.approx(12.5)

    json_payload = result.model_dump_json()
    restored = AuditResult.model_validate_json(json_payload)
    assert restored.audit_id == result.audit_id
    assert restored.status == AuditStatus.COMPLETED
    assert restored.task_type == TaskType.BINARY_CLASSIFICATION
    assert restored.metrics == {"roc_auc": 0.91, "f1": 0.84}
    assert restored.report_paths["json"] == Path("reports/audit.json")


@pytest.mark.unit
def test_audit_config_and_result_cross_field_failures() -> None:
    """Verify AuditConfig and AuditResult reject mismatched tasks, targets, or timestamps."""
    model = ModelMetadata(
        model_name="m",
        framework=FrameworkType.SCIKIT_LEARN,
        task_type=TaskType.REGRESSION,
    )
    dataset = DatasetMetadata(dataset_name="d", target_column="y")
    eval_cfg = EvaluationConfig(
        task_type=TaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        target_column="y",
    )

    with pytest.raises(MetrivaValidationError):
        AuditConfig(model=model, dataset=dataset, evaluation=eval_cfg)

    started = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)
    earlier = started - timedelta(seconds=5)
    with pytest.raises(MetrivaValidationError):
        AuditResult(
            model=ModelMetadata(model_name="m", framework=FrameworkType.SCIKIT_LEARN),
            dataset=dataset,
            task_type=TaskType.BINARY_CLASSIFICATION,
            status=AuditStatus.COMPLETED,
            started_at=started,
            completed_at=earlier,
        )


@pytest.mark.unit
def test_timezone_validation_rejects_naive_datetimes() -> None:
    """Verify naive datetimes are rejected across validators and domain contracts."""
    naive = datetime(2026, 11, 30, 12, 0, 0)
    with pytest.raises(MetrivaValidationError):
        validate_timezone_aware(naive, "created_at")

    with pytest.raises(MetrivaValidationError):
        ModelMetadata(
            model_name="m",
            framework=FrameworkType.PYTORCH,
            created_at=naive,
        )

    aware = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert validate_timezone_aware(aware, "created_at") == aware


@pytest.mark.unit
def test_recommendation_and_optimization_experiment_contracts() -> None:
    """Verify Recommendation and OptimizationExperiment contracts validate fields properly."""
    rec = Recommendation(
        title="Calibrate probability thresholds",
        description="Predicted probabilities are overconfident on minority class.",
        category=RecommendationCategory.CALIBRATION,
        severity=SeverityLevel.HIGH,
        evidence={"ece": 0.14, "slice": "region=west"},
        suggested_action="Evaluate isotonic calibration on a held-out calibration split.",
        expected_impact="May reduce Brier score and improve threshold trade-offs.",
        confidence=0.82,
    )
    assert rec.category == RecommendationCategory.CALIBRATION
    assert rec.severity == SeverityLevel.HIGH
    assert rec.confidence == pytest.approx(0.82)

    with pytest.raises(PydanticValidationError):
        Recommendation(
            title="Bad confidence",
            description="Out of range",
            category=RecommendationCategory.CALIBRATION,
            severity=SeverityLevel.LOW,
            suggested_action="Check bounds",
            confidence=1.5,
        )

    started = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)
    completed = started + timedelta(minutes=2)
    exp = OptimizationExperiment(
        original_model_ref="models/baseline.joblib",
        experiment_config={"strategy": "threshold_tuning"},
        objective_metric="f1",
        baseline_score=0.78,
        candidate_score=0.81,
        status=ExperimentStatus.COMPLETED,
        trial_count=12,
        started_at=started,
        completed_at=completed,
        best_candidate_ref="artifacts/candidate_07.joblib",
    )
    assert exp.status == ExperimentStatus.COMPLETED
    assert exp.trial_count == 12

    with pytest.raises(MetrivaValidationError):
        OptimizationExperiment(
            original_model_ref="models/baseline.joblib",
            objective_metric="f1",
            status=ExperimentStatus.COMPLETED,
            trial_count=0,
        )

    with pytest.raises(MetrivaValidationError):
        OptimizationExperiment(
            original_model_ref="models/baseline.joblib",
            objective_metric="f1",
            baseline_score=float("nan"),
        )


@pytest.mark.unit
def test_top_level_package_remains_lightweight_in_phase_two() -> None:
    """Verify top-level metriva does not expose a fake audit() implementation yet."""
    assert metriva.__version__ == "0.1.0"
    assert not hasattr(metriva, "audit")
