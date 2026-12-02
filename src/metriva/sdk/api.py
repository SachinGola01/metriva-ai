"""Stateless public SDK functions delegating directly to MetrivaClient and Core Engines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from metriva.adapters import ArtifactInspectionResult, BaseModelAdapter
from metriva.advanced_testing import AdvancedTestingConfig, AdvancedTestingResult
from metriva.ai import (
    AdvisorConfig,
    AdvisorResult,
    HealthScoreConfig,
    HealthWeights,
    ModelHealthResult,
    RecommendationPriority,
)
from metriva.benchmarking import BenchmarkConfig, ModelBenchmarkResult
from metriva.comparison import (
    BusinessConstraints,
    ComparisonConfig,
    ModelComparisonResult,
    RankingWeights,
    SoftPreferences,
)
from metriva.core.config import MetrivaConfig
from metriva.core.enums import FrameworkType, ModelDomain, TaskType
from metriva.core.models import DatasetMetadata, EvaluationConfig, ModelMetadata
from metriva.data_quality import DataQualityConfig, DataQualityResult
from metriva.deployment import (
    DeploymentAssessmentResult,
    DeploymentConfig,
    DeploymentConstraints,
    SoftDeploymentPreferences,
)
from metriva.drift import DriftConfig, DriftResult
from metriva.evaluation import EvaluationResult
from metriva.explainability import ExplainabilityConfig, ExplainabilityResult
from metriva.generalization import GeneralizationConfig, GeneralizationResult
from metriva.preparation import (
    ModelCompatibilityReport,
    PreparationConfig,
    PreparationInspectionResult,
    PreparedDatasetBundle,
)
from metriva.reporting import (
    AuditHistoryComparison,
    AuditHistoryEntry,
    ReportConfig,
    ReportDashboard,
    ReportExportFormat,
    StructuredAuditReport,
    StructuredComparisonReport,
)
from metriva.robustness import (
    PerturbationAnalysisReport,
    PerturbationConfig,
    RobustnessConfig,
    RobustnessResult,
)
from metriva.sdk.client import MetrivaClient
from metriva.sdk.config import SDKConfig, resolve_sdk_config
from metriva.sdk.results import ModelAuditReport
from metriva.universal import (
    AdversarialAssessmentReport,
    AdversarialTestConfig,
    TestRegime,
    UniversalAuditConfig,
    UniversalDomainResult,
)


def _client_from_args(config: MetrivaConfig | SDKConfig | None = None) -> MetrivaClient:
    return MetrivaClient(config=config)


def load_sdk_config(
    config: MetrivaConfig | SDKConfig | None = None,
    *,
    config_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> SDKConfig:
    """Load and resolve SDKConfig obeying 4-tier MetrivaConfig precedence."""
    return resolve_sdk_config(
        config,
        config_path=config_path,
        environ=environ,
        overrides=overrides,
    )


def inspect_model_artifact(path: str | Path) -> ArtifactInspectionResult:
    """Safely inspect a saved model file without deserialization."""
    with _client_from_args() as client:
        return client.inspect_artifact(path)


def load_model(
    model: Any,
    *,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    model_ref: str | Path | None = None,
    validate: bool = True,
) -> BaseModelAdapter:
    """Resolve and validate a model object into its Universal Model Adapter."""
    with _client_from_args() as client:
        return client.load_model(
            model,
            framework=framework,
            adapter_name=adapter_name,
            model_ref=model_ref,
            validate=validate,
        )


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any = None,
    *,
    task_type: TaskType | str | None = None,
    primary_metric: str | None = None,
    additional_metrics: Sequence[str] | None = None,
    evaluation_config: EvaluationConfig | None = None,
    positive_label: str | int | float | bool | None = None,
    random_seed: int | None = None,
    evaluation_options: dict[str, Any] | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    model_metadata: ModelMetadata | None = None,
    dataset_metadata: DatasetMetadata | None = None,
    config: MetrivaConfig | SDKConfig | None = None,
) -> EvaluationResult:
    """Evaluate an ML model locally via Universal Model Adapters and EvaluationEngine."""
    with _client_from_args(config) as client:
        return client.evaluate_model(
            model,
            X_test,
            y_test=y_test,
            task_type=task_type,
            primary_metric=primary_metric,
            additional_metrics=additional_metrics,
            evaluation_config=evaluation_config,
            positive_label=positive_label,
            random_seed=random_seed,
            evaluation_options=evaluation_options,
            framework=framework,
            adapter_name=adapter_name,
            model_metadata=model_metadata,
            dataset_metadata=dataset_metadata,
        )


def audit_data_quality(
    data: Any,
    *,
    target: Any = None,
    test_data: Any = None,
    test_target: Any = None,
    feature_names: Sequence[str] | None = None,
    config: DataQualityConfig | None = None,
    target_column: str | None = None,
    task_type: TaskType | str | None = None,
    timestamp_column: str | None = None,
    split_column: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> DataQualityResult:
    """Run MetrivaAI Data Quality & Leakage Detection locally."""
    with _client_from_args() as client:
        return client.audit_data_quality(
            data,
            target=target,
            test_data=test_data,
            test_target=test_target,
            feature_names=feature_names,
            config=config,
            target_column=target_column,
            task_type=task_type,
            timestamp_column=timestamp_column,
            split_column=split_column,
            metadata=metadata,
        )


def run_robustness_test(
    model: Any,
    X: Any,
    y: Any,
    *,
    task_type: TaskType | str | None = None,
    primary_metric: str | None = None,
    evaluation_config: EvaluationConfig | None = None,
    config: RobustnessConfig | None = None,
    feature_names: Sequence[str] | None = None,
    dataset_metadata: DatasetMetadata | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
) -> RobustnessResult:
    """Run Model Robustness Testing locally."""
    with _client_from_args() as client:
        return client.run_robustness_test(
            model,
            X,
            y,
            task_type=task_type,
            primary_metric=primary_metric,
            evaluation_config=evaluation_config,
            config=config,
            feature_names=feature_names,
            dataset_metadata=dataset_metadata,
            framework=framework,
            adapter_name=adapter_name,
        )


def run_perturbation_analysis(
    model: Any,
    X: Any,
    *,
    task_type: TaskType | str | None = None,
    feature_names: Sequence[str] | None = None,
    config: PerturbationConfig | None = None,
    dataset_metadata: DatasetMetadata | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
) -> PerturbationAnalysisReport:
    """Run controlled perturbation sensitivity analysis locally."""
    with _client_from_args() as client:
        return client.run_perturbation_analysis(
            model,
            X,
            task_type=task_type,
            feature_names=feature_names,
            config=config,
            dataset_metadata=dataset_metadata,
            framework=framework,
            adapter_name=adapter_name,
        )


def detect_model_drift(
    reference_data: Any,
    current_data: Any,
    *,
    model: Any = None,
    y_reference: Any = None,
    y_current: Any = None,
    reference_predictions: Any = None,
    current_predictions: Any = None,
    reference_probabilities: Any = None,
    current_probabilities: Any = None,
    task_type: TaskType | str | None = None,
    primary_metric: str | None = None,
    evaluation_config: EvaluationConfig | None = None,
    feature_names: Sequence[str] | None = None,
    config: DriftConfig | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
) -> DriftResult:
    """Run Data, Prediction, and Concept Drift Detection locally."""
    with _client_from_args() as client:
        return client.detect_model_drift(
            reference_data,
            current_data,
            model=model,
            y_reference=y_reference,
            y_current=y_current,
            reference_predictions=reference_predictions,
            current_predictions=current_predictions,
            reference_probabilities=reference_probabilities,
            current_probabilities=current_probabilities,
            task_type=task_type,
            primary_metric=primary_metric,
            evaluation_config=evaluation_config,
            feature_names=feature_names,
            config=config,
            framework=framework,
            adapter_name=adapter_name,
        )


def explain_model(
    model: Any,
    X: Any,
    *,
    y: Any = None,
    task_type: TaskType | str | None = None,
    primary_metric: str | None = None,
    evaluation_config: EvaluationConfig | None = None,
    feature_names: Sequence[str] | None = None,
    config: ExplainabilityConfig | None = None,
    dataset_metadata: DatasetMetadata | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
) -> ExplainabilityResult:
    """Run Global & Local Model Explainability locally."""
    with _client_from_args() as client:
        return client.explain_model(
            model,
            X,
            y=y,
            task_type=task_type,
            primary_metric=primary_metric,
            evaluation_config=evaluation_config,
            feature_names=feature_names,
            config=config,
            dataset_metadata=dataset_metadata,
            framework=framework,
            adapter_name=adapter_name,
        )


def run_advanced_testing(
    model: Any,
    *,
    X: Any = None,
    y: Any = None,
    X_reference: Any = None,
    y_reference: Any = None,
    X_current: Any = None,
    y_current: Any = None,
    task_type: TaskType | str | None = None,
    primary_metric: str | None = None,
    additional_metrics: Sequence[str] | None = None,
    evaluation_config: EvaluationConfig | None = None,
    feature_names: Sequence[str] | None = None,
    config: AdvancedTestingConfig | None = None,
    dataset_metadata: DatasetMetadata | None = None,
    reference_dataset_metadata: DatasetMetadata | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
) -> AdvancedTestingResult:
    """Run unified Advanced Model Testing locally."""
    with _client_from_args() as client:
        return client.run_advanced_testing(
            model,
            X=X,
            y=y,
            X_reference=X_reference,
            y_reference=y_reference,
            X_current=X_current,
            y_current=y_current,
            task_type=task_type,
            primary_metric=primary_metric,
            additional_metrics=additional_metrics,
            evaluation_config=evaluation_config,
            feature_names=feature_names,
            config=config,
            dataset_metadata=dataset_metadata,
            reference_dataset_metadata=reference_dataset_metadata,
            framework=framework,
            adapter_name=adapter_name,
        )


def analyze_generalization(
    model: Any,
    X_train: Any = None,
    y_train: Any = None,
    X_test: Any = None,
    y_test: Any = None,
    *,
    task_type: TaskType | str | None = None,
    primary_metric: str | None = None,
    additional_metrics: Sequence[str] | None = None,
    config: GeneralizationConfig | None = None,
    learning_curve: bool | None = None,
    positive_label: str | int | float | bool | None = None,
    random_seed: int | None = None,
    model_metadata: ModelMetadata | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> GeneralizationResult:
    """Detect overfitting, underfitting, generalization gap, and learning curves."""
    with _client_from_args(sdk_config) as client:
        return client.analyze_generalization(
            model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            task_type=task_type,
            primary_metric=primary_metric,
            additional_metrics=additional_metrics,
            config=config,
            learning_curve=learning_curve,
            positive_label=positive_label,
            random_seed=random_seed,
            model_metadata=model_metadata,
            framework=framework,
            adapter_name=adapter_name,
        )


def compare_models(
    models: Mapping[str, Any] | Sequence[Any],
    X_test: Any,
    y_test: Any = None,
    *,
    X_train: Any = None,
    y_train: Any = None,
    task_type: TaskType | str | None = None,
    primary_metric: str | None = None,
    additional_metrics: Sequence[str] | None = None,
    positive_label: str | int | float | bool | None = None,
    config: ComparisonConfig | None = None,
    run_generalization: bool | None = None,
    run_robustness: bool | None = None,
    run_benchmark: bool | None = None,
    ranking_weights: RankingWeights | Mapping[str, Any] | None = None,
    constraints: BusinessConstraints | Mapping[str, Any] | None = None,
    soft_preferences: SoftPreferences | Mapping[str, Any] | None = None,
    benchmark_config: BenchmarkConfig | None = None,
    generalization_config: GeneralizationConfig | None = None,
    robustness_config: RobustnessConfig | None = None,
    artifact_paths: Mapping[str, Path | str] | None = None,
    training_times_seconds: Mapping[str, float] | None = None,
    model_load_times_ms: Mapping[str, float] | None = None,
    frameworks: Mapping[str, FrameworkType | str] | None = None,
    random_seed: int | None = None,
    fail_fast: bool | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> ModelComparisonResult:
    """Compare multiple ML models side-by-side locally via ModelComparisonEngine."""
    with _client_from_args(sdk_config) as client:
        return client.compare_models(
            models,
            X_test,
            y_test=y_test,
            X_train=X_train,
            y_train=y_train,
            task_type=task_type,
            primary_metric=primary_metric,
            additional_metrics=additional_metrics,
            positive_label=positive_label,
            config=config,
            run_generalization=run_generalization,
            run_robustness=run_robustness,
            run_benchmark=run_benchmark,
            ranking_weights=ranking_weights,
            constraints=constraints,
            soft_preferences=soft_preferences,
            benchmark_config=benchmark_config,
            generalization_config=generalization_config,
            robustness_config=robustness_config,
            artifact_paths=artifact_paths,
            training_times_seconds=training_times_seconds,
            model_load_times_ms=model_load_times_ms,
            frameworks=frameworks,
            random_seed=random_seed,
            fail_fast=fail_fast,
        )


def generate_recommendations(
    report: Any = None,
    *,
    evaluation: Any = None,
    data_quality: Any = None,
    generalization: Any = None,
    robustness: Any = None,
    perturbation: Any = None,
    drift: Any = None,
    explainability: Any = None,
    benchmark: Any = None,
    comparison: Any = None,
    advanced_testing: Any = None,
    config: AdvisorConfig | None = None,
    min_priority: RecommendationPriority | str | None = None,
    max_recommendations: int | None = None,
    include_informational: bool | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> AdvisorResult:
    """Analyze existing MetrivaAI audit results into prioritized improvement recommendations."""
    with _client_from_args(sdk_config) as client:
        return client.generate_recommendations(
            report=report,
            evaluation=evaluation,
            data_quality=data_quality,
            generalization=generalization,
            robustness=robustness,
            perturbation=perturbation,
            drift=drift,
            explainability=explainability,
            benchmark=benchmark,
            comparison=comparison,
            advanced_testing=advanced_testing,
            config=config,
            min_priority=min_priority,
            max_recommendations=max_recommendations,
            include_informational=include_informational,
        )


def calculate_model_health(
    report: Any = None,
    *,
    evaluation: Any = None,
    data_quality: Any = None,
    generalization: Any = None,
    robustness: Any = None,
    perturbation: Any = None,
    drift: Any = None,
    explainability: Any = None,
    benchmark: Any = None,
    comparison: Any = None,
    advanced_testing: Any = None,
    advisor_result: AdvisorResult | None = None,
    config: HealthScoreConfig | None = None,
    weights: HealthWeights | Mapping[str, float] | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> ModelHealthResult:
    """Compute a normalized 0-100 multi-dimensional Model Health Score."""
    with _client_from_args(sdk_config) as client:
        return client.calculate_model_health(
            report=report,
            evaluation=evaluation,
            data_quality=data_quality,
            generalization=generalization,
            robustness=robustness,
            perturbation=perturbation,
            drift=drift,
            explainability=explainability,
            benchmark=benchmark,
            comparison=comparison,
            advanced_testing=advanced_testing,
            advisor_result=advisor_result,
            config=config,
            weights=weights,
        )


def audit_model(
    model: Any,
    X: Any = None,
    y: Any = None,
    *,
    X_test: Any = None,
    y_test: Any = None,
    X_reference: Any = None,
    y_reference: Any = None,
    X_current: Any = None,
    y_current: Any = None,
    task_type: TaskType | str | None = None,
    task: TaskType | str | None = None,
    domain: ModelDomain | str | None = None,
    primary_metric: str | None = None,
    additional_metrics: Sequence[str] | None = None,
    evaluation_config: EvaluationConfig | None = None,
    feature_names: Sequence[str] | None = None,
    timestamp_column: str | None = None,
    timestamps: Sequence[Any] | None = None,
    test_timestamps: Sequence[Any] | None = None,
    annotations: Sequence[Any] | None = None,
    include_data_quality: bool = True,
    include_evaluation: bool = True,
    include_robustness: bool = True,
    include_perturbation: bool = True,
    include_drift: bool = True,
    include_explainability: bool = True,
    include_adversarial: bool = False,
    include_advisor: bool = True,
    include_health: bool = True,
    save_history: bool = False,
    history_dir: str | Path | None = None,
    generalization: GeneralizationResult | None = None,
    benchmark: Any = None,
    advanced_config: AdvancedTestingConfig | None = None,
    universal_config: UniversalAuditConfig | None = None,
    adversarial_config: AdversarialTestConfig | None = None,
    dataset_metadata: DatasetMetadata | None = None,
    reference_dataset_metadata: DatasetMetadata | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    config: MetrivaConfig | SDKConfig | None = None,
) -> ModelAuditReport:
    """Run a complete end-to-end local model audit returning ModelAuditReport."""
    with _client_from_args(config) as client:
        return client.audit_model(
            model,
            X,
            y=y,
            X_test=X_test,
            y_test=y_test,
            X_reference=X_reference,
            y_reference=y_reference,
            X_current=X_current,
            y_current=y_current,
            task_type=task_type,
            task=task,
            domain=domain,
            primary_metric=primary_metric,
            additional_metrics=additional_metrics,
            evaluation_config=evaluation_config,
            feature_names=feature_names,
            timestamp_column=timestamp_column,
            timestamps=timestamps,
            test_timestamps=test_timestamps,
            annotations=annotations,
            include_data_quality=include_data_quality,
            include_evaluation=include_evaluation,
            include_robustness=include_robustness,
            include_perturbation=include_perturbation,
            include_drift=include_drift,
            include_explainability=include_explainability,
            include_adversarial=include_adversarial,
            include_advisor=include_advisor,
            include_health=include_health,
            save_history=save_history,
            history_dir=history_dir,
            generalization=generalization,
            benchmark=benchmark,
            advanced_config=advanced_config,
            universal_config=universal_config,
            adversarial_config=adversarial_config,
            dataset_metadata=dataset_metadata,
            reference_dataset_metadata=reference_dataset_metadata,
            framework=framework,
            adapter_name=adapter_name,
        )


def build_report(
    report: Any = None,
    *,
    config: ReportConfig | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
    **kwargs: Any,
) -> StructuredAuditReport | StructuredComparisonReport:
    """Build a structured Phase 12 audit or comparison report without re-auditing."""
    with _client_from_args(sdk_config) as client:
        return client.build_report(report, config=config, **kwargs)


def show_report(
    report: Any,
    *,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    open_browser: bool | None = None,
    config: ReportConfig | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> ReportDashboard:
    """Create an offline interactive ReportDashboard for a MetrivaAI report."""
    with _client_from_args(sdk_config) as client:
        return client.show_report(
            report,
            output_path=output_path,
            overwrite=overwrite,
            open_browser=open_browser,
            config=config,
        )


def export_report(
    report: Any,
    output_path: str | Path | None = None,
    *,
    format: ReportExportFormat | str = ReportExportFormat.HTML,
    overwrite: bool = False,
    title: str | None = None,
    structured_json: bool = False,
    csv_table: str | None = None,
    config: ReportConfig | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> tuple[str, Path | None]:
    """Export any MetrivaAI report into HTML, PDF, JSON, CSV, or human format."""
    with _client_from_args(sdk_config) as client:
        return client.export_report(
            report,
            output_path=output_path,
            format=format,
            overwrite=overwrite,
            title=title,
            structured_json=structured_json,
            csv_table=csv_table,
            config=config,
        )


def save_report_history(
    report: Any,
    *,
    history_dir: str | Path | None = None,
    history_id: str | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> AuditHistoryEntry:
    """Save report metadata & redacted structured payload into local audit history."""
    with _client_from_args(sdk_config) as client:
        return client.save_report_history(
            report,
            history_dir=history_dir,
            history_id=history_id,
        )


def list_report_history(
    *,
    history_dir: str | Path | None = None,
    model_name: str | None = None,
    since: datetime | str | None = None,
    until: datetime | str | None = None,
    report_kind: str | None = None,
    limit: int | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> list[AuditHistoryEntry]:
    """List locally persisted historical audit entries matching optional filters."""
    with _client_from_args(sdk_config) as client:
        return client.list_report_history(
            history_dir=history_dir,
            model_name=model_name,
            since=since,
            until=until,
            report_kind=report_kind,
            limit=limit,
        )


def load_report_history(
    history_id: str,
    *,
    history_dir: str | Path | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> tuple[AuditHistoryEntry, StructuredAuditReport | StructuredComparisonReport]:
    """Load a previously stored historical audit report cleanly."""
    with _client_from_args(sdk_config) as client:
        return client.load_report_history(history_id, history_dir=history_dir)


def compare_report_history(
    baseline_id: str,
    current_id: str,
    *,
    history_dir: str | Path | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> AuditHistoryComparison:
    """Compare two locally stored historical audit entries where compatible."""
    with _client_from_args(sdk_config) as client:
        return client.compare_report_history(
            baseline_id,
            current_id,
            history_dir=history_dir,
        )


def assess_deployment(
    model: Any,
    X: Any = None,
    *,
    config: DeploymentConfig | None = None,
    constraints: DeploymentConstraints | None = None,
    soft_preferences: SoftDeploymentPreferences | None = None,
    batch_sizes: Sequence[int] | None = None,
    profile_gpu: bool | None = None,
    enable_concurrency: bool | None = None,
    num_workers: int | None = None,
    num_requests: int | None = None,
    allow_unsafe_concurrency: bool | None = None,
    benchmark_result: ModelBenchmarkResult | None = None,
    artifact_path: str | Path | None = None,
    model_name: str | None = None,
    model_load_time_ms: float | None = None,
    training_time_seconds: float | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    model_ref: str | Path | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> DeploymentAssessmentResult:
    """Assess production deployment readiness, latency, throughput, and constraints."""
    with _client_from_args(sdk_config) as client:
        return client.assess_deployment(
            model,
            X,
            config=config,
            constraints=constraints,
            soft_preferences=soft_preferences,
            batch_sizes=batch_sizes,
            profile_gpu=profile_gpu,
            enable_concurrency=enable_concurrency,
            num_workers=num_workers,
            num_requests=num_requests,
            allow_unsafe_concurrency=allow_unsafe_concurrency,
            benchmark_result=benchmark_result,
            artifact_path=artifact_path,
            model_name=model_name,
            model_load_time_ms=model_load_time_ms,
            training_time_seconds=training_time_seconds,
            framework=framework,
            adapter_name=adapter_name,
            model_ref=model_ref,
        )


def audit_universal_domain(
    model: Any,
    X: Any,
    y: Any = None,
    *,
    domain: ModelDomain | str | None = None,
    task_type: TaskType | str | None = None,
    primary_metric: str | None = None,
    additional_metrics: Sequence[str] | None = None,
    evaluation_config: EvaluationConfig | None = None,
    test_X: Any = None,
    test_y: Any = None,
    timestamp_column: str | None = None,
    timestamps: Sequence[Any] | None = None,
    test_timestamps: Sequence[Any] | None = None,
    annotations: Sequence[Any] | None = None,
    config: UniversalAuditConfig | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> UniversalDomainResult:
    """Audit a Vision, NLP, or Time Series model and/or dataset."""
    with _client_from_args(sdk_config) as client:
        return client.audit_universal_domain(
            model,
            X,
            y,
            domain=domain,
            task_type=task_type,
            primary_metric=primary_metric,
            additional_metrics=additional_metrics,
            evaluation_config=evaluation_config,
            test_X=test_X,
            test_y=test_y,
            timestamp_column=timestamp_column,
            timestamps=timestamps,
            test_timestamps=test_timestamps,
            annotations=annotations,
            config=config,
            framework=framework,
            adapter_name=adapter_name,
        )


def run_adversarial_test(
    model: Any,
    X: Any,
    y: Any = None,
    *,
    domain: ModelDomain | str = ModelDomain.TABULAR,
    regime: TestRegime | str = TestRegime.ADVERSARIAL_ROBUSTNESS,
    epsilon: float = 0.05,
    max_char_edits: int = 2,
    random_seed: int | None = None,
    config: AdversarialTestConfig | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> AdversarialAssessmentReport:
    """Run bounded empirical defensive perturbation tests with explicit non-certification."""
    with _client_from_args(sdk_config) as client:
        return client.run_adversarial_test(
            model,
            X,
            y,
            domain=domain,
            regime=regime,
            epsilon=epsilon,
            max_char_edits=max_char_edits,
            random_seed=random_seed,
            config=config,
            framework=framework,
            adapter_name=adapter_name,
        )


def inspect_dataset_preparation(
    data: Any,
    *,
    target: Any = None,
    feature_names: Sequence[str] | None = None,
    config: PreparationConfig | None = None,
    model: Any = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> PreparationInspectionResult:
    """Stateless wrapper around ``MetrivaClient.inspect_dataset_preparation``."""
    with _client_from_args(sdk_config) as client:
        return client.inspect_dataset_preparation(
            data,
            target=target,
            feature_names=feature_names,
            config=config,
            model=model,
            framework=framework,
            adapter_name=adapter_name,
        )


def check_model_compatibility(
    model: Any,
    data: Any,
    *,
    target: Any = None,
    feature_names: Sequence[str] | None = None,
    config: PreparationConfig | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> ModelCompatibilityReport:
    """Stateless wrapper around ``MetrivaClient.check_model_compatibility``."""
    with _client_from_args(sdk_config) as client:
        return client.check_model_compatibility(
            model,
            data,
            target=target,
            feature_names=feature_names,
            config=config,
            framework=framework,
            adapter_name=adapter_name,
        )


def prepare_dataset(
    data: Any,
    *,
    eval_data: Any | None = None,
    target: Any = None,
    eval_target: Any | None = None,
    feature_names: Sequence[str] | None = None,
    config: PreparationConfig | None = None,
    model: Any = None,
    eval_fraction: float | None = None,
    split_role: str = "train",
    export_stem: str | None = None,
    framework: FrameworkType | str | None = None,
    adapter_name: str | None = None,
    sdk_config: MetrivaConfig | SDKConfig | None = None,
) -> PreparedDatasetBundle:
    """Stateless wrapper around ``MetrivaClient.prepare_dataset``."""
    with _client_from_args(sdk_config) as client:
        return client.prepare_dataset(
            data,
            eval_data=eval_data,
            target=target,
            eval_target=eval_target,
            feature_names=feature_names,
            config=config,
            model=model,
            eval_fraction=eval_fraction,
            split_role=split_role,
            export_stem=export_stem,
            framework=framework,
            adapter_name=adapter_name,
        )


__all__ = [
    "analyze_generalization",
    "assess_deployment",
    "audit_data_quality",
    "audit_model",
    "audit_universal_domain",
    "build_report",
    "calculate_model_health",
    "check_model_compatibility",
    "compare_models",
    "compare_report_history",
    "detect_model_drift",
    "evaluate_model",
    "explain_model",
    "export_report",
    "generate_recommendations",
    "inspect_dataset_preparation",
    "inspect_model_artifact",
    "list_report_history",
    "load_model",
    "load_report_history",
    "load_sdk_config",
    "prepare_dataset",
    "run_advanced_testing",
    "run_adversarial_test",
    "run_perturbation_analysis",
    "run_robustness_test",
    "save_report_history",
    "show_report",
]
