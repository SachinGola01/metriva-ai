"""MetrivaClient: Stateful, local-first Python SDK client orchestrating shared Core Engines."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from metriva.adapters import (
    AdapterRegistry,
    ArtifactInspectionResult,
    BaseModelAdapter,
    get_default_registry,
    inspect_artifact,
)
from metriva.advanced_testing import (
    AdvancedTestingConfig,
    AdvancedTestingEngine,
    AdvancedTestingResult,
)
from metriva.ai import (
    AdvisorConfig,
    AdvisorResult,
    HealthScoreConfig,
    HealthWeights,
    ImprovementAdvisorEngine,
    ModelHealthEngine,
    ModelHealthResult,
    RecommendationPriority,
)
from metriva.benchmarking import (
    BenchmarkConfig,
    BenchmarkEngine,
    ModelBenchmarkResult,
)
from metriva.comparison import (
    BusinessConstraints,
    ComparisonConfig,
    ModelComparisonEngine,
    ModelComparisonResult,
    RankingWeights,
    SoftPreferences,
)
from metriva.core.config import MetrivaConfig
from metriva.core.enums import (
    AuditStatus,
    DatasetFormat,
    FrameworkType,
    ModelDomain,
    TaskType,
)
from metriva.core.exceptions import MetrivaError, ModelLoadError, SecurityError
from metriva.core.logging import configure_logging
from metriva.core.models import AuditResult, DatasetMetadata, EvaluationConfig, ModelMetadata
from metriva.core.validation import (
    infer_domain_from_task,
    normalize_model_domain,
    normalize_task_type,
)
from metriva.data_quality import DataQualityConfig, DataQualityEngine, DataQualityResult
from metriva.deployment import (
    ConcurrencyConfig,
    DeploymentAssessmentResult,
    DeploymentConfig,
    DeploymentConstraints,
    DeploymentReadinessEngine,
    SoftDeploymentPreferences,
)
from metriva.drift import DriftConfig, DriftDetectionEngine, DriftResult
from metriva.evaluation import EvaluationEngine, EvaluationResult, MetricRegistry
from metriva.explainability import ExplainabilityConfig, ExplainabilityEngine, ExplainabilityResult
from metriva.generalization import (
    GeneralizationConfig,
    GeneralizationEngine,
    GeneralizationResult,
)
from metriva.preparation import (
    DataPreparationEngine,
    ErrorRecoveryTranslator,
    ModelCompatibilityReport,
    ModelCompatibilityStatus,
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
    ReportingEngine,
    StructuredAuditReport,
    StructuredComparisonReport,
)
from metriva.robustness import (
    PerturbationAnalysisReport,
    PerturbationAnalyzer,
    PerturbationConfig,
    RobustnessConfig,
    RobustnessEngine,
    RobustnessResult,
)
from metriva.sdk.config import SDKConfig, resolve_sdk_config
from metriva.sdk.exceptions import SDKError
from metriva.sdk.results import ModelAuditReport, summarize_result
from metriva.sdk.serialization import save_json, to_dict, to_json
from metriva.sdk.utils import (
    build_evaluation_config,
    default_additional_metrics_for_task,
    normalize_optional_framework,
)
from metriva.universal import (
    AdversarialAssessmentReport,
    AdversarialTestConfig,
    TestRegime,
    UniversalAuditConfig,
    UniversalAuditEngine,
    UniversalDomainResult,
)

_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pkl",
        ".pickle",
        ".joblib",
        ".onnx",
        ".safetensors",
        ".pt",
        ".pth",
        ".keras",
        ".h5",
        ".hdf5",
        ".ubj",
        ".json",
    }
)


def _is_artifact_path_candidate(model: Any) -> bool:
    if isinstance(model, Path):
        return True
    if isinstance(model, str):
        text = model.strip()
        if not text:
            return False
        candidate = Path(text)
        return candidate.exists() or candidate.suffix.lower() in _ARTIFACT_EXTENSIONS
    return False


def _infer_dataset_metadata(
    X: Any,
    *,
    dataset_name: str = "sdk-dataset",
    target_column: str | None = None,
    feature_names: Sequence[str] | None = None,
) -> DatasetMetadata:
    row_count: int | None = None
    feature_count: int | None = None
    cols: list[str] = list(feature_names) if feature_names is not None else []
    fmt = DatasetFormat.IN_MEMORY
    if type(X).__name__ == "DataFrame" and type(X).__module__.startswith("pandas"):
        row_count = int(X.shape[0])
        feature_count = int(X.shape[1])
        if not cols:
            cols = [str(c) for c in X.columns]
        fmt = DatasetFormat.PANDAS
    elif hasattr(X, "shape") and isinstance(X.shape, tuple):
        if len(X.shape) == 1:
            row_count = int(X.shape[0])
            feature_count = 1
        elif len(X.shape) >= 2:
            row_count = int(X.shape[0])
            feature_count = int(X.shape[1])
        fmt = DatasetFormat.NUMPY
    elif isinstance(X, Sequence) and not isinstance(X, (str, bytes)):
        row_count = len(X)
    if feature_count is not None and len(cols) != feature_count:
        cols = []
    return DatasetMetadata(
        dataset_name=dataset_name,
        row_count=row_count,
        feature_count=feature_count,
        target_column=target_column,
        feature_names=cols,
        dataset_format=fmt,
    )


class MetrivaClient:
    """Ergonomic, local-first Python SDK client backed by shared MetrivaAI Core Engines."""

    def __init__(
        self,
        config: MetrivaConfig | SDKConfig | None = None,
        *,
        config_path: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
        overrides: Mapping[str, Any] | None = None,
        adapter_registry: AdapterRegistry | None = None,
        metric_registry: MetricRegistry | None = None,
    ) -> None:
        self.sdk_config: SDKConfig = resolve_sdk_config(
            config,
            config_path=config_path,
            environ=environ,
            overrides=overrides,
        )
        self.core_config: MetrivaConfig = self.sdk_config.core
        self.adapter_registry: AdapterRegistry = adapter_registry or get_default_registry()
        self.evaluation_engine: EvaluationEngine = EvaluationEngine(metric_registry=metric_registry)
        self.data_quality_engine: DataQualityEngine = DataQualityEngine()
        self.perturbation_analyzer: PerturbationAnalyzer = PerturbationAnalyzer()
        self.robustness_engine: RobustnessEngine = RobustnessEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.drift_engine: DriftDetectionEngine = DriftDetectionEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.explainability_engine: ExplainabilityEngine = ExplainabilityEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.generalization_engine: GeneralizationEngine = GeneralizationEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.benchmark_engine: BenchmarkEngine = BenchmarkEngine()
        self.deployment_engine: DeploymentReadinessEngine = DeploymentReadinessEngine()
        self.preparation_engine: DataPreparationEngine = DataPreparationEngine()
        self.universal_engine: UniversalAuditEngine = UniversalAuditEngine(
            evaluation_engine=self.evaluation_engine
        )
        self.comparison_engine: ModelComparisonEngine = ModelComparisonEngine(
            adapter_registry=self.adapter_registry,
            evaluation_engine=self.evaluation_engine,
            generalization_engine=self.generalization_engine,
            robustness_engine=self.robustness_engine,
            benchmark_engine=self.benchmark_engine,
        )
        self.advisor_engine: ImprovementAdvisorEngine = ImprovementAdvisorEngine()
        self.health_engine: ModelHealthEngine = ModelHealthEngine(
            advisor_engine=self.advisor_engine
        )
        self.reporting_engine: ReportingEngine = ReportingEngine(
            default_config=self.sdk_config.reporting
        )
        self.advanced_testing_engine: AdvancedTestingEngine = AdvancedTestingEngine(
            evaluation_engine=self.evaluation_engine,
            data_quality_engine=self.data_quality_engine,
            robustness_engine=self.robustness_engine,
            perturbation_analyzer=self.perturbation_analyzer,
            drift_engine=self.drift_engine,
            explainability_engine=self.explainability_engine,
        )
        self._closed: bool = False

        if self.sdk_config.configure_sdk_logging:
            self._logger = configure_logging(
                level=self.core_config.logging.level,
                log_format=self.core_config.logging.format,
                logger_name=self.core_config.logging.logger_name,
            )
        else:
            self._logger = configure_logging(logger_name=self.core_config.logging.logger_name)

    @property
    def closed(self) -> bool:
        """Return True after ``close()`` or context-manager exit."""
        return self._closed

    def __enter__(self) -> MetrivaClient:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Mark client lifecycle closed and release references cleanly."""
        self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise SDKError(
                "MetrivaClient has already been closed; create a new MetrivaClient instance."
            )

    def inspect_artifact(self, path: str | Path) -> ArtifactInspectionResult:
        """Safely inspect a saved model artifact without deserializing or executing it."""
        self._ensure_open()
        return inspect_artifact(path)

    def load_model(
        self,
        model: Any,
        *,
        framework: FrameworkType | str | None = None,
        adapter_name: str | None = None,
        model_ref: str | Path | None = None,
        validate: bool = True,
    ) -> BaseModelAdapter:
        """Resolve an in-memory model or adapter into a validated BaseModelAdapter.

        Filesystem paths are inspected safely without deserialization: untrusted binary
        artifacts are never loaded automatically with pickle/joblib/torch.load.
        """
        self._ensure_open()
        if isinstance(model, BaseModelAdapter):
            if validate:
                model.validate_model()
            return model

        if _is_artifact_path_candidate(model):
            inspection = inspect_artifact(model)
            if not inspection.exists:
                raise ModelLoadError(
                    f"Model artifact path does not exist: '{inspection.path}'.",
                    context={"path": str(inspection.path)},
                )
            raise SecurityError(
                "Refusing to deserialize saved model artifact automatically in load_model(). "
                "Load trusted models explicitly in Python memory or call inspect_artifact() "
                "for non-executing format inspection.",
                context={
                    "path": str(inspection.path),
                    "detected_format": inspection.detected_format.value,
                    "requires_trust_opt_in": inspection.requires_trust_opt_in,
                },
            )

        norm_fw = normalize_optional_framework(framework)
        return self.adapter_registry.get_adapter(
            model,
            framework=norm_fw,
            adapter_name=adapter_name,
            model_ref=model_ref,
            validate=validate,
        )

    def evaluate_model(
        self,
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
    ) -> EvaluationResult:
        """Evaluate a model through Universal Adapters and EvaluationEngine."""
        self._ensure_open()
        adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
        inspected_meta = model_metadata or adapter.inspect_metadata()
        resolved_eval_cfg = build_evaluation_config(
            evaluation_config=evaluation_config,
            task_type=task_type,
            inferred_model_task=inspected_meta.task_type,
            default_task=self.core_config.evaluation.default_task,
            primary_metric=primary_metric,
            additional_metrics=additional_metrics,
            positive_label=positive_label,
            random_seed=(
                random_seed if random_seed is not None else self.core_config.evaluation.random_seed
            ),
            evaluation_options=evaluation_options,
        )
        return self.evaluation_engine.evaluate(
            adapter=adapter,
            X_test=X_test,
            y_test=y_test,
            config=resolved_eval_cfg,
            model_metadata=inspected_meta,
            dataset_metadata=dataset_metadata,
        )

    def audit_data_quality(
        self,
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
        """Run Data Quality & Data Leakage Detection without mutating input data."""
        self._ensure_open()
        resolved_cfg = config or self.sdk_config.data_quality
        updates: dict[str, Any] = {}
        if target_column is not None:
            updates["target_column"] = target_column
        if task_type is not None:
            updates["task_type"] = (
                task_type
                if isinstance(task_type, TaskType)
                else TaskType(str(task_type).strip().lower())
            )
        if timestamp_column is not None:
            updates["timestamp_column"] = timestamp_column
        if split_column is not None:
            updates["split_column"] = split_column
        if updates:
            resolved_cfg = resolved_cfg.model_copy(update=updates)

        return self.data_quality_engine.audit(
            data,
            target=target,
            test_data=test_data,
            test_target=test_target,
            feature_names=feature_names,
            config=resolved_cfg,
            metadata=metadata,
        )

    def run_robustness_test(
        self,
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
        """Run Model Robustness Testing through the shared Core Engine."""
        self._ensure_open()
        adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
        meta = adapter.inspect_metadata()
        eval_cfg = build_evaluation_config(
            evaluation_config=evaluation_config,
            task_type=task_type,
            inferred_model_task=meta.task_type,
            default_task=self.core_config.evaluation.default_task,
            primary_metric=primary_metric,
            random_seed=self.core_config.evaluation.random_seed,
        )
        return self.robustness_engine.test(
            adapter,
            X,
            y,
            evaluation_config=eval_cfg,
            config=config or self.sdk_config.robustness,
            feature_names=feature_names,
            dataset_metadata=dataset_metadata,
        )

    def run_perturbation_analysis(
        self,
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
        """Run controlled perturbation sensitivity analysis without mutating inputs."""
        self._ensure_open()
        adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
        resolved_task = (
            task_type
            if isinstance(task_type, TaskType)
            else (
                TaskType(str(task_type).strip().lower())
                if task_type is not None
                else adapter.inspect_metadata().task_type
            )
        )
        return self.perturbation_analyzer.analyze(
            adapter,
            X,
            task_type=resolved_task,
            feature_names=feature_names,
            config=config or self.sdk_config.perturbation,
            dataset_metadata=dataset_metadata,
        )

    def detect_model_drift(
        self,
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
        """Detect input covariate, prediction, and labeled concept drift."""
        self._ensure_open()
        adapter = (
            self.load_model(model, framework=framework, adapter_name=adapter_name)
            if model is not None
            else None
        )
        resolved_eval_cfg = (
            build_evaluation_config(
                evaluation_config=evaluation_config,
                task_type=task_type,
                inferred_model_task=adapter.inspect_metadata().task_type if adapter else None,
                default_task=self.core_config.evaluation.default_task,
                primary_metric=primary_metric,
                random_seed=self.core_config.evaluation.random_seed,
            )
            if (
                evaluation_config is not None or task_type is not None or primary_metric is not None
            )
            else None
        )
        return self.drift_engine.detect(
            reference_data,
            current_data,
            model=adapter,
            y_reference=y_reference,
            y_current=y_current,
            reference_predictions=reference_predictions,
            current_predictions=current_predictions,
            reference_probabilities=reference_probabilities,
            current_probabilities=current_probabilities,
            evaluation_config=resolved_eval_cfg,
            feature_names=feature_names,
            config=config or self.sdk_config.drift,
        )

    def explain_model(
        self,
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
        """Generate global and local model explanations cleanly."""
        self._ensure_open()
        adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
        meta = adapter.inspect_metadata()
        resolved_eval_cfg = (
            build_evaluation_config(
                evaluation_config=evaluation_config,
                task_type=task_type,
                inferred_model_task=meta.task_type,
                default_task=self.core_config.evaluation.default_task,
                primary_metric=primary_metric,
                random_seed=self.core_config.evaluation.random_seed,
            )
            if (y is not None or evaluation_config is not None or task_type is not None)
            else None
        )
        return self.explainability_engine.explain(
            adapter,
            X,
            y=y,
            evaluation_config=resolved_eval_cfg,
            feature_names=feature_names,
            config=config or self.sdk_config.explainability,
            dataset_metadata=dataset_metadata,
        )

    def run_advanced_testing(
        self,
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
        """Coordinate quality, robustness, perturbation, drift, and explainability tests."""
        self._ensure_open()
        adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
        meta = adapter.inspect_metadata()
        resolved_eval_cfg = (
            build_evaluation_config(
                evaluation_config=evaluation_config,
                task_type=task_type,
                inferred_model_task=meta.task_type,
                default_task=self.core_config.evaluation.default_task,
                primary_metric=primary_metric,
                additional_metrics=additional_metrics,
                random_seed=self.core_config.evaluation.random_seed,
            )
            if (
                evaluation_config is not None
                or y is not None
                or y_current is not None
                or y_reference is not None
                or task_type is not None
            )
            else None
        )
        return self.advanced_testing_engine.run(
            adapter,
            X=X,
            y=y,
            X_reference=X_reference,
            y_reference=y_reference,
            X_current=X_current,
            y_current=y_current,
            evaluation_config=resolved_eval_cfg,
            feature_names=feature_names,
            config=config or self.sdk_config.advanced_testing,
            dataset_metadata=dataset_metadata,
            reference_dataset_metadata=reference_dataset_metadata,
        )

    def analyze_generalization(
        self,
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
    ) -> GeneralizationResult:
        """Analyze overfitting, underfitting, generalization gaps, and learning curves."""
        self._ensure_open()
        adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
        base_cfg = config or self.sdk_config.generalization
        updates: dict[str, Any] = {}
        if task_type is not None:
            updates["task_type"] = normalize_task_type(task_type)
        if primary_metric is not None:
            updates["primary_metric"] = primary_metric
        if additional_metrics is not None:
            updates["additional_metrics"] = list(additional_metrics)
        if random_seed is not None:
            updates["random_seed"] = random_seed
        if learning_curve is not None or random_seed is not None:
            lc_updates: dict[str, Any] = {}
            if learning_curve is not None:
                lc_updates["enabled"] = learning_curve
            if random_seed is not None:
                lc_updates["random_seed"] = random_seed
            updates["learning_curve"] = base_cfg.learning_curve.model_copy(update=lc_updates)

        resolved_cfg = base_cfg.model_copy(update=updates) if updates else base_cfg
        return self.generalization_engine.analyze(
            adapter,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            config=resolved_cfg,
            model_metadata=model_metadata,
            positive_label=positive_label,
        )

    def compare_models(
        self,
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
    ) -> ModelComparisonResult:
        """Compare multiple ML models across metrics, generalization, robustness, and compute."""
        self._ensure_open()

        # Validate any filesystem model path candidates upfront so SecurityError cannot be bypassed.
        if isinstance(models, Mapping):
            for candidate in models.values():
                if _is_artifact_path_candidate(candidate):
                    self.load_model(candidate, validate=False)
        elif isinstance(models, Sequence) and not isinstance(models, (str, bytes)):
            for item in models:
                candidate = item[1] if isinstance(item, tuple) and len(item) == 2 else item
                if _is_artifact_path_candidate(candidate):
                    self.load_model(candidate, validate=False)

        base_cfg = config or self.sdk_config.comparison
        updates: dict[str, Any] = {}
        if task_type is not None:
            updates["task_type"] = normalize_task_type(task_type)
        if primary_metric is not None:
            updates["primary_metric"] = primary_metric
        if additional_metrics is not None:
            updates["additional_metrics"] = list(additional_metrics)
        if positive_label is not None:
            updates["positive_label"] = positive_label
        if run_generalization is not None:
            updates["run_generalization"] = run_generalization
        if run_robustness is not None:
            updates["run_robustness"] = run_robustness
        if run_benchmark is not None:
            updates["run_benchmark"] = run_benchmark
        if ranking_weights is not None:
            updates["ranking_weights"] = (
                ranking_weights
                if isinstance(ranking_weights, RankingWeights)
                else RankingWeights.model_validate(dict(ranking_weights))
            )
        if constraints is not None:
            updates["constraints"] = (
                constraints
                if isinstance(constraints, BusinessConstraints)
                else BusinessConstraints.model_validate(dict(constraints))
            )
        if soft_preferences is not None:
            updates["soft_preferences"] = (
                soft_preferences
                if isinstance(soft_preferences, SoftPreferences)
                else SoftPreferences.model_validate(dict(soft_preferences))
            )
        if benchmark_config is not None:
            updates["benchmark"] = benchmark_config
        if generalization_config is not None:
            updates["generalization"] = generalization_config
        if robustness_config is not None:
            updates["robustness"] = robustness_config
        if random_seed is not None:
            updates["random_seed"] = random_seed
        if fail_fast is not None:
            updates["fail_fast"] = fail_fast

        resolved_cfg = base_cfg.model_copy(update=updates) if updates else base_cfg
        return self.comparison_engine.compare(
            models,
            X_test,
            y_test=y_test,
            X_train=X_train,
            y_train=y_train,
            config=resolved_cfg,
            artifact_paths=artifact_paths,
            training_times_seconds=training_times_seconds,
            model_load_times_ms=model_load_times_ms,
            frameworks=frameworks,
        )

    def generate_recommendations(
        self,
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
    ) -> AdvisorResult:
        """Analyze audit results into traceable issues, root causes, and prioritized actions."""
        self._ensure_open()
        base_cfg = config or self.sdk_config.advisor
        updates: dict[str, Any] = {}
        if min_priority is not None:
            updates["min_priority"] = (
                min_priority
                if isinstance(min_priority, RecommendationPriority)
                else RecommendationPriority(str(min_priority).strip().lower())
            )
        if max_recommendations is not None:
            updates["max_recommendations"] = max_recommendations
        if include_informational is not None:
            updates["include_informational"] = include_informational
        resolved_cfg = base_cfg.model_copy(update=updates) if updates else base_cfg

        return self.advisor_engine.advise(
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
            config=resolved_cfg,
        )

    def calculate_model_health(
        self,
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
    ) -> ModelHealthResult:
        """Compute normalized 0-100 multi-dimensional Model Health Score with coverage."""
        self._ensure_open()
        base_cfg = config or self.sdk_config.health
        if weights is not None:
            resolved_weights = (
                weights
                if isinstance(weights, HealthWeights)
                else HealthWeights.model_validate(dict(weights))
            )
            base_cfg = base_cfg.model_copy(update={"weights": resolved_weights})

        return self.health_engine.calculate(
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
            config=base_cfg,
        )

    def audit_model(
        self,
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
        preparation_config: PreparationConfig | None = None,
        auto_prepare: bool = False,
    ) -> ModelAuditReport:
        """Execute a complete end-to-end local model audit returning ModelAuditReport."""
        self._ensure_open()
        started_at = datetime.now(timezone.utc)
        start_perf = time.perf_counter()
        resolved_X = X if X is not None else X_test
        resolved_y = y if y is not None else y_test
        if resolved_X is None:
            raise SDKError("audit_model requires either `X` or `X_test` dataset input.")

        try:
            adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
            model_meta = adapter.inspect_metadata()
            prep_bundle: PreparedDatasetBundle | None = None
            compat_report: ModelCompatibilityReport | None = None
            if auto_prepare or preparation_config is not None:
                prep_cfg = preparation_config or PreparationConfig()
                compat_report = self.preparation_engine.check_compatibility(
                    data=resolved_X,
                    model=adapter,
                    target=resolved_y,
                    feature_names=list(feature_names) if feature_names is not None else None,
                    config=prep_cfg,
                )
                if compat_report.status == ModelCompatibilityStatus.INCOMPATIBLE:
                    reason = "; ".join(compat_report.blocking_reasons) or compat_report.summary
                    raise SDKError(
                        reason,
                        context={
                            "compatibility_report": compat_report.model_dump(mode="json"),
                            "actionable_error": ErrorRecoveryTranslator.translate(
                                reason
                            ).model_dump(mode="json"),
                        },
                    )
                prep_bundle = self.preparation_engine.prepare(
                    resolved_X,
                    target=resolved_y,
                    feature_names=list(feature_names) if feature_names is not None else None,
                    config=prep_cfg,
                    model=adapter,
                )
                resolved_X = prep_bundle.train_features
                if prep_bundle.train_target is not None:
                    resolved_y = prep_bundle.train_target
                if prep_bundle.feature_columns:
                    feature_names = prep_bundle.feature_columns

            resolved_names = feature_names or (
                model_meta.input_features if model_meta.input_features else None
            )
            eff_task_arg = task_type if task_type is not None else task
            ds_meta = dataset_metadata or _infer_dataset_metadata(
                resolved_X,
                feature_names=resolved_names,
                target_column=(
                    evaluation_config.target_column if evaluation_config is not None else None
                ),
            )
            eval_cfg = build_evaluation_config(
                evaluation_config=evaluation_config,
                task_type=eff_task_arg,
                inferred_model_task=model_meta.task_type,
                default_task=self.core_config.evaluation.default_task,
                primary_metric=primary_metric,
                additional_metrics=additional_metrics,
                random_seed=self.core_config.evaluation.random_seed,
            )
            resolved_domain = (
                normalize_model_domain(domain)
                if domain is not None
                else infer_domain_from_task(eval_cfg.task_type)
            )
            if (
                evaluation_config is None
                and additional_metrics is None
                and resolved_domain == ModelDomain.TABULAR
                and not eval_cfg.additional_metrics
            ):
                caps = adapter.get_capabilities()
                auto_extras = [
                    m
                    for m in default_additional_metrics_for_task(
                        eval_cfg.task_type,
                        has_probabilities=(caps.predict_proba is True),
                    )
                    if m != eval_cfg.primary_metric
                ]
                if auto_extras:
                    eval_cfg = eval_cfg.model_copy(update={"additional_metrics": auto_extras})

            if resolved_domain != ModelDomain.TABULAR:
                base_u = universal_config or self.sdk_config.universal
                u_updates: dict[str, Any] = {
                    "include_data_quality": include_data_quality,
                    "include_evaluation": include_evaluation,
                    "include_robustness": include_robustness,
                    "include_adversarial": include_adversarial,
                }
                if adversarial_config is not None:
                    u_updates["adversarial"] = adversarial_config
                resolved_u_cfg = base_u.model_copy(update=u_updates)
                univ_res = self.universal_engine.audit(
                    adapter,
                    resolved_X,
                    resolved_y,
                    domain=resolved_domain,
                    task_type=eval_cfg.task_type,
                    primary_metric=primary_metric or eval_cfg.primary_metric,
                    additional_metrics=additional_metrics,
                    evaluation_config=evaluation_config,
                    test_X=X_current,
                    test_y=y_current,
                    timestamp_column=timestamp_column,
                    timestamps=timestamps,
                    test_timestamps=test_timestamps,
                    annotations=annotations,
                    config=resolved_u_cfg,
                    model_metadata=model_meta,
                    dataset_metadata=ds_meta,
                )
                eval_u_res = univ_res.evaluation
                metrics_map = eval_u_res.to_audit_result_metrics() if eval_u_res is not None else {}
                if univ_res.object_detection is not None:
                    od = univ_res.object_detection
                    metrics_map = {
                        "map": od.map,
                        "precision": od.precision,
                        "recall": od.recall,
                        "f1": od.f1,
                    }
                elif univ_res.anomaly_evaluation is not None:
                    an = univ_res.anomaly_evaluation
                    metrics_map = {
                        "f1": an.f1,
                        "precision": an.precision,
                        "recall": an.recall,
                        "false_positive_rate": an.false_positive_rate,
                    }
                u_warnings = list(univ_res.warnings)
                completed_at = datetime.now(timezone.utc)
                u_status = (
                    AuditStatus.COMPLETED_WITH_WARNINGS if u_warnings else AuditStatus.COMPLETED
                )
                audit_contract = AuditResult(
                    model=model_meta.model_copy(
                        update={"domain": resolved_domain, "task_type": eval_cfg.task_type}
                    ),
                    dataset=ds_meta.model_copy(
                        update={
                            "domain": resolved_domain,
                            "timestamp_column": timestamp_column,
                        }
                    ),
                    task_type=eval_cfg.task_type,
                    metrics=metrics_map,
                    status=u_status,
                    warnings=u_warnings,
                    started_at=started_at,
                    completed_at=completed_at,
                )
                u_scores: dict[str, float | None] = {k: float(v) for k, v in metrics_map.items()}
                u_advisor_res: AdvisorResult | None = None
                if include_advisor:
                    u_advisor_res = self.advisor_engine.advise(
                        evaluation=eval_u_res,
                        benchmark=benchmark,
                        universal=univ_res,
                        config=self.sdk_config.advisor,
                    )
                u_health_res: ModelHealthResult | None = None
                if include_health:
                    u_health_res = self.health_engine.calculate(
                        evaluation=eval_u_res,
                        benchmark=benchmark,
                        universal=univ_res,
                        advisor_result=u_advisor_res,
                        config=self.sdk_config.health,
                    )
                    u_scores["overall_health_score"] = u_health_res.overall_score
                report_obj = ModelAuditReport(
                    audit_id=audit_contract.audit_id,
                    model_metadata=audit_contract.model,
                    dataset_metadata=audit_contract.dataset,
                    evaluation_config=eval_cfg,
                    audit_result=audit_contract,
                    evaluation=eval_u_res,
                    generalization=generalization,
                    benchmark=benchmark,
                    universal_domain=univ_res,
                    advisor=u_advisor_res,
                    health=u_health_res,
                    scores=u_scores,
                    warnings=u_warnings,
                    execution_metadata={
                        "execution_mode": self.core_config.project.execution_mode.value,
                        "local_first": self.core_config.security.local_execution,
                        "domain": resolved_domain.value,
                    },
                    duration_seconds=max(0.0, time.perf_counter() - start_perf),
                    audited_at=completed_at,
                )
                if save_history:
                    self.reporting_engine.save_history(report_obj, history_dir=history_dir)
                return report_obj

            base_adv = advanced_config or self.sdk_config.advanced_testing
            adv_cfg = base_adv.model_copy(
                update={
                    "run_data_quality": include_data_quality,
                    "run_robustness": (
                        include_robustness and (resolved_y is not None or y_current is not None)
                    ),
                    "run_perturbation": include_perturbation,
                    "run_drift": include_drift and (X_current is not None),
                    "run_explainability": include_explainability,
                }
            )

            adv_res = self.advanced_testing_engine.run(
                adapter,
                X=resolved_X,
                y=resolved_y,
                X_reference=X_reference,
                y_reference=y_reference,
                X_current=X_current,
                y_current=y_current,
                evaluation_config=eval_cfg,
                feature_names=resolved_names,
                config=adv_cfg,
                dataset_metadata=ds_meta,
                reference_dataset_metadata=reference_dataset_metadata,
            )

            eval_res = adv_res.baseline_evaluation
            if not include_evaluation:
                eval_res = None
            elif eval_res is None and (
                eval_cfg.task_type == TaskType.CLUSTERING or resolved_y is not None
            ):
                eval_res = self.evaluation_engine.evaluate(
                    adapter=adapter,
                    X_test=resolved_X,
                    y_test=resolved_y,
                    config=eval_cfg,
                    model_metadata=model_meta,
                    dataset_metadata=ds_meta,
                )

            dq_res = adv_res.data_quality_result
            metrics_map = eval_res.to_audit_result_metrics() if eval_res is not None else {}
            warnings = list(adv_res.warnings)
            if eval_res is not None and adv_res.baseline_evaluation is None:
                warnings.extend(eval_res.warnings)
            warnings = list(dict.fromkeys(warnings))

            has_failures = bool(adv_res.failed_checks)
            if has_failures or warnings:
                status = AuditStatus.COMPLETED_WITH_WARNINGS
            else:
                status = AuditStatus.COMPLETED

            completed_at = datetime.now(timezone.utc)
            tab_model_meta = (
                model_meta.model_copy(update={"domain": resolved_domain})
                if model_meta.domain is None
                else model_meta
            )
            tab_ds_meta = (
                ds_meta.model_copy(update={"domain": resolved_domain})
                if ds_meta.domain is None
                else ds_meta
            )
            audit_contract = AuditResult(
                model=tab_model_meta,
                dataset=tab_ds_meta,
                task_type=eval_cfg.task_type,
                metrics=metrics_map,
                status=status,
                warnings=warnings,
                diagnostics={"failed_checks": dict(adv_res.failed_checks)},
                module_summaries={
                    k: {"status": v.value} for k, v in adv_res.check_statuses.items()
                },
                started_at=started_at,
                completed_at=completed_at,
            )

            scores: dict[str, float | None] = {
                "data_quality_score": adv_res.scores.data_quality_score,
                "robustness_score": adv_res.scores.robustness_score,
                "prediction_stability_score": adv_res.scores.prediction_stability_score,
                "drift_severity_score": adv_res.scores.data_drift_severity_score,
            }
            if metrics_map and eval_cfg.primary_metric in metrics_map:
                scores[f"primary_metric.{eval_cfg.primary_metric}"] = metrics_map[
                    eval_cfg.primary_metric
                ]

            advisor_res: AdvisorResult | None = None
            if include_advisor:
                advisor_res = self.advisor_engine.advise(
                    evaluation=eval_res,
                    data_quality=dq_res,
                    generalization=generalization,
                    benchmark=benchmark,
                    advanced_testing=adv_res,
                    config=self.sdk_config.advisor,
                )

            health_res: ModelHealthResult | None = None
            if include_health:
                health_res = self.health_engine.calculate(
                    evaluation=eval_res,
                    data_quality=dq_res,
                    generalization=generalization,
                    benchmark=benchmark,
                    advanced_testing=adv_res,
                    advisor_result=advisor_res,
                    config=self.sdk_config.health,
                )
                scores["overall_health_score"] = health_res.overall_score

            report_obj = ModelAuditReport(
                audit_id=audit_contract.audit_id,
                model_metadata=tab_model_meta,
                dataset_metadata=tab_ds_meta,
                evaluation_config=eval_cfg,
                audit_result=audit_contract,
                data_quality=dq_res,
                evaluation=eval_res,
                generalization=generalization,
                benchmark=benchmark,
                advisor=advisor_res,
                health=health_res,
                advanced_testing=adv_res,
                preparation_outcome=(prep_bundle.outcome if prep_bundle is not None else None),
                compatibility_report=(
                    prep_bundle.outcome.compatibility_after
                    if prep_bundle is not None
                    and prep_bundle.outcome.compatibility_after is not None
                    else compat_report
                ),
                scores=scores,
                findings=list(adv_res.findings),
                recommendations=list(adv_res.recommendations),
                warnings=warnings,
                check_statuses=dict(adv_res.check_statuses),
                execution_metadata={
                    "execution_mode": self.core_config.project.execution_mode.value,
                    "local_first": self.core_config.security.local_execution,
                    "project_name": self.core_config.project.name,
                    "preparation_applied": prep_bundle is not None,
                },
                duration_seconds=max(0.0, time.perf_counter() - start_perf),
                audited_at=completed_at,
            )
            if save_history:
                self.reporting_engine.save_history(report_obj, history_dir=history_dir)
            return report_obj
        except MetrivaError:
            raise
        except Exception as exc:
            detail = ErrorRecoveryTranslator.translate(exc)
            raise SDKError(
                f"Model audit failed: {detail.what_happened}",
                context={"actionable_error": detail.model_dump(mode="json")},
                cause=exc,
            ) from exc

    def to_dict(self, result: Any, *, exclude_none: bool = False) -> dict[str, Any]:
        """Serialize any SDK result into a strict JSON-safe dictionary."""
        self._ensure_open()
        return to_dict(result, exclude_none=exclude_none)

    def to_json(
        self,
        result: Any,
        *,
        indent: int | None = None,
        exclude_none: bool = False,
    ) -> str:
        """Serialize any SDK result into strict JSON."""
        self._ensure_open()
        resolved_indent = self.sdk_config.json_indent if indent is None else indent
        return to_json(result, indent=resolved_indent, exclude_none=exclude_none)

    def save_result(
        self,
        result: Any,
        output_path: str | Path,
        *,
        indent: int | None = None,
        exclude_none: bool = False,
    ) -> Path:
        """Save a serialized SDK result locally to disk."""
        self._ensure_open()
        resolved_indent = self.sdk_config.json_indent if indent is None else indent
        return save_json(result, output_path, indent=resolved_indent, exclude_none=exclude_none)

    def summarize(self, result: Any) -> str:
        """Return a developer-friendly summary of any SDK result."""
        self._ensure_open()
        return summarize_result(result)

    def build_report(
        self,
        report: Any = None,
        *,
        config: ReportConfig | None = None,
        **kwargs: Any,
    ) -> StructuredAuditReport | StructuredComparisonReport:
        """Build a Phase 12 structured report without re-executing upstream engines."""
        self._ensure_open()
        return self.reporting_engine.build(
            report,
            config=config or self.sdk_config.reporting,
            **kwargs,
        )

    def show_report(
        self,
        report: Any,
        *,
        output_path: str | Path | None = None,
        overwrite: bool = False,
        open_browser: bool | None = None,
        config: ReportConfig | None = None,
    ) -> ReportDashboard:
        """Render an offline interactive ReportDashboard for any audit or comparison."""
        self._ensure_open()
        return self.reporting_engine.show(
            report,
            output_path=output_path,
            overwrite=overwrite,
            open_browser=open_browser,
            config=config or self.sdk_config.reporting,
        )

    def export_report(
        self,
        report: Any,
        output_path: str | Path | None = None,
        *,
        format: ReportExportFormat | str = ReportExportFormat.HTML,
        overwrite: bool = False,
        title: str | None = None,
        structured_json: bool = False,
        csv_table: str | None = None,
        config: ReportConfig | None = None,
    ) -> tuple[str, Path | None]:
        """Export any MetrivaAI report to HTML, PDF, JSON, CSV, or human text safely."""
        self._ensure_open()
        return self.reporting_engine.export(
            report,
            output_path=output_path,
            format=format,
            overwrite=overwrite,
            title=title,
            structured_json=structured_json,
            csv_table=csv_table,
            config=config or self.sdk_config.reporting,
        )

    def save_report_history(
        self,
        report: Any,
        *,
        history_dir: str | Path | None = None,
        history_id: str | None = None,
    ) -> AuditHistoryEntry:
        """Persist report metadata & structured payload locally in audit history."""
        self._ensure_open()
        return self.reporting_engine.save_history(
            report,
            history_dir=history_dir,
            history_id=history_id,
        )

    def list_report_history(
        self,
        *,
        history_dir: str | Path | None = None,
        model_name: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        report_kind: str | None = None,
        limit: int | None = None,
    ) -> list[AuditHistoryEntry]:
        """List stored local audit history entries with optional model/date filters."""
        self._ensure_open()
        entries, _warnings = self.reporting_engine.list_history(
            history_dir=history_dir,
            model_name=model_name,
            since=since,
            until=until,
            report_kind=report_kind,
            limit=limit,
        )
        return entries

    def load_report_history(
        self,
        history_id: str,
        *,
        history_dir: str | Path | None = None,
    ) -> tuple[AuditHistoryEntry, StructuredAuditReport | StructuredComparisonReport]:
        """Load a previously stored historical audit or comparison report cleanly."""
        self._ensure_open()
        return self.reporting_engine.load_history(history_id, history_dir=history_dir)

    def compare_report_history(
        self,
        baseline_id: str,
        current_id: str,
        *,
        history_dir: str | Path | None = None,
    ) -> AuditHistoryComparison:
        """Compare two locally persisted historical audit reports where compatible."""
        self._ensure_open()
        return self.reporting_engine.compare_history(
            baseline_id,
            current_id,
            history_dir=history_dir,
        )

    def assess_deployment(
        self,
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
    ) -> DeploymentAssessmentResult:
        """Assess production deployment readiness, performance, resources, and constraints."""
        self._ensure_open()
        adapter = self.load_model(
            model,
            framework=framework,
            adapter_name=adapter_name,
            model_ref=model_ref,
        )
        base_cfg = config if config is not None else self.sdk_config.deployment
        updates: dict[str, Any] = {}
        if constraints is not None:
            updates["constraints"] = constraints
        if soft_preferences is not None:
            updates["soft_preferences"] = soft_preferences
        if batch_sizes is not None:
            updates["batch_sizes"] = list(batch_sizes)
        if profile_gpu is not None:
            updates["profile_gpu"] = profile_gpu
        if (
            enable_concurrency is not None
            or num_workers is not None
            or num_requests is not None
            or allow_unsafe_concurrency is not None
        ):
            conc: ConcurrencyConfig = base_cfg.concurrency
            conc_updates: dict[str, Any] = {}
            if enable_concurrency is not None:
                conc_updates["enabled"] = enable_concurrency
            if num_workers is not None:
                conc_updates["num_workers"] = num_workers
            if num_requests is not None:
                conc_updates["num_requests"] = num_requests
            if allow_unsafe_concurrency is not None:
                conc_updates["allow_unsafe_concurrency"] = allow_unsafe_concurrency
            updates["concurrency"] = conc.model_copy(update=conc_updates)

        resolved_cfg = base_cfg.model_copy(update=updates) if updates else base_cfg
        return self.deployment_engine.assess(
            adapter,
            X,
            config=resolved_cfg,
            model_name=model_name,
            artifact_path=artifact_path,
            benchmark_result=benchmark_result,
            model_load_time_ms=model_load_time_ms,
            training_time_seconds=training_time_seconds,
        )

    def audit_universal_domain(
        self,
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
    ) -> UniversalDomainResult:
        """Audit a Vision, NLP, or Time Series model/dataset using shared Core engines."""
        self._ensure_open()
        adapter = (
            self.load_model(model, framework=framework, adapter_name=adapter_name)
            if model is not None
            else None
        )
        return self.universal_engine.audit(
            adapter,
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
            config=config or self.sdk_config.universal,
        )

    def run_adversarial_test(
        self,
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
    ) -> AdversarialAssessmentReport:
        """Run bounded empirical defensive perturbation tests with explicit non-certification."""
        from metriva.universal.adversarial import run_adversarial_test as _run_adv

        self._ensure_open()
        adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
        resolved_dom = normalize_model_domain(domain)
        resolved_reg = (
            regime if isinstance(regime, TestRegime) else TestRegime(str(regime).strip().lower())
        )
        cfg = config or AdversarialTestConfig(
            enabled=True,
            regime=resolved_reg,
            domain=resolved_dom,
            epsilon=epsilon,
            max_char_edits=max_char_edits,
            random_seed=(
                random_seed if random_seed is not None else self.core_config.evaluation.random_seed
            ),
        )
        return _run_adv(adapter, X, y, domain=resolved_dom, config=cfg)

    def inspect_dataset_preparation(
        self,
        data: Any,
        *,
        target: Any = None,
        feature_names: Sequence[str] | None = None,
        config: PreparationConfig | None = None,
        model: Any = None,
        framework: FrameworkType | str | None = None,
        adapter_name: str | None = None,
    ) -> PreparationInspectionResult:
        """Profile messy datasets, classify A/B/C compatibility, and propose a gated prep plan."""
        self._ensure_open()
        adapter = (
            self.load_model(model, framework=framework, adapter_name=adapter_name)
            if model is not None
            else None
        )
        return self.preparation_engine.inspect(
            data,
            target=target,
            feature_names=list(feature_names) if feature_names is not None else None,
            config=config,
            model=adapter,
        )

    def check_model_compatibility(
        self,
        model: Any,
        data: Any,
        *,
        target: Any = None,
        feature_names: Sequence[str] | None = None,
        config: PreparationConfig | None = None,
        framework: FrameworkType | str | None = None,
        adapter_name: str | None = None,
    ) -> ModelCompatibilityReport:
        """Validate pre-prediction compatibility between a model and dataset."""
        self._ensure_open()
        adapter = self.load_model(model, framework=framework, adapter_name=adapter_name)
        return self.preparation_engine.check_compatibility(
            data=data,
            model=adapter,
            target=target,
            feature_names=list(feature_names) if feature_names is not None else None,
            config=config,
        )

    def prepare_dataset(
        self,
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
    ) -> PreparedDatasetBundle:
        """Execute split-safe data preparation without mutating inputs or original files."""
        self._ensure_open()
        adapter = (
            self.load_model(model, framework=framework, adapter_name=adapter_name)
            if model is not None
            else None
        )
        return self.preparation_engine.prepare(
            data,
            eval_data=eval_data,
            target=target,
            eval_target=eval_target,
            feature_names=list(feature_names) if feature_names is not None else None,
            config=config,
            model=adapter,
            eval_fraction=eval_fraction,
            split_role=split_role,
            export_stem=export_stem,
        )


__all__ = ["MetrivaClient"]
