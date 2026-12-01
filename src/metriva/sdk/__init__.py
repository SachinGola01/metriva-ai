"""Production-ready Python SDK interface layer for MetrivaAI.

Provides a lightweight, local-first programmatic client (``MetrivaClient``),
stateless convenience functions, configuration integration, JSON serialization
utilities, and SDK-facing exceptions backed strictly by the shared Core Engine.
"""

from __future__ import annotations

from metriva.advanced_testing import (
    AdvancedTestingConfig,
    AdvancedTestingEngine,
    AdvancedTestingResult,
    CheckStatus,
)
from metriva.core.config import MetrivaConfig
from metriva.core.enums import FrameworkType, SeverityLevel, TaskType
from metriva.core.models import (
    AuditConfig,
    AuditResult,
    DatasetMetadata,
    EvaluationConfig,
    ModelMetadata,
)
from metriva.data_quality import DataQualityConfig, DataQualityEngine, DataQualityResult
from metriva.drift import DriftConfig, DriftDetectionEngine, DriftResult
from metriva.evaluation import EvaluationEngine, EvaluationResult
from metriva.explainability import ExplainabilityConfig, ExplainabilityEngine, ExplainabilityResult
from metriva.generalization import (
    EvidenceStrength,
    GeneralizationConfig,
    GeneralizationDiagnosis,
    GeneralizationEngine,
    GeneralizationResult,
    LearningCurveConfig,
    MetricGapThresholds,
)
from metriva.robustness import (
    PerturbationAnalysisReport,
    PerturbationAnalyzer,
    PerturbationConfig,
    RobustnessConfig,
    RobustnessEngine,
    RobustnessResult,
)
from metriva.sdk.api import (
    analyze_generalization,
    audit_data_quality,
    audit_model,
    detect_model_drift,
    evaluate_model,
    explain_model,
    inspect_model_artifact,
    load_model,
    load_sdk_config,
    run_advanced_testing,
    run_perturbation_analysis,
    run_robustness_test,
)
from metriva.sdk.client import MetrivaClient
from metriva.sdk.config import SDKConfig, resolve_sdk_config
from metriva.sdk.exceptions import (
    AdapterDetectionError,
    AdapterError,
    AdvancedTestingError,
    ConfigurationError,
    DataQualityError,
    DatasetError,
    DriftDetectionError,
    EvaluationError,
    ExplainabilityError,
    LeakageAnalysisError,
    MetrivaError,
    MissingDependencyError,
    ModelError,
    ModelLoadError,
    PerturbationError,
    ReportingError,
    RobustnessError,
    SDKError,
    SecurityError,
    SerializationError,
    UnsupportedModelError,
    ValidationError,
)
from metriva.sdk.results import ModelAuditReport, summarize_result
from metriva.sdk.serialization import save_json, to_dict, to_json
from metriva.sdk.utils import get_environment_info

__all__ = [
    "AdapterDetectionError",
    "AdapterError",
    "AdvancedTestingConfig",
    "AdvancedTestingEngine",
    "AdvancedTestingError",
    "AdvancedTestingResult",
    "AuditConfig",
    "AuditResult",
    "CheckStatus",
    "ConfigurationError",
    "DataQualityConfig",
    "DataQualityEngine",
    "DataQualityError",
    "DataQualityResult",
    "DatasetError",
    "DatasetMetadata",
    "DriftConfig",
    "DriftDetectionEngine",
    "DriftDetectionError",
    "DriftResult",
    "EvaluationConfig",
    "EvaluationEngine",
    "EvaluationError",
    "EvaluationResult",
    "EvidenceStrength",
    "ExplainabilityConfig",
    "ExplainabilityEngine",
    "ExplainabilityError",
    "ExplainabilityResult",
    "FrameworkType",
    "GeneralizationConfig",
    "GeneralizationDiagnosis",
    "GeneralizationEngine",
    "GeneralizationError",
    "GeneralizationResult",
    "LeakageAnalysisError",
    "LearningCurveConfig",
    "MetricGapThresholds",
    "MetrivaClient",
    "MetrivaConfig",
    "MetrivaError",
    "MissingDependencyError",
    "ModelAuditReport",
    "ModelError",
    "ModelLoadError",
    "ModelMetadata",
    "PerturbationAnalysisReport",
    "PerturbationAnalyzer",
    "PerturbationConfig",
    "PerturbationError",
    "ReportingError",
    "RobustnessConfig",
    "RobustnessEngine",
    "RobustnessError",
    "RobustnessResult",
    "SDKConfig",
    "SDKError",
    "SecurityError",
    "SerializationError",
    "SeverityLevel",
    "TaskType",
    "UnsupportedModelError",
    "ValidationError",
    "analyze_generalization",
    "audit_data_quality",
    "audit_model",
    "detect_model_drift",
    "evaluate_model",
    "explain_model",
    "get_environment_info",
    "inspect_model_artifact",
    "load_model",
    "load_sdk_config",
    "resolve_sdk_config",
    "run_advanced_testing",
    "run_perturbation_analysis",
    "run_robustness_test",
    "save_json",
    "summarize_result",
    "to_dict",
    "to_json",
]
