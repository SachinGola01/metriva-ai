"""SDK-facing exception hierarchy built directly on MetrivaError contracts."""

from __future__ import annotations

from metriva.adapters.exceptions import (
    AdapterDetectionError,
    AdapterError,
    MissingDependencyError,
)
from metriva.advanced_testing import AdvancedTestingError
from metriva.ai import AdvisorError, HealthScoreError
from metriva.benchmarking import BenchmarkError
from metriva.comparison import ComparisonError
from metriva.core.exceptions import (
    ConfigurationError,
    DatasetError,
    EvaluationError,
    MetrivaError,
    ModelError,
    ModelLoadError,
    ReportingError,
    SecurityError,
    UnsupportedModelError,
    ValidationError,
)
from metriva.data_quality import DataQualityError, LeakageAnalysisError
from metriva.deployment import DeploymentAssessmentError
from metriva.drift import DriftDetectionError
from metriva.explainability import ExplainabilityError
from metriva.generalization import GeneralizationError
from metriva.robustness import PerturbationError, RobustnessError
from metriva.universal import (
    AdversarialBudgetError,
    DomainValidationError,
    UniversalDomainError,
)


class SDKError(MetrivaError):
    """Raised when an SDK lifecycle, delegation, or client operation fails."""

    default_code = "METRIVA_SDK_ERROR"


class SerializationError(ReportingError):
    """Raised when an SDK result object cannot be safely serialized to JSON."""

    default_code = "METRIVA_SERIALIZATION_ERROR"


__all__ = [
    "AdapterDetectionError",
    "AdapterError",
    "AdvancedTestingError",
    "AdversarialBudgetError",
    "AdvisorError",
    "BenchmarkError",
    "ComparisonError",
    "ConfigurationError",
    "DataQualityError",
    "DatasetError",
    "DeploymentAssessmentError",
    "DomainValidationError",
    "DriftDetectionError",
    "EvaluationError",
    "ExplainabilityError",
    "GeneralizationError",
    "HealthScoreError",
    "LeakageAnalysisError",
    "MetrivaError",
    "MissingDependencyError",
    "ModelError",
    "ModelLoadError",
    "PerturbationError",
    "ReportingError",
    "RobustnessError",
    "SDKError",
    "SecurityError",
    "SerializationError",
    "UniversalDomainError",
    "UnsupportedModelError",
    "ValidationError",
]
