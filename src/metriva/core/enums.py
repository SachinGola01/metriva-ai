"""Canonical string enumerations for the MetrivaAI Core Engine."""

from __future__ import annotations

from enum import Enum


class TaskType(str, Enum):
    """Supported machine learning task types."""

    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    MULTILABEL_CLASSIFICATION = "multilabel_classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"


class FrameworkType(str, Enum):
    """Supported ML framework identifiers for model metadata and adapters."""

    SCIKIT_LEARN = "scikit_learn"
    PYTORCH = "pytorch"
    TENSORFLOW = "tensorflow"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    ONNX = "onnx"
    CUSTOM = "custom"


class ExecutionMode(str, Enum):
    """Execution environment mode for MetrivaAI jobs (local-first by default)."""

    LOCAL = "local"
    LOCAL_AGENT = "local_agent"


class AuditStatus(str, Enum):
    """Lifecycle status of an evaluation audit run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AuditModule(str, Enum):
    """Analytical modules that can participate in an audit pipeline."""

    DATA_QUALITY = "data_quality"
    EVALUATION = "evaluation"
    ROBUSTNESS = "robustness"
    DRIFT = "drift"
    EXPLAINABILITY = "explainability"
    BENCHMARKING = "benchmarking"


class DatasetFormat(str, Enum):
    """Dataset source format identifiers."""

    CSV = "csv"
    PARQUET = "parquet"
    JSON = "json"
    NUMPY = "numpy"
    PANDAS = "pandas"
    IN_MEMORY = "in_memory"
    OTHER = "other"


class LogLevel(str, Enum):
    """Supported logging severity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogFormat(str, Enum):
    """Supported log output formats."""

    STRUCTURED = "structured"
    HUMAN = "human"


class ReportFormat(str, Enum):
    """Supported output report formats."""

    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"


class RecommendationCategory(str, Enum):
    """Diagnostic categories for AI Recommendation contracts."""

    DATA_QUALITY = "data_quality"
    MODEL_PERFORMANCE = "model_performance"
    CALIBRATION = "calibration"
    ROBUSTNESS = "robustness"
    DRIFT = "drift"
    EXPLAINABILITY = "explainability"
    EFFICIENCY = "efficiency"


class SeverityLevel(str, Enum):
    """Severity levels for diagnostics and AI recommendations."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ExperimentStatus(str, Enum):
    """Lifecycle status of an AI Optimization experiment."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    NO_IMPROVEMENT = "no_improvement"


__all__ = [
    "AuditModule",
    "AuditStatus",
    "DatasetFormat",
    "ExecutionMode",
    "ExperimentStatus",
    "FrameworkType",
    "LogFormat",
    "LogLevel",
    "RecommendationCategory",
    "ReportFormat",
    "SeverityLevel",
    "TaskType",
]
