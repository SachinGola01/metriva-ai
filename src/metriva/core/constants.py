"""Core constants, metric compatibility catalogs, and redaction patterns."""

from __future__ import annotations

from metriva.core.enums import AuditModule, ModelDomain, TaskType

DEFAULT_PROJECT_NAME: str = "MetrivaAI"
DEFAULT_RANDOM_SEED: int = 42
DEFAULT_LOGGER_NAME: str = "metriva"
DEFAULT_REPORT_DIR: str = ".metriva/reports"
DEFAULT_MAX_MODEL_SIZE_MB: int = 2048

ENV_PREFIX: str = "METRIVA_"
CONFIG_FILE_CANDIDATES: tuple[str, ...] = (
    "metriva.yaml",
    "metriva.yml",
    ".metriva.yaml",
    ".metriva.yml",
)

DEFAULT_AUDIT_MODULES: tuple[AuditModule, ...] = (
    AuditModule.DATA_QUALITY,
    AuditModule.EVALUATION,
)

# Metric compatibility definitions by task type.
BINARY_CLASSIFICATION_METRICS: frozenset[str] = frozenset(
    {
        "accuracy",
        "average_precision",
        "balanced_accuracy",
        "brier_score",
        "cohen_kappa",
        "f1",
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "log_loss",
        "mcc",
        "pr_auc",
        "precision",
        "precision_macro",
        "precision_micro",
        "precision_weighted",
        "recall",
        "recall_macro",
        "recall_micro",
        "recall_weighted",
        "roc_auc",
        "specificity",
    }
)

MULTICLASS_CLASSIFICATION_METRICS: frozenset[str] = frozenset(
    {
        "accuracy",
        "balanced_accuracy",
        "brier_score",
        "cohen_kappa",
        "f1",
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "log_loss",
        "mcc",
        "precision",
        "precision_macro",
        "precision_micro",
        "precision_weighted",
        "recall",
        "recall_macro",
        "recall_micro",
        "recall_weighted",
        "roc_auc",
        "roc_auc_ovo",
        "roc_auc_ovr",
        "top_k_accuracy",
    }
)

MULTILABEL_CLASSIFICATION_METRICS: frozenset[str] = frozenset(
    {
        "exact_match",
        "f1_macro",
        "f1_micro",
        "f1_samples",
        "f1_weighted",
        "hamming_loss",
        "jaccard_macro",
        "jaccard_micro",
        "precision_macro",
        "precision_micro",
        "recall_macro",
        "recall_micro",
        "roc_auc",
        "subset_accuracy",
    }
)

REGRESSION_METRICS: frozenset[str] = frozenset(
    {
        "explained_variance",
        "mae",
        "mape",
        "mase",
        "max_error",
        "medae",
        "mse",
        "msle",
        "r2",
        "rmse",
        "smape",
    }
)

CLUSTERING_METRICS: frozenset[str] = frozenset(
    {
        "adjusted_rand",
        "calinski_harabasz",
        "completeness",
        "davies_bouldin",
        "homogeneity",
        "inertia",
        "normalized_mutual_info",
        "silhouette",
        "v_measure",
    }
)

OBJECT_DETECTION_METRICS: frozenset[str] = frozenset(
    {
        "f1",
        "map",
        "map_50",
        "map_75",
        "mean_iou",
        "precision",
        "recall",
    }
)

TIME_SERIES_FORECASTING_METRICS: frozenset[str] = REGRESSION_METRICS | frozenset(
    {"forecast_bias"}
)

TIME_SERIES_ANOMALY_METRICS: frozenset[str] = frozenset(
    {
        "accuracy",
        "detection_delay",
        "f1",
        "false_positive_rate",
        "precision",
        "recall",
    }
)

IMAGE_OR_NLP_CLASSIFICATION_METRICS: frozenset[str] = (
    BINARY_CLASSIFICATION_METRICS | MULTICLASS_CLASSIFICATION_METRICS
)

CLASSIFICATION_TASKS: frozenset[TaskType] = frozenset(
    {
        TaskType.BINARY_CLASSIFICATION,
        TaskType.MULTICLASS_CLASSIFICATION,
        TaskType.MULTILABEL_CLASSIFICATION,
        TaskType.IMAGE_CLASSIFICATION,
        TaskType.TEXT_CLASSIFICATION,
        TaskType.SENTIMENT_ANALYSIS,
    }
)

DOMAIN_TASK_MAP: dict[ModelDomain, frozenset[TaskType]] = {
    ModelDomain.TABULAR: frozenset(
        {
            TaskType.BINARY_CLASSIFICATION,
            TaskType.MULTICLASS_CLASSIFICATION,
            TaskType.MULTILABEL_CLASSIFICATION,
            TaskType.REGRESSION,
            TaskType.CLUSTERING,
        }
    ),
    ModelDomain.VISION: frozenset(
        {
            TaskType.IMAGE_CLASSIFICATION,
            TaskType.OBJECT_DETECTION,
        }
    ),
    ModelDomain.NLP: frozenset(
        {
            TaskType.TEXT_CLASSIFICATION,
            TaskType.SENTIMENT_ANALYSIS,
        }
    ),
    ModelDomain.TIME_SERIES: frozenset(
        {
            TaskType.TIME_SERIES_FORECASTING,
            TaskType.TIME_SERIES_ANOMALY_DETECTION,
        }
    ),
}

DOMAIN_ALIASES: dict[str, ModelDomain] = {
    "tabular": ModelDomain.TABULAR,
    "table": ModelDomain.TABULAR,
    "vision": ModelDomain.VISION,
    "cv": ModelDomain.VISION,
    "computer_vision": ModelDomain.VISION,
    "image": ModelDomain.VISION,
    "nlp": ModelDomain.NLP,
    "text": ModelDomain.NLP,
    "language": ModelDomain.NLP,
    "time_series": ModelDomain.TIME_SERIES,
    "timeseries": ModelDomain.TIME_SERIES,
    "ts": ModelDomain.TIME_SERIES,
}

TASK_METRIC_MAP: dict[TaskType, frozenset[str]] = {
    TaskType.BINARY_CLASSIFICATION: BINARY_CLASSIFICATION_METRICS,
    TaskType.MULTICLASS_CLASSIFICATION: MULTICLASS_CLASSIFICATION_METRICS,
    TaskType.MULTILABEL_CLASSIFICATION: MULTILABEL_CLASSIFICATION_METRICS,
    TaskType.REGRESSION: REGRESSION_METRICS,
    TaskType.CLUSTERING: CLUSTERING_METRICS,
    TaskType.IMAGE_CLASSIFICATION: IMAGE_OR_NLP_CLASSIFICATION_METRICS,
    TaskType.OBJECT_DETECTION: OBJECT_DETECTION_METRICS,
    TaskType.TEXT_CLASSIFICATION: IMAGE_OR_NLP_CLASSIFICATION_METRICS,
    TaskType.SENTIMENT_ANALYSIS: IMAGE_OR_NLP_CLASSIFICATION_METRICS,
    TaskType.TIME_SERIES_FORECASTING: TIME_SERIES_FORECASTING_METRICS,
    TaskType.TIME_SERIES_ANOMALY_DETECTION: TIME_SERIES_ANOMALY_METRICS,
}

ALL_KNOWN_METRICS: frozenset[str] = frozenset().union(*TASK_METRIC_MAP.values())

DEFAULT_PRIMARY_METRIC_BY_TASK: dict[TaskType, str] = {
    TaskType.BINARY_CLASSIFICATION: "f1",
    TaskType.MULTICLASS_CLASSIFICATION: "f1_macro",
    TaskType.MULTILABEL_CLASSIFICATION: "f1_micro",
    TaskType.REGRESSION: "rmse",
    TaskType.CLUSTERING: "silhouette",
    TaskType.IMAGE_CLASSIFICATION: "accuracy",
    TaskType.OBJECT_DETECTION: "map",
    TaskType.TEXT_CLASSIFICATION: "f1_macro",
    TaskType.SENTIMENT_ANALYSIS: "f1_macro",
    TaskType.TIME_SERIES_FORECASTING: "rmse",
    TaskType.TIME_SERIES_ANOMALY_DETECTION: "f1",
}

TASK_TYPE_ALIASES: dict[str, TaskType] = {
    "classification": TaskType.BINARY_CLASSIFICATION,
    "binary": TaskType.BINARY_CLASSIFICATION,
    "multiclass": TaskType.MULTICLASS_CLASSIFICATION,
    "multilabel": TaskType.MULTILABEL_CLASSIFICATION,
    "cv": TaskType.IMAGE_CLASSIFICATION,
    "vision": TaskType.IMAGE_CLASSIFICATION,
    "image_classification": TaskType.IMAGE_CLASSIFICATION,
    "detection": TaskType.OBJECT_DETECTION,
    "object_detection": TaskType.OBJECT_DETECTION,
    "nlp": TaskType.TEXT_CLASSIFICATION,
    "text_classification": TaskType.TEXT_CLASSIFICATION,
    "sentiment": TaskType.SENTIMENT_ANALYSIS,
    "sentiment_analysis": TaskType.SENTIMENT_ANALYSIS,
    "forecasting": TaskType.TIME_SERIES_FORECASTING,
    "time_series": TaskType.TIME_SERIES_FORECASTING,
    "timeseries_forecasting": TaskType.TIME_SERIES_FORECASTING,
    "anomaly": TaskType.TIME_SERIES_ANOMALY_DETECTION,
    "anomaly_detection": TaskType.TIME_SERIES_ANOMALY_DETECTION,
    "time_series_anomaly": TaskType.TIME_SERIES_ANOMALY_DETECTION,
}

REDACTED_PLACEHOLDER: str = "[REDACTED]"
SENSITIVE_KEY_FRAGMENTS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "auth",
    "authorization",
    "cookie",
    "credential",
    "password",
    "passwd",
    "private_key",
    "secret",
    "token",
)

__all__ = [
    "ALL_KNOWN_METRICS",
    "BINARY_CLASSIFICATION_METRICS",
    "CLASSIFICATION_TASKS",
    "CLUSTERING_METRICS",
    "CONFIG_FILE_CANDIDATES",
    "DEFAULT_AUDIT_MODULES",
    "DEFAULT_LOGGER_NAME",
    "DEFAULT_MAX_MODEL_SIZE_MB",
    "DEFAULT_PRIMARY_METRIC_BY_TASK",
    "DEFAULT_PROJECT_NAME",
    "DEFAULT_RANDOM_SEED",
    "DEFAULT_REPORT_DIR",
    "DOMAIN_ALIASES",
    "DOMAIN_TASK_MAP",
    "ENV_PREFIX",
    "IMAGE_OR_NLP_CLASSIFICATION_METRICS",
    "MULTICLASS_CLASSIFICATION_METRICS",
    "MULTILABEL_CLASSIFICATION_METRICS",
    "OBJECT_DETECTION_METRICS",
    "REDACTED_PLACEHOLDER",
    "REGRESSION_METRICS",
    "SENSITIVE_KEY_FRAGMENTS",
    "TASK_METRIC_MAP",
    "TASK_TYPE_ALIASES",
    "TIME_SERIES_ANOMALY_METRICS",
    "TIME_SERIES_FORECASTING_METRICS",
]
