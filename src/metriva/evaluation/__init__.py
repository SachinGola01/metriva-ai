"""Universal Machine Learning Evaluation Engine for MetrivaAI."""

from __future__ import annotations

from metriva.evaluation.base import BaseTaskEvaluator
from metriva.evaluation.calibration import (
    compute_calibration_curve_and_ece,
    evaluate_probabilities,
)
from metriva.evaluation.classification import (
    ClassificationContext,
    build_confusion_matrix,
    resolve_classification_labels,
)
from metriva.evaluation.clustering import (
    ClusteringContext,
    validate_internal_clustering_inputs,
)
from metriva.evaluation.engine import EvaluationEngine
from metriva.evaluation.exceptions import (
    DatasetError,
    EvaluationError,
    MetricRegistrationError,
    UndefinedMetricError,
    UnsupportedModelError,
    ValidationError,
)
from metriva.evaluation.metrics import (
    MetricCalculator,
    MetricDefinition,
    MetricRegistry,
    OptimizationDirection,
    PredictionType,
    RegisteredMetric,
    create_default_metric_registry,
    evaluate_registered_metric,
    get_default_metric_registry,
)
from metriva.evaluation.predictions import (
    NormalizedPredictions,
    run_normalized_predictions,
)
from metriva.evaluation.regression import RegressionContext
from metriva.evaluation.results import (
    BinaryCurveData,
    CalibrationCurveData,
    ConfusionMatrixResult,
    EvaluationResult,
    MetricMetadataEntry,
    MetricStatus,
    PredictionSummary,
    ProbabilityEvaluationSummary,
    to_python_scalar,
)
from metriva.evaluation.validation import (
    MissingValuePolicy,
    PreparedInputs,
    prepare_evaluation_inputs,
    validate_prediction_outputs,
    validate_probability_outputs,
)

__all__ = [
    "BaseTaskEvaluator",
    "BinaryCurveData",
    "CalibrationCurveData",
    "ClassificationContext",
    "ClusteringContext",
    "ConfusionMatrixResult",
    "DatasetError",
    "EvaluationEngine",
    "EvaluationError",
    "EvaluationResult",
    "MetricCalculator",
    "MetricDefinition",
    "MetricMetadataEntry",
    "MetricRegistrationError",
    "MetricRegistry",
    "MetricStatus",
    "MissingValuePolicy",
    "NormalizedPredictions",
    "OptimizationDirection",
    "PredictionSummary",
    "PredictionType",
    "PreparedInputs",
    "ProbabilityEvaluationSummary",
    "RegisteredMetric",
    "RegressionContext",
    "UndefinedMetricError",
    "UnsupportedModelError",
    "ValidationError",
    "build_confusion_matrix",
    "compute_calibration_curve_and_ece",
    "create_default_metric_registry",
    "evaluate_probabilities",
    "evaluate_registered_metric",
    "get_default_metric_registry",
    "prepare_evaluation_inputs",
    "resolve_classification_labels",
    "run_normalized_predictions",
    "to_python_scalar",
    "validate_internal_clustering_inputs",
    "validate_prediction_outputs",
    "validate_probability_outputs",
]
