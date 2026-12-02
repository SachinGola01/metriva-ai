"""Intelligent data preparation, model compatibility, and error recovery engine."""

from __future__ import annotations

from metriva.preparation.compatibility import ModelCompatibilityAnalyzer
from metriva.preparation.config import (
    EncodingStrategy,
    ImbalanceStrategy,
    MissingCategoricalStrategy,
    MissingNumericStrategy,
    ModelCompatibilityStatus,
    OutlierStrategy,
    PreparationConfig,
    PreparationMode,
    ProblemCategory,
    ScalingStrategy,
    TransformationSafety,
)
from metriva.preparation.engine import (
    DataPreparationEngine,
    infer_effective_mode,
    load_tabular_file_raw,
)
from metriva.preparation.errors import ErrorRecoveryTranslator
from metriva.preparation.pipeline import SplitSafePreparationPipeline
from metriva.preparation.recommender import PreparationPlanner
from metriva.preparation.results import (
    ActionableErrorDetail,
    AppliedPreparationOperation,
    CompatibilityIssue,
    DatasetSnapshotSummary,
    ModelCompatibilityReport,
    PreparationInspectionResult,
    PreparationOutcome,
    PreparationPlan,
    PreparationStepSpec,
    PreparedDatasetBundle,
)

__all__ = [
    "ActionableErrorDetail",
    "AppliedPreparationOperation",
    "CompatibilityIssue",
    "DataPreparationEngine",
    "DatasetSnapshotSummary",
    "EncodingStrategy",
    "ErrorRecoveryTranslator",
    "ImbalanceStrategy",
    "MissingCategoricalStrategy",
    "MissingNumericStrategy",
    "ModelCompatibilityAnalyzer",
    "ModelCompatibilityReport",
    "ModelCompatibilityStatus",
    "OutlierStrategy",
    "PreparationConfig",
    "PreparationInspectionResult",
    "PreparationMode",
    "PreparationOutcome",
    "PreparationPlan",
    "PreparationPlanner",
    "PreparationStepSpec",
    "PreparedDatasetBundle",
    "ProblemCategory",
    "ScalingStrategy",
    "SplitSafePreparationPipeline",
    "TransformationSafety",
    "infer_effective_mode",
    "load_tabular_file_raw",
]
