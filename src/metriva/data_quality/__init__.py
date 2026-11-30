"""Data Quality & Data Leakage Detection Engine for MetrivaAI."""

from __future__ import annotations

from metriva.data_quality.config import (
    DataQualityConfig,
    FeatureMetadataSpec,
    ImbalanceThresholds,
    OutlierMethod,
    QualityScoreWeights,
)
from metriva.data_quality.duplicates import analyze_duplicates
from metriva.data_quality.engine import DataQualityEngine, audit_data_quality
from metriva.data_quality.exceptions import (
    DataQualityError,
    DatasetError,
    LeakageAnalysisError,
    ValidationError,
)
from metriva.data_quality.features import analyze_features
from metriva.data_quality.imbalance import analyze_class_imbalance
from metriva.data_quality.leakage import detect_leakage
from metriva.data_quality.missingness import analyze_missing_values
from metriva.data_quality.outliers import detect_outliers
from metriva.data_quality.results import (
    CategoricalDistribution,
    ClassImbalanceReport,
    ColumnDType,
    ColumnMissingness,
    ColumnOutlierResult,
    ColumnProfile,
    CorrelatedFeaturePair,
    DataQualityFinding,
    DataQualityResult,
    DataQualityScore,
    DatasetProfile,
    DuplicateReport,
    FeatureAnalysisReport,
    FeatureTargetAssociation,
    LeakageFinding,
    LeakageReport,
    LeakageType,
    MissingValueReport,
    NumericColumnStats,
    OutlierReport,
    ScoreComponent,
)

__all__ = [
    "CategoricalDistribution",
    "ClassImbalanceReport",
    "ColumnDType",
    "ColumnMissingness",
    "ColumnOutlierResult",
    "ColumnProfile",
    "CorrelatedFeaturePair",
    "DataQualityConfig",
    "DataQualityEngine",
    "DataQualityError",
    "DataQualityFinding",
    "DataQualityResult",
    "DataQualityScore",
    "DatasetError",
    "DatasetProfile",
    "DuplicateReport",
    "FeatureAnalysisReport",
    "FeatureMetadataSpec",
    "FeatureTargetAssociation",
    "ImbalanceThresholds",
    "LeakageAnalysisError",
    "LeakageFinding",
    "LeakageReport",
    "LeakageType",
    "MissingValueReport",
    "NumericColumnStats",
    "OutlierMethod",
    "OutlierReport",
    "QualityScoreWeights",
    "ScoreComponent",
    "ValidationError",
    "analyze_class_imbalance",
    "analyze_duplicates",
    "analyze_features",
    "analyze_missing_values",
    "audit_data_quality",
    "detect_leakage",
    "detect_outliers",
]
