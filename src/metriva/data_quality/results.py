"""Typed, JSON-safe result contracts for Data Quality & Leakage Detection."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.enums import SeverityLevel
from metriva.core.models import MetrivaDomainModel, Recommendation
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.data_quality.config import OutlierMethod


class ColumnDType(str, Enum):
    """Normalized logical column data types."""

    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    TEXT = "text"
    OTHER = "other"


class LeakageType(str, Enum):
    """Supported data leakage finding categories."""

    TARGET_LEAKAGE = "target_leakage"
    IDENTIFIER_LEAKAGE = "identifier_leakage"
    TRAIN_TEST_LEAKAGE = "train_test_leakage"
    TEMPORAL_LEAKAGE = "temporal_leakage"
    METADATA_LEAKAGE = "metadata_leakage"


class NumericColumnStats(MetrivaDomainModel):
    """Basic descriptive statistics for a numerical column."""

    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None
    zero_count: int = Field(default=0, ge=0)
    negative_count: int = Field(default=0, ge=0)

    @field_validator("mean", "std", "min", "q25", "median", "q75", "max")
    @classmethod
    def _validate_finite_stats(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "numeric_stat")


class CategoricalDistribution(MetrivaDomainModel):
    """Value counts and percentages for categorical/boolean columns."""

    top_values: dict[str, int] = Field(default_factory=dict)
    top_percentages: dict[str, float] = Field(default_factory=dict)
    total_categories: int = Field(default=0, ge=0)
    truncated: bool = False


class ColumnProfile(MetrivaDomainModel):
    """Profile of a single column without raw row leakage."""

    name: str
    inferred_dtype: ColumnDType
    raw_dtype: str
    non_missing_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    missing_pct: float = Field(ge=0.0, le=1.0)
    unique_count: int = Field(ge=0)
    cardinality_ratio: float = Field(ge=0.0, le=1.0)
    is_constant: bool = False
    is_near_constant: bool = False
    is_empty: bool = False
    is_high_cardinality: bool = False
    is_text: bool = False
    is_potential_identifier: bool = False
    infinite_value_count: int = Field(default=0, ge=0)
    invalid_numeric_count: int = Field(default=0, ge=0)
    numeric_stats: NumericColumnStats | None = None
    categorical_distribution: CategoricalDistribution | None = None

    @field_validator("missing_pct", "cardinality_ratio")
    @classmethod
    def _validate_ratios(cls, value: float) -> float:
        return validate_finite_float(value, "column_ratio")


class DatasetProfile(MetrivaDomainModel):
    """Comprehensive non-mutating summary of dataset structure and statistics."""

    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    numerical_column_count: int = Field(default=0, ge=0)
    categorical_column_count: int = Field(default=0, ge=0)
    boolean_column_count: int = Field(default=0, ge=0)
    datetime_column_count: int = Field(default=0, ge=0)
    text_column_count: int = Field(default=0, ge=0)
    other_column_count: int = Field(default=0, ge=0)
    memory_usage_bytes: int = Field(default=0, ge=0)
    duplicate_row_count: int = Field(default=0, ge=0)
    duplicate_row_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    infinite_value_count: int = Field(default=0, ge=0)
    invalid_numeric_count: int = Field(default=0, ge=0)
    potential_target_column: str | None = None
    potential_id_columns: list[str] = Field(default_factory=list)
    potential_leakage_columns: list[str] = Field(default_factory=list)
    constant_columns: list[str] = Field(default_factory=list)
    near_constant_columns: list[str] = Field(default_factory=list)
    empty_columns: list[str] = Field(default_factory=list)
    high_cardinality_columns: list[str] = Field(default_factory=list)
    columns: list[ColumnProfile] = Field(default_factory=list)


class ColumnMissingness(MetrivaDomainModel):
    """Detailed missingness breakdown for a single column."""

    column: str
    nan_or_none_count: int = Field(default=0, ge=0)
    empty_string_count: int = Field(default=0, ge=0)
    total_missing_count: int = Field(default=0, ge=0)
    missing_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    exceeds_excessive_threshold: bool = False
    exceeds_critical_threshold: bool = False


class MissingValueReport(MetrivaDomainModel):
    """Summary of missing values across columns and rows."""

    total_cells: int = Field(ge=0)
    total_missing_cells: int = Field(ge=0)
    overall_missing_pct: float = Field(ge=0.0, le=1.0)
    rows_with_missing_count: int = Field(ge=0)
    rows_with_missing_pct: float = Field(ge=0.0, le=1.0)
    excessive_missing_columns: list[str] = Field(default_factory=list)
    empty_columns: list[str] = Field(default_factory=list)
    columns: list[ColumnMissingness] = Field(default_factory=list)


class DuplicateReport(MetrivaDomainModel):
    """Summary of exact duplicate rows, identifier duplicates, and identical columns."""

    duplicate_row_count: int = Field(default=0, ge=0)
    duplicate_row_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    duplicate_identifier_count: int = Field(default=0, ge=0)
    conflicting_label_duplicate_count: int = Field(default=0, ge=0)
    subset_columns: list[str] | None = None
    duplicate_column_groups: list[list[str]] = Field(default_factory=list)


class ColumnOutlierResult(MetrivaDomainModel):
    """Outlier detection output for one numerical column."""

    column: str
    outlier_count: int = Field(default=0, ge=0)
    outlier_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    lower_bound: float | None = None
    upper_bound: float | None = None
    threshold_used: float
    skipped_reason: str | None = None

    @field_validator("lower_bound", "upper_bound", "threshold_used", "outlier_pct")
    @classmethod
    def _validate_bounds(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "outlier_value")


class OutlierReport(MetrivaDomainModel):
    """Aggregated outlier analysis across all inspected numerical columns."""

    method: OutlierMethod
    threshold: float
    affected_columns: list[str] = Field(default_factory=list)
    total_outlier_count: int = Field(default=0, ge=0)
    overall_outlier_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    columns: list[ColumnOutlierResult] = Field(default_factory=list)
    skipped_columns: dict[str, str] = Field(default_factory=dict)


class ClassImbalanceReport(MetrivaDomainModel):
    """Target class balance diagnostics for discrete targets."""

    applicable: bool
    target_column: str | None = None
    n_classes: int | None = None
    class_counts: dict[str, int] = Field(default_factory=dict)
    class_percentages: dict[str, float] = Field(default_factory=dict)
    majority_class: str | None = None
    minority_class: str | None = None
    majority_to_minority_ratio: float | None = None
    minority_pct: float | None = None
    severity: SeverityLevel | None = None
    unavailable_reason: str | None = None

    @field_validator("majority_to_minority_ratio", "minority_pct")
    @classmethod
    def _validate_imbalance_floats(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "imbalance_metric")


class CorrelatedFeaturePair(MetrivaDomainModel):
    """Pair of highly correlated numerical features."""

    feature_a: str
    feature_b: str
    correlation: float

    @field_validator("correlation")
    @classmethod
    def _validate_corr(cls, value: float) -> float:
        return validate_finite_float(value, "correlation")


class FeatureTargetAssociation(MetrivaDomainModel):
    """Statistical association between one feature and target (not proof of leakage)."""

    feature: str
    method: str
    score: float

    @field_validator("score")
    @classmethod
    def _validate_score(cls, value: float) -> float:
        return validate_finite_float(value, "association_score")


class FeatureAnalysisReport(MetrivaDomainModel):
    """Feature-target associations, collinearity, redundancy, and identifier flags."""

    numerical_target_correlations: list[FeatureTargetAssociation] = Field(default_factory=list)
    categorical_target_associations: list[FeatureTargetAssociation] = Field(default_factory=list)
    highly_correlated_pairs: list[CorrelatedFeaturePair] = Field(default_factory=list)
    potentially_redundant_features: list[str] = Field(default_factory=list)
    constant_and_near_constant_features: list[str] = Field(default_factory=list)
    suspicious_identifiers: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LeakageFinding(MetrivaDomainModel):
    """Individual confirmed or suspicious data leakage finding."""

    finding_id: str = Field(default_factory=lambda: str(uuid4()))
    leakage_type: LeakageType
    severity: SeverityLevel
    confirmed: bool = False
    affected_columns: list[str] = Field(default_factory=list)
    title: str
    reason: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    recommended_action: str


class LeakageReport(MetrivaDomainModel):
    """Aggregated leakage detection findings and split/temporal metadata."""

    findings: list[LeakageFinding] = Field(default_factory=list)
    train_test_overlap_count: int | None = None
    train_test_overlap_pct: float | None = None
    temporal_violations_count: int | None = None
    checks_executed: list[str] = Field(default_factory=list)
    checks_skipped: dict[str, str] = Field(default_factory=dict)


class DataQualityFinding(MetrivaDomainModel):
    """Structured finding for dataset quality issues (non-leakage)."""

    finding_id: str = Field(default_factory=lambda: str(uuid4()))
    category: str
    severity: SeverityLevel
    affected_columns: list[str] = Field(default_factory=list)
    title: str
    description: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class ScoreComponent(MetrivaDomainModel):
    """Individual weighted component contributing to DataQualityScore."""

    name: str
    available: bool
    raw_score: float | None = Field(default=None, ge=0.0, le=100.0)
    weight_configured: float = Field(ge=0.0)
    effective_weight: float = Field(ge=0.0)
    unavailable_reason: str | None = None
    explanation: str = ""

    @field_validator("raw_score", "weight_configured", "effective_weight")
    @classmethod
    def _validate_component_floats(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "score_component")


class DataQualityScore(MetrivaDomainModel):
    """Transparent, configurable 0-100 heuristic data quality score."""

    overall_score: float = Field(ge=0.0, le=100.0)
    components: dict[str, ScoreComponent] = Field(default_factory=dict)
    methodology_explanation: str
    available_component_count: int = Field(ge=0)
    unavailable_component_count: int = Field(ge=0)

    @field_validator("overall_score")
    @classmethod
    def _validate_overall(cls, value: float) -> float:
        return validate_finite_float(value, "overall_score")


class DataQualityResult(MetrivaDomainModel):
    """Canonical serializable output emitted by ``DataQualityEngine.audit``."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    profile: DatasetProfile
    missing_values: MissingValueReport
    duplicates: DuplicateReport
    outliers: OutlierReport
    class_imbalance: ClassImbalanceReport
    feature_analysis: FeatureAnalysisReport
    leakage: LeakageReport
    findings: list[DataQualityFinding] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    score: DataQualityScore
    warnings: list[str] = Field(default_factory=list)
    skipped_checks: dict[str, str] = Field(default_factory=dict)
    duration_seconds: float = Field(ge=0.0)
    audited_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("audited_at")
    @classmethod
    def _validate_audited_at(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "audited_at")

    @field_validator("duration_seconds")
    @classmethod
    def _validate_duration(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    def summary(self) -> str:
        """Return a readable summary string for scripts and notebooks."""
        return (
            f"DataQualityResult | score={self.score.overall_score:.1f}/100 | "
            f"rows={self.profile.row_count}, cols={self.profile.column_count} | "
            f"leakage_findings={len(self.leakage.findings)} | "
            f"findings={len(self.findings)}"
        )


__all__ = [
    "CategoricalDistribution",
    "ClassImbalanceReport",
    "ColumnDType",
    "ColumnMissingness",
    "ColumnOutlierResult",
    "ColumnProfile",
    "CorrelatedFeaturePair",
    "DataQualityFinding",
    "DataQualityResult",
    "DataQualityScore",
    "DatasetProfile",
    "DuplicateReport",
    "FeatureAnalysisReport",
    "FeatureTargetAssociation",
    "LeakageFinding",
    "LeakageReport",
    "LeakageType",
    "MissingValueReport",
    "NumericColumnStats",
    "OutlierReport",
    "ScoreComponent",
]
