"""Configuration models for the MetrivaAI Data Quality & Leakage Detection Engine."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from metriva.core.enums import TaskType
from metriva.core.models import MetrivaDomainModel


class OutlierMethod(str, Enum):
    """Supported statistical outlier detection methods."""

    IQR = "iqr"
    Z_SCORE = "z_score"
    MODIFIED_Z_SCORE = "modified_z_score"


class ImbalanceThresholds(MetrivaDomainModel):
    """Configurable majority-to-minority and minority-percentage thresholds."""

    mild_ratio: float = Field(default=2.0, gt=1.0)
    moderate_ratio: float = Field(default=4.0, gt=1.0)
    severe_ratio: float = Field(default=10.0, gt=1.0)
    critical_minority_pct: float = Field(default=0.01, gt=0.0, lt=0.5)

    @model_validator(mode="after")
    def _validate_order(self) -> ImbalanceThresholds:
        if not (self.mild_ratio <= self.moderate_ratio <= self.severe_ratio):
            raise ValueError(
                "Imbalance thresholds must satisfy mild_ratio <= moderate_ratio <= severe_ratio."
            )
        return self


class QualityScoreWeights(MetrivaDomainModel):
    """Configurable component weights for DataQualityScore calculation."""

    missing_values: float = Field(default=0.20, ge=0.0)
    duplicates: float = Field(default=0.12, ge=0.0)
    outliers: float = Field(default=0.10, ge=0.0)
    constant_features: float = Field(default=0.10, ge=0.0)
    class_imbalance: float = Field(default=0.13, ge=0.0)
    schema_types: float = Field(default=0.10, ge=0.0)
    leakage: float = Field(default=0.25, ge=0.0)

    @model_validator(mode="after")
    def _validate_positive_total(self) -> QualityScoreWeights:
        total = (
            self.missing_values
            + self.duplicates
            + self.outliers
            + self.constant_features
            + self.class_imbalance
            + self.schema_types
            + self.leakage
        )
        if total <= 0.0:
            raise ValueError("At least one DataQualityScore weight must be > 0.")
        return self


class FeatureMetadataSpec(MetrivaDomainModel):
    """Optional user-supplied feature metadata for post-outcome leakage detection."""

    description: str = ""
    available_at_prediction_time: bool | None = None
    is_post_outcome: bool = False
    source_stage: str | None = None


class DataQualityConfig(MetrivaDomainModel):
    """Configuration controlling all Phase 5 data quality and leakage checks."""

    target_column: str | None = None
    task_type: TaskType | None = None
    timestamp_column: str | None = None
    split_column: str | None = None
    train_split_value: str = "train"
    test_split_value: str = "test"

    # Missingness
    excessive_missing_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    critical_missing_threshold: float = Field(default=0.70, gt=0.0, le=1.0)
    treat_empty_strings_as_missing: bool = True
    treat_whitespace_as_missing: bool = True

    # Profiling & redundancy
    near_constant_threshold: float = Field(default=0.95, gt=0.5, lt=1.0)
    high_cardinality_threshold: float = Field(default=0.90, gt=0.0, le=1.0)
    high_cardinality_min_rows: int = Field(default=20, ge=2)

    # Duplicates
    duplicate_subset: list[str] | None = None
    check_duplicate_columns: bool = True

    # Outliers
    outlier_method: OutlierMethod = OutlierMethod.IQR
    iqr_multiplier: float = Field(default=1.5, gt=0.0)
    z_score_threshold: float = Field(default=3.0, gt=0.0)
    modified_z_score_threshold: float = Field(default=3.5, gt=0.0)

    # Imbalance
    imbalance_thresholds: ImbalanceThresholds = Field(default_factory=ImbalanceThresholds)

    # Feature & correlation analysis
    high_correlation_threshold: float = Field(default=0.90, gt=0.0, le=1.0)
    redundant_correlation_threshold: float = Field(default=0.98, gt=0.0, le=1.0)
    identifier_uniqueness_threshold: float = Field(default=0.98, gt=0.0, le=1.0)
    identifier_min_rows: int = Field(default=10, ge=2)

    # Leakage detection
    target_leakage_correlation_threshold: float = Field(default=0.95, gt=0.0, le=1.0)
    target_leakage_association_threshold: float = Field(default=0.95, gt=0.0, le=1.0)
    overlap_columns: list[str] | None = None
    feature_metadata: dict[str, FeatureMetadataSpec] = Field(default_factory=dict)

    # Scoring
    score_weights: QualityScoreWeights = Field(default_factory=QualityScoreWeights)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> DataQualityConfig:
        if self.excessive_missing_threshold > self.critical_missing_threshold:
            raise ValueError(
                "'excessive_missing_threshold' must be <= 'critical_missing_threshold'."
            )
        return self


__all__ = [
    "DataQualityConfig",
    "FeatureMetadataSpec",
    "ImbalanceThresholds",
    "OutlierMethod",
    "QualityScoreWeights",
]
