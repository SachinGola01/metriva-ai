"""Configuration contracts for Vision, NLP, Time Series, and Defensive Adversarial Testing."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from metriva.core.enums import ModelDomain
from metriva.core.models import MetrivaDomainModel


class TestRegime(str, Enum):
    """Explicit separation between robustness, adversarial, and stress testing."""

    __test__ = False

    ORDINARY_ROBUSTNESS = "ordinary_robustness"
    ADVERSARIAL_ROBUSTNESS = "adversarial_robustness"
    STRESS_TESTING = "stress_testing"


class VisionAuditConfig(MetrivaDomainModel):
    """Settings for Computer Vision data quality, detection, and image robustness."""

    enabled: bool = True
    iou_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    top_k: int = Field(default=3, ge=1, le=20)
    imbalance_ratio_threshold: float = Field(default=5.0, gt=1.0)
    robustness_strategies: list[str] = Field(
        default_factory=lambda: [
            "brightness",
            "contrast",
            "gaussian_noise",
            "blur",
            "resize_variation",
            "compression_artifacts",
            "rotation",
            "cropping",
        ]
    )
    intensity: float = Field(default=0.15, gt=0.0, le=1.0)
    jpeg_quality: int = Field(default=40, ge=5, le=95)
    random_seed: int = Field(default=42, ge=0)


class NLPAuditConfig(MetrivaDomainModel):
    """Settings for NLP data quality, sentiment analysis, and lexical/noise robustness."""

    enabled: bool = True
    length_outlier_iqr_factor: float = Field(default=1.5, gt=0.5)
    imbalance_ratio_threshold: float = Field(default=5.0, gt=1.0)
    low_confidence_threshold: float = Field(default=0.6, gt=0.0, le=1.0)
    robustness_strategies: list[str] = Field(
        default_factory=lambda: [
            "case_change",
            "whitespace_change",
            "punctuation_change",
            "character_noise",
            "typo_noise",
            "token_synonym_swap",
            "length_variation",
        ]
    )
    max_char_edits: int = Field(default=2, ge=1, le=20)
    random_seed: int = Field(default=42, ge=0)


class TimeSeriesAuditConfig(MetrivaDomainModel):
    """Settings for temporal quality checking, forecasting, anomaly detection, and robustness."""

    enabled: bool = True
    forecast_horizon: int = Field(default=1, ge=1, le=1000)
    gap_multiplier: float = Field(default=2.5, gt=1.0)
    tolerance_ratio: float = Field(default=0.15, gt=0.0, le=1.0)
    robustness_strategies: list[str] = Field(
        default_factory=lambda: [
            "missing_intervals",
            "noise",
            "sudden_spikes",
            "distribution_shift",
            "out_of_range_values",
            "window_size_variation",
        ]
    )
    noise_level: float = Field(default=0.15, gt=0.0, le=2.0)
    spike_multiplier: float = Field(default=4.0, gt=1.0)
    random_seed: int = Field(default=42, ge=0)


class AdversarialTestConfig(MetrivaDomainModel):
    """Bounded configuration for empirical defensive robustness/adversarial evaluation."""

    enabled: bool = False
    regime: TestRegime = TestRegime.ADVERSARIAL_ROBUSTNESS
    domain: ModelDomain | None = None
    epsilon: float = Field(default=0.05, gt=0.0, le=2.0)
    max_char_edits: int = Field(default=2, ge=1, le=20)
    max_feature_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    stress_multiplier: float = Field(default=3.0, gt=1.0, le=20.0)
    random_seed: int = Field(default=42, ge=0)


class UniversalAuditConfig(MetrivaDomainModel):
    """Unified Phase 14 orchestration configuration across Vision, NLP, and Time Series."""

    include_data_quality: bool = True
    include_evaluation: bool = True
    include_robustness: bool = True
    include_adversarial: bool = False
    vision: VisionAuditConfig = Field(default_factory=VisionAuditConfig)
    nlp: NLPAuditConfig = Field(default_factory=NLPAuditConfig)
    time_series: TimeSeriesAuditConfig = Field(default_factory=TimeSeriesAuditConfig)
    adversarial: AdversarialTestConfig = Field(default_factory=AdversarialTestConfig)
    random_seed: int = Field(default=42, ge=0)


__all__ = [
    "AdversarialTestConfig",
    "NLPAuditConfig",
    "TestRegime",
    "TimeSeriesAuditConfig",
    "UniversalAuditConfig",
    "VisionAuditConfig",
]
