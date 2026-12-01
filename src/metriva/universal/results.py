"""Validated Pydantic v2 domain audit result contracts for Phase 14."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.core.enums import ModelDomain, TaskType
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.evaluation.results import EvaluationResult
from metriva.universal.config import TestRegime


def _opt_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return validate_finite_float(value, name)


class ImageDataQualityReport(MetrivaDomainModel):
    """Computer vision image dataset & optional annotation quality diagnostics."""

    total_samples: int = Field(ge=0)
    valid_image_count: int = Field(default=0, ge=0)
    missing_file_count: int = Field(default=0, ge=0)
    corrupted_image_count: int = Field(default=0, ge=0)
    unsupported_format_count: int = Field(default=0, ge=0)
    unique_shapes: list[tuple[int, ...]] = Field(default_factory=list)
    unique_channel_counts: list[int] = Field(default_factory=list)
    channel_inconsistency_detected: bool = False
    duplicate_image_count: int = Field(default=0, ge=0)
    empty_annotation_count: int = Field(default=0, ge=0)
    invalid_bbox_count: int = Field(default=0, ge=0)
    class_distribution: dict[str, int] = Field(default_factory=dict)
    imbalance_ratio: float | None = Field(default=None, ge=1.0)
    class_imbalance_detected: bool = False
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("imbalance_ratio")
    @classmethod
    def _check_imb(cls, value: float | None) -> float | None:
        return _opt_finite(value, "imbalance_ratio")


class ObjectDetectionClassMetrics(MetrivaDomainModel):
    """Per-class detection evaluation metrics at a configured IoU threshold."""

    class_label: str
    ground_truth_count: int = Field(ge=0)
    prediction_count: int = Field(ge=0)
    true_positives: int = Field(default=0, ge=0)
    false_positives: int = Field(default=0, ge=0)
    false_negatives: int = Field(default=0, ge=0)
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    average_precision: float = Field(default=0.0, ge=0.0, le=1.0)


class ObjectDetectionEvaluationReport(MetrivaDomainModel):
    """Structured object detection evaluation (IoU, Precision, Recall, AP, mAP)."""

    image_count: int = Field(ge=0)
    iou_threshold: float = Field(gt=0.0, le=1.0)
    map: float = Field(ge=0.0, le=1.0)
    map_50: float | None = Field(default=None, ge=0.0, le=1.0)
    map_75: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    true_positives: int = Field(default=0, ge=0)
    false_positives: int = Field(default=0, ge=0)
    false_negatives: int = Field(default=0, ge=0)
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    high_confidence_fp_count: int = Field(default=0, ge=0)
    per_class: dict[str, ObjectDetectionClassMetrics] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @field_validator(
        "map",
        "map_50",
        "map_75",
        "mean_iou",
        "precision",
        "recall",
        "f1",
        "mean_confidence",
    )
    @classmethod
    def _check_det(cls, value: float | None) -> float | None:
        return _opt_finite(value, "detection_metric")


class TextDataQualityReport(MetrivaDomainModel):
    """NLP text dataset quality, length outlier, imbalance, and overlap leakage summary."""

    total_samples: int = Field(ge=0)
    empty_text_count: int = Field(default=0, ge=0)
    missing_text_count: int = Field(default=0, ge=0)
    duplicate_text_count: int = Field(default=0, ge=0)
    invalid_encoding_count: int = Field(default=0, ge=0)
    unexpected_type_count: int = Field(default=0, ge=0)
    min_char_length: int = Field(default=0, ge=0)
    max_char_length: int = Field(default=0, ge=0)
    mean_char_length: float = Field(default=0.0, ge=0.0)
    length_outlier_indices: list[int] = Field(default_factory=list)
    label_distribution: dict[str, int] = Field(default_factory=dict)
    imbalance_ratio: float | None = Field(default=None, ge=1.0)
    class_imbalance_detected: bool = False
    train_test_overlap_count: int = Field(default=0, ge=0)
    train_test_overlap_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("mean_char_length", "imbalance_ratio", "train_test_overlap_ratio")
    @classmethod
    def _check_nlp_q(cls, value: float | None) -> float | None:
        return _opt_finite(value, "nlp_quality_metric")


class SentimentAnalysisReport(MetrivaDomainModel):
    """Class-wise sentiment / text classification error & confidence diagnostics."""

    per_class_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    class_imbalance_ratio: float | None = Field(default=None, ge=1.0)
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    low_confidence_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    error_count: int = Field(default=0, ge=0)
    error_breakdown: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("class_imbalance_ratio", "mean_confidence", "low_confidence_rate")
    @classmethod
    def _check_sent(cls, value: float | None) -> float | None:
        return _opt_finite(value, "sentiment_metric")


class TimeSeriesDataQualityReport(MetrivaDomainModel):
    """Temporal ordering, timestamp completeness, irregular frequency & leakage check."""

    observation_count: int = Field(ge=0)
    missing_value_count: int = Field(default=0, ge=0)
    missing_timestamp_count: int = Field(default=0, ge=0)
    duplicate_timestamp_count: int = Field(default=0, ge=0)
    out_of_order_count: int = Field(default=0, ge=0)
    irregular_interval_count: int = Field(default=0, ge=0)
    gap_count: int = Field(default=0, ge=0)
    detected_frequency_seconds: float | None = Field(default=None, ge=0.0)
    future_leakage_suspected: bool = False
    future_leakage_evidence: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("detected_frequency_seconds")
    @classmethod
    def _check_ts_freq(cls, value: float | None) -> float | None:
        return _opt_finite(value, "detected_frequency_seconds")


class TimeSeriesAnomalyReport(MetrivaDomainModel):
    """Time-series anomaly detection evaluation including FPR and detection delay."""

    observation_count: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    false_positive_rate: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    true_anomaly_events: int = Field(default=0, ge=0)
    detected_anomaly_events: int = Field(default=0, ge=0)
    mean_detection_delay_steps: float | None = Field(default=None, ge=0.0)
    max_detection_delay_steps: float | None = Field(default=None, ge=0.0)
    warnings: list[str] = Field(default_factory=list)

    @field_validator(
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "accuracy",
        "mean_detection_delay_steps",
        "max_detection_delay_steps",
    )
    @classmethod
    def _check_anom(cls, value: float | None) -> float | None:
        return _opt_finite(value, "anomaly_metric")


class DomainPerturbationScenarioResult(MetrivaDomainModel):
    """Outcome of a single domain robustness, adversarial, or stress perturbation."""

    strategy: str
    regime: TestRegime = TestRegime.ORDINARY_ROBUSTNESS
    meaning_preserving: bool | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    budget_used: float | None = Field(default=None, ge=0.0)
    budget_within_limit: bool = True
    executed: bool = True
    unsupported_reason: str | None = None
    baseline_metric: float | None = None
    perturbed_metric: float | None = None
    degradation: float | None = Field(default=None, ge=0.0)
    relative_degradation: float | None = Field(default=None, ge=0.0)
    prediction_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    prediction_consistency: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_confidence_shift: float | None = None

    @field_validator(
        "budget_used",
        "baseline_metric",
        "perturbed_metric",
        "degradation",
        "relative_degradation",
        "prediction_flip_rate",
        "prediction_consistency",
        "mean_confidence_shift",
    )
    @classmethod
    def _check_scen(cls, value: float | None) -> float | None:
        return _opt_finite(value, "domain_perturbation_metric")


class AdversarialAssessmentReport(MetrivaDomainModel):
    """Defensive empirical adversarial/stress assessment explicitly disclaiming formal proof."""

    regime: TestRegime = TestRegime.ADVERSARIAL_ROBUSTNESS
    domain: ModelDomain
    is_formal_certification: bool = False
    certification_disclaimer: str = (
        "Empirical bounded perturbation test; does not constitute formal mathematical "
        "adversarial robustness certification."
    )
    budget: dict[str, Any] = Field(default_factory=dict)
    scenarios: list[DomainPerturbationScenarioResult] = Field(default_factory=list)
    worst_case_degradation: float | None = Field(default=None, ge=0.0)
    max_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    robustness_score: float | None = Field(default=None, ge=0.0, le=100.0)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("worst_case_degradation", "max_flip_rate", "robustness_score")
    @classmethod
    def _check_adv(cls, value: float | None) -> float | None:
        return _opt_finite(value, "adversarial_metric")


class UniversalDomainResult(MetrivaDomainModel):
    """Complete JSON-safe audit result across Vision, NLP, Time Series & Tabular domains."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    domain: ModelDomain
    task_type: TaskType | None = None
    model_name: str | None = None
    framework: str = "custom"
    evaluation: EvaluationResult | None = None
    object_detection: ObjectDetectionEvaluationReport | None = None
    anomaly_evaluation: TimeSeriesAnomalyReport | None = None
    sentiment_analysis: SentimentAnalysisReport | None = None
    image_quality: ImageDataQualityReport | None = None
    text_quality: TextDataQualityReport | None = None
    time_series_quality: TimeSeriesDataQualityReport | None = None
    robustness_scenarios: list[DomainPerturbationScenarioResult] = Field(default_factory=list)
    adversarial: AdversarialAssessmentReport | None = None
    capabilities_used: dict[str, Any] = Field(default_factory=dict)
    unsupported_operations: dict[str, str] = Field(default_factory=dict)
    optional_dependencies: dict[str, bool] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    audited_at: datetime

    @field_validator("duration_seconds")
    @classmethod
    def _check_dur(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("audited_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "audited_at")

    def summary(self) -> str:
        """Return a readable summary across evaluation, domain quality, and robustness."""
        task_label = self.task_type.value if self.task_type is not None else "data_only"
        lines = [
            f"UniversalDomainResult | domain={self.domain.value} | task={task_label} | "
            f"model={self.model_name or 'N/A'}"
        ]
        if self.evaluation is not None:
            lines.append(f"  Evaluation Metrics: {self.evaluation.metrics}")
        if self.object_detection is not None:
            od = self.object_detection
            lines.append(
                f"  Object Detection: mAP={od.map:.4f} | P={od.precision:.4f} | R={od.recall:.4f}"
            )
        if self.anomaly_evaluation is not None:
            an = self.anomaly_evaluation
            lines.append(
                f"  Anomaly Detection: F1={an.f1:.4f} | P={an.precision:.4f} | "
                f"R={an.recall:.4f} | FPR={an.false_positive_rate:.4f}"
            )
        if self.image_quality is not None:
            iq = self.image_quality
            lines.append(
                f"  Image Quality: valid={iq.valid_image_count}/{iq.total_samples} | "
                f"duplicates={iq.duplicate_image_count} | invalid_bboxes={iq.invalid_bbox_count}"
            )
        if self.text_quality is not None:
            tq = self.text_quality
            lines.append(
                f"  Text Quality: samples={tq.total_samples} | empty={tq.empty_text_count} | "
                f"duplicates={tq.duplicate_text_count} | overlap={tq.train_test_overlap_count}"
            )
        if self.time_series_quality is not None:
            tsq = self.time_series_quality
            lines.append(
                f"  Time Series Quality: obs={tsq.observation_count} | "
                f"out_of_order={tsq.out_of_order_count} | gaps={tsq.gap_count} | "
                f"future_leakage={tsq.future_leakage_suspected}"
            )
        if self.robustness_scenarios:
            executed_n = sum(1 for s in self.robustness_scenarios if s.executed)
            lines.append(
                f"  Robustness Scenarios: executed={executed_n}/{len(self.robustness_scenarios)}"
            )
        if self.adversarial is not None:
            lines.append(
                f"  Adversarial ({self.adversarial.regime.value}): "
                f"max_flip={self.adversarial.max_flip_rate}"
            )
        return "\n".join(lines)


__all__ = [
    "AdversarialAssessmentReport",
    "DomainPerturbationScenarioResult",
    "ImageDataQualityReport",
    "ObjectDetectionClassMetrics",
    "ObjectDetectionEvaluationReport",
    "SentimentAnalysisReport",
    "TextDataQualityReport",
    "TimeSeriesAnomalyReport",
    "TimeSeriesDataQualityReport",
    "UniversalDomainResult",
]
