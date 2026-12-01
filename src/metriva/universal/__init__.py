"""Phase 14 Universal Framework Expansion & Advanced Testing public exports."""

from __future__ import annotations

from metriva.universal.adversarial import run_adversarial_test
from metriva.universal.config import (
    AdversarialTestConfig,
    NLPAuditConfig,
    TestRegime,
    TimeSeriesAuditConfig,
    UniversalAuditConfig,
    VisionAuditConfig,
)
from metriva.universal.engine import UniversalAuditEngine
from metriva.universal.exceptions import (
    AdversarialBudgetError,
    DomainValidationError,
    UniversalDomainError,
)
from metriva.universal.nlp import (
    analyze_sentiment_or_text_errors,
    apply_text_perturbation,
    audit_text_data_quality,
    test_text_robustness,
)
from metriva.universal.results import (
    AdversarialAssessmentReport,
    DomainPerturbationScenarioResult,
    ImageDataQualityReport,
    ObjectDetectionClassMetrics,
    ObjectDetectionEvaluationReport,
    SentimentAnalysisReport,
    TextDataQualityReport,
    TimeSeriesAnomalyReport,
    TimeSeriesDataQualityReport,
    UniversalDomainResult,
)
from metriva.universal.time_series import (
    apply_time_series_perturbation,
    audit_time_series_quality,
    evaluate_time_series_anomaly,
    test_time_series_robustness,
)
from metriva.universal.vision import (
    apply_image_perturbation,
    audit_image_data_quality,
    compute_iou,
    evaluate_object_detection,
    test_image_robustness,
)

__all__ = [
    "AdversarialAssessmentReport",
    "AdversarialBudgetError",
    "AdversarialTestConfig",
    "DomainPerturbationScenarioResult",
    "DomainValidationError",
    "ImageDataQualityReport",
    "NLPAuditConfig",
    "ObjectDetectionClassMetrics",
    "ObjectDetectionEvaluationReport",
    "SentimentAnalysisReport",
    "TestRegime",
    "TextDataQualityReport",
    "TimeSeriesAnomalyReport",
    "TimeSeriesAuditConfig",
    "TimeSeriesDataQualityReport",
    "UniversalAuditConfig",
    "UniversalAuditEngine",
    "UniversalDomainError",
    "UniversalDomainResult",
    "VisionAuditConfig",
    "analyze_sentiment_or_text_errors",
    "apply_image_perturbation",
    "apply_text_perturbation",
    "apply_time_series_perturbation",
    "audit_image_data_quality",
    "audit_text_data_quality",
    "audit_time_series_quality",
    "compute_iou",
    "evaluate_object_detection",
    "evaluate_time_series_anomaly",
    "run_adversarial_test",
    "test_image_robustness",
    "test_text_robustness",
    "test_time_series_robustness",
]
