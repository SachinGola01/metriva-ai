"""Python SDK interface layer for MetrivaAI.

Provides programmatic entry points backed by the shared Core Engine across
Data Quality & Leakage Detection (Phase 5) and Advanced Model Testing (Phase 6).
Full ``metriva.audit()`` model audit workflows remain planned for the SDK phase.
"""

from __future__ import annotations

from metriva.advanced_testing import (
    AdvancedTestingConfig,
    AdvancedTestingEngine,
    AdvancedTestingResult,
    detect_model_drift,
    explain_model,
    run_advanced_testing,
    run_perturbation_analysis,
    run_robustness_test,
)
from metriva.data_quality import (
    DataQualityConfig,
    DataQualityEngine,
    DataQualityResult,
    audit_data_quality,
)
from metriva.drift import DriftConfig, DriftDetectionEngine, DriftResult
from metriva.explainability import ExplainabilityConfig, ExplainabilityEngine, ExplainabilityResult
from metriva.robustness import (
    PerturbationAnalysisReport,
    PerturbationAnalyzer,
    PerturbationConfig,
    RobustnessConfig,
    RobustnessEngine,
    RobustnessResult,
)

__all__ = [
    "AdvancedTestingConfig",
    "AdvancedTestingEngine",
    "AdvancedTestingResult",
    "DataQualityConfig",
    "DataQualityEngine",
    "DataQualityResult",
    "DriftConfig",
    "DriftDetectionEngine",
    "DriftResult",
    "ExplainabilityConfig",
    "ExplainabilityEngine",
    "ExplainabilityResult",
    "PerturbationAnalysisReport",
    "PerturbationAnalyzer",
    "PerturbationConfig",
    "RobustnessConfig",
    "RobustnessEngine",
    "RobustnessResult",
    "audit_data_quality",
    "detect_model_drift",
    "explain_model",
    "run_advanced_testing",
    "run_perturbation_analysis",
    "run_robustness_test",
]
