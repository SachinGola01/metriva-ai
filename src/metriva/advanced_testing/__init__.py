"""Unified Advanced Model Testing Engine coordinating robustness, drift, and explainability."""

from __future__ import annotations

from metriva.advanced_testing.config import AdvancedTestingConfig
from metriva.advanced_testing.engine import (
    AdvancedTestingEngine,
    AdvancedTestingError,
    detect_model_drift,
    explain_model,
    run_advanced_testing,
    run_perturbation_analysis,
    run_robustness_test,
)
from metriva.advanced_testing.results import (
    AdvancedTestingResult,
    AdvancedTestingScores,
    CheckStatus,
)

__all__ = [
    "AdvancedTestingConfig",
    "AdvancedTestingEngine",
    "AdvancedTestingError",
    "AdvancedTestingResult",
    "AdvancedTestingScores",
    "CheckStatus",
    "detect_model_drift",
    "explain_model",
    "run_advanced_testing",
    "run_perturbation_analysis",
    "run_robustness_test",
]
