"""MetrivaAI: Local-first ML model evaluation, testing, recommendation, and optimization.

Exposes package version metadata and lightweight shared Core Engine SDK entry
points (``audit_data_quality``, ``run_robustness_test``, ``run_perturbation_analysis``,
``detect_model_drift``, ``explain_model``, and ``run_advanced_testing``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from metriva._version import __version__, __version_info__

if TYPE_CHECKING:
    from metriva.advanced_testing import AdvancedTestingResult
    from metriva.data_quality import DataQualityResult
    from metriva.drift import DriftResult
    from metriva.explainability import ExplainabilityResult
    from metriva.robustness import PerturbationAnalysisReport, RobustnessResult


def audit_data_quality(*args: Any, **kwargs: Any) -> DataQualityResult:
    """Run MetrivaAI Data Quality & Data Leakage Detection on a dataset."""
    from metriva.data_quality import audit_data_quality as _audit_data_quality

    return _audit_data_quality(*args, **kwargs)


def run_robustness_test(*args: Any, **kwargs: Any) -> RobustnessResult:
    """Run MetrivaAI Robustness Testing on a model and labeled dataset."""
    from metriva.advanced_testing import run_robustness_test as _run_robustness_test

    return _run_robustness_test(*args, **kwargs)


def run_perturbation_analysis(*args: Any, **kwargs: Any) -> PerturbationAnalysisReport:
    """Run MetrivaAI Perturbation Analysis on a model and input dataset."""
    from metriva.advanced_testing import (
        run_perturbation_analysis as _run_perturbation_analysis,
    )

    return _run_perturbation_analysis(*args, **kwargs)


def detect_model_drift(*args: Any, **kwargs: Any) -> DriftResult:
    """Run MetrivaAI Data, Prediction, and Concept Drift Detection."""
    from metriva.advanced_testing import detect_model_drift as _detect_model_drift

    return _detect_model_drift(*args, **kwargs)


def explain_model(*args: Any, **kwargs: Any) -> ExplainabilityResult:
    """Run MetrivaAI Global & Local Model Explainability."""
    from metriva.advanced_testing import explain_model as _explain_model

    return _explain_model(*args, **kwargs)


def run_advanced_testing(*args: Any, **kwargs: Any) -> AdvancedTestingResult:
    """Run MetrivaAI Unified Advanced Model Testing Engine."""
    from metriva.advanced_testing import run_advanced_testing as _run_advanced_testing

    return _run_advanced_testing(*args, **kwargs)


__all__ = [
    "__version__",
    "__version_info__",
    "audit_data_quality",
    "detect_model_drift",
    "explain_model",
    "run_advanced_testing",
    "run_perturbation_analysis",
    "run_robustness_test",
]
