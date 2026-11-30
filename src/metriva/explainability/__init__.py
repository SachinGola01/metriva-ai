"""Model explainability engine (global, local, and capability-aware) for MetrivaAI."""

from __future__ import annotations

from metriva.explainability.config import ExplainabilityConfig, ExplainabilityMethod
from metriva.explainability.engine import ExplainabilityEngine
from metriva.explainability.exceptions import ExplainabilityError
from metriva.explainability.results import (
    ExplainabilityCapabilityReport,
    ExplainabilityResult,
    ExplanationOrigin,
    FeatureImportanceEntry,
    LocalExplanationResult,
    LocalFeatureContribution,
)

__all__ = [
    "ExplainabilityCapabilityReport",
    "ExplainabilityConfig",
    "ExplainabilityEngine",
    "ExplainabilityError",
    "ExplainabilityMethod",
    "ExplainabilityResult",
    "ExplanationOrigin",
    "FeatureImportanceEntry",
    "LocalExplanationResult",
    "LocalFeatureContribution",
]
