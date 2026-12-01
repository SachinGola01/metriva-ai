"""MetrivaAI: Local-first ML model evaluation, testing, recommendation, and optimization.

Public Python SDK entry points backed by one shared Core Engine without eager
heavy framework imports on ``import metriva``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from metriva._version import __version__, __version_info__

if TYPE_CHECKING:
    from metriva.core.config import MetrivaConfig
    from metriva.core.exceptions import MetrivaError
    from metriva.core.models import EvaluationConfig
    from metriva.sdk import (
        AdvisorConfig,
        AdvisorResult,
        BenchmarkConfig,
        BusinessConstraints,
        ComparisonConfig,
        GeneralizationConfig,
        GeneralizationDiagnosis,
        GeneralizationResult,
        HealthScoreConfig,
        HealthStatus,
        HealthWeights,
        LearningCurveConfig,
        MetrivaClient,
        ModelAuditReport,
        ModelBenchmarkResult,
        ModelComparisonResult,
        ModelHealthResult,
        RankingWeights,
        RecommendationPriority,
        SDKConfig,
        SoftPreferences,
        WinnerRecommendation,
        analyze_generalization,
        audit_data_quality,
        audit_model,
        calculate_model_health,
        compare_models,
        detect_model_drift,
        evaluate_model,
        explain_model,
        generate_recommendations,
        get_environment_info,
        inspect_model_artifact,
        load_model,
        load_sdk_config,
        run_advanced_testing,
        run_perturbation_analysis,
        run_robustness_test,
        save_json,
        summarize_result,
        to_dict,
        to_json,
    )

_LAZY_SDK_EXPORTS: frozenset[str] = frozenset(
    {
        "AdvisorConfig",
        "AdvisorResult",
        "BenchmarkConfig",
        "BusinessConstraints",
        "ComparisonConfig",
        "EvaluationConfig",
        "GeneralizationConfig",
        "GeneralizationDiagnosis",
        "GeneralizationResult",
        "HealthScoreConfig",
        "HealthStatus",
        "HealthWeights",
        "LearningCurveConfig",
        "MetrivaClient",
        "MetrivaConfig",
        "MetrivaError",
        "ModelAuditReport",
        "ModelBenchmarkResult",
        "ModelComparisonResult",
        "ModelHealthResult",
        "RankingWeights",
        "RecommendationPriority",
        "SDKConfig",
        "SoftPreferences",
        "WinnerRecommendation",
        "analyze_generalization",
        "audit_data_quality",
        "audit_model",
        "calculate_model_health",
        "compare_models",
        "detect_model_drift",
        "evaluate_model",
        "explain_model",
        "generate_recommendations",
        "get_environment_info",
        "inspect_model_artifact",
        "load_model",
        "load_sdk_config",
        "run_advanced_testing",
        "run_perturbation_analysis",
        "run_robustness_test",
        "save_json",
        "summarize_result",
        "to_dict",
        "to_json",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily resolve public SDK functions and classes while preserving full signatures."""
    if name in _LAZY_SDK_EXPORTS:
        from metriva import sdk as _sdk

        return getattr(_sdk, name)
    raise AttributeError(f"module 'metriva' has no attribute {name!r}")


__all__ = [
    "AdvisorConfig",
    "AdvisorResult",
    "BenchmarkConfig",
    "BusinessConstraints",
    "ComparisonConfig",
    "EvaluationConfig",
    "GeneralizationConfig",
    "GeneralizationDiagnosis",
    "GeneralizationResult",
    "HealthScoreConfig",
    "HealthStatus",
    "HealthWeights",
    "LearningCurveConfig",
    "MetrivaClient",
    "MetrivaConfig",
    "MetrivaError",
    "ModelAuditReport",
    "ModelBenchmarkResult",
    "ModelComparisonResult",
    "ModelHealthResult",
    "RankingWeights",
    "RecommendationPriority",
    "SDKConfig",
    "SoftPreferences",
    "WinnerRecommendation",
    "__version__",
    "__version_info__",
    "analyze_generalization",
    "audit_data_quality",
    "audit_model",
    "calculate_model_health",
    "compare_models",
    "detect_model_drift",
    "evaluate_model",
    "explain_model",
    "generate_recommendations",
    "get_environment_info",
    "inspect_model_artifact",
    "load_model",
    "load_sdk_config",
    "run_advanced_testing",
    "run_perturbation_analysis",
    "run_robustness_test",
    "save_json",
    "summarize_result",
    "to_dict",
    "to_json",
]
