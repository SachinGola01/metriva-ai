"""SDK configuration schema and 4-tier MetrivaConfig precedence integration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import Field

from metriva.advanced_testing import AdvancedTestingConfig
from metriva.ai import AdvisorConfig, HealthScoreConfig
from metriva.benchmarking import BenchmarkConfig
from metriva.comparison import ComparisonConfig
from metriva.core.config import MetrivaConfig, extract_explicit_config_overrides
from metriva.core.config_loader import load_config
from metriva.core.models import MetrivaDomainModel
from metriva.data_quality import DataQualityConfig
from metriva.deployment import DeploymentConfig
from metriva.drift import DriftConfig
from metriva.explainability import ExplainabilityConfig
from metriva.generalization import GeneralizationConfig, LearningCurveConfig
from metriva.reporting import ReportConfig
from metriva.robustness import PerturbationConfig, RobustnessConfig
from metriva.universal import UniversalAuditConfig


class SDKConfig(MetrivaDomainModel):
    """Unified SDK configuration layering MetrivaConfig and engine-specific configs."""

    core: MetrivaConfig = Field(default_factory=MetrivaConfig)
    data_quality: DataQualityConfig = Field(default_factory=DataQualityConfig)
    robustness: RobustnessConfig = Field(default_factory=RobustnessConfig)
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    explainability: ExplainabilityConfig = Field(default_factory=ExplainabilityConfig)
    generalization: GeneralizationConfig = Field(default_factory=GeneralizationConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    comparison: ComparisonConfig = Field(default_factory=ComparisonConfig)
    advisor: AdvisorConfig = Field(default_factory=AdvisorConfig)
    health: HealthScoreConfig = Field(default_factory=HealthScoreConfig)
    reporting: ReportConfig = Field(default_factory=ReportConfig)
    advanced_testing: AdvancedTestingConfig = Field(default_factory=AdvancedTestingConfig)
    universal: UniversalAuditConfig = Field(default_factory=UniversalAuditConfig)
    json_indent: int | None = Field(default=2, ge=0, le=8)
    configure_sdk_logging: bool = True

    def to_redacted_dict(self) -> dict[str, Any]:
        """Return a JSON-safe, secret-redacted representation of this SDK config."""
        payload = self.model_dump(mode="json")
        payload["core"] = self.core.to_redacted_dict()
        return payload


def resolve_sdk_config(
    config: MetrivaConfig | SDKConfig | None = None,
    *,
    config_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> SDKConfig:
    """Resolve an SDKConfig respecting MetrivaAI's 4-tier precedence loader."""
    if isinstance(config, SDKConfig):
        core_explicit = extract_explicit_config_overrides(config.core)
        merged_prog = (
            {**core_explicit, **dict(overrides)}
            if overrides is not None
            else (core_explicit if core_explicit else None)
        )
        resolved_core = load_config(
            config_path=config_path,
            environ=environ,
            overrides=merged_prog,
        )
        seed = resolved_core.evaluation.random_seed
        return config.model_copy(
            update={
                "core": resolved_core,
                "robustness": config.robustness.model_copy(
                    update={"random_seed": config.robustness.random_seed}
                ),
                "advanced_testing": (
                    config.advanced_testing.model_copy(update={"random_seed": seed})
                    if "advanced_testing" not in config.model_fields_set
                    else config.advanced_testing
                ),
                "deployment": (
                    config.deployment.model_copy(update={"random_seed": seed})
                    if "deployment" not in config.model_fields_set
                    else config.deployment
                ),
            }
        )

    explicit_core = config if isinstance(config, MetrivaConfig) else None
    merged_overrides: Mapping[str, Any] | MetrivaConfig | None
    if explicit_core is not None and overrides is not None:
        merged_overrides = {**extract_explicit_config_overrides(explicit_core), **dict(overrides)}
    elif explicit_core is not None:
        merged_overrides = explicit_core
    else:
        merged_overrides = overrides

    resolved_core = load_config(
        config_path=config_path,
        environ=environ,
        overrides=merged_overrides,
    )

    seed = resolved_core.evaluation.random_seed
    return SDKConfig(
        core=resolved_core,
        robustness=RobustnessConfig(random_seed=seed),
        perturbation=PerturbationConfig(random_seed=seed),
        drift=DriftConfig(random_seed=seed),
        explainability=ExplainabilityConfig(random_seed=seed),
        generalization=GeneralizationConfig(
            random_seed=seed,
            learning_curve=LearningCurveConfig(random_seed=seed),
        ),
        benchmark=BenchmarkConfig(random_seed=seed),
        deployment=DeploymentConfig(random_seed=seed),
        comparison=ComparisonConfig(random_seed=seed),
        advanced_testing=AdvancedTestingConfig(random_seed=seed),
    )


__all__ = [
    "SDKConfig",
    "resolve_sdk_config",
]
