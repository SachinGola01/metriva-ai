"""Centralized, extensible metric definition registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from metriva.core.enums import TaskType
from metriva.core.models import MetrivaDomainModel
from metriva.core.validation import validate_non_empty_string
from metriva.evaluation.exceptions import MetricRegistrationError


class PredictionType(str, Enum):
    """Model output type required to compute a metric."""

    PREDICTIONS = "predictions"
    PROBABILITIES = "probabilities"
    DECISION_SCORES = "decision_scores"
    FEATURES_AND_CLUSTERS = "features_and_clusters"


class OptimizationDirection(str, Enum):
    """Desired direction for metric optimization and candidate comparisons."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"
    NONE = "none"


class MetricDefinition(MetrivaDomainModel):
    """Immutable metadata contract describing an evaluation metric."""

    metric_id: str
    display_name: str
    description: str
    supported_tasks: tuple[TaskType, ...]
    required_prediction_type: PredictionType
    optimization_direction: OptimizationDirection
    optional_inputs: tuple[str, ...] = ()


MetricCalculator = Callable[..., float | None]


@dataclass(frozen=True)
class RegisteredMetric:
    """Pair of metric metadata and its calculation callable."""

    definition: MetricDefinition
    calculator: MetricCalculator


class MetricRegistry:
    """Registry storing metric metadata and pure metric computation callables."""

    def __init__(self) -> None:
        self._metrics: dict[str, RegisteredMetric] = {}

    def register(
        self,
        definition: MetricDefinition,
        calculator: MetricCalculator,
        *,
        overwrite: bool = False,
    ) -> None:
        """Register a metric definition and calculator without dynamic code execution."""
        metric_id = validate_non_empty_string(definition.metric_id, "metric_id").lower()
        if not callable(calculator):
            raise MetricRegistrationError(
                f"Calculator for metric '{metric_id}' must be callable.",
                context={"metric_id": metric_id},
            )
        if metric_id in self._metrics and not overwrite:
            raise MetricRegistrationError(
                f"Metric '{metric_id}' is already registered.",
                context={"metric_id": metric_id},
            )
        normalized_def = definition.model_copy(update={"metric_id": metric_id})
        self._metrics[metric_id] = RegisteredMetric(
            definition=normalized_def,
            calculator=calculator,
        )

    def has(self, metric_id: str) -> bool:
        """Return True if a metric ID is registered."""
        return metric_id.strip().lower() in self._metrics

    def get(self, metric_id: str) -> RegisteredMetric:
        """Retrieve a registered metric by ID."""
        normalized = metric_id.strip().lower()
        if normalized not in self._metrics:
            raise MetricRegistrationError(
                f"Metric '{metric_id}' is not registered in MetricRegistry.",
                context={"metric_id": metric_id},
            )
        return self._metrics[normalized]

    def list_metrics(self, task_type: TaskType | None = None) -> list[MetricDefinition]:
        """List registered metric definitions, optionally filtered by TaskType."""
        definitions = [entry.definition for entry in self._metrics.values()]
        if task_type is None:
            return definitions
        return [defn for defn in definitions if task_type in defn.supported_tasks]

    def is_compatible(self, metric_id: str, task_type: TaskType) -> bool:
        """Return True if a registered metric supports the requested TaskType."""
        normalized = metric_id.strip().lower()
        entry = self._metrics.get(normalized)
        if entry is None:
            return False
        return task_type in entry.definition.supported_tasks


def _register_builtin_metrics(registry: MetricRegistry) -> None:
    """Populate built-in metric metadata and calculation callables."""
    from metriva.evaluation.classification import BUILTIN_CLASSIFICATION_SPECS
    from metriva.evaluation.clustering import BUILTIN_CLUSTERING_SPECS
    from metriva.evaluation.regression import BUILTIN_REGRESSION_SPECS

    for definition, calculator in (
        *BUILTIN_CLASSIFICATION_SPECS,
        *BUILTIN_REGRESSION_SPECS,
        *BUILTIN_CLUSTERING_SPECS,
    ):
        registry.register(definition, calculator)


def create_default_metric_registry() -> MetricRegistry:
    """Create a MetricRegistry populated with all built-in MetrivaAI metrics."""
    registry = MetricRegistry()
    _register_builtin_metrics(registry)
    return registry


_default_metric_registry: MetricRegistry | None = None


def get_default_metric_registry() -> MetricRegistry:
    """Return the shared lazily initialized default MetricRegistry."""
    global _default_metric_registry
    if _default_metric_registry is None:
        _default_metric_registry = create_default_metric_registry()
    return _default_metric_registry


def evaluate_registered_metric(
    registry: MetricRegistry,
    metric_id: str,
    **kwargs: Any,
) -> float | None:
    """Invoke a registered metric calculator cleanly."""
    entry = registry.get(metric_id)
    return entry.calculator(**kwargs)


__all__ = [
    "MetricCalculator",
    "MetricDefinition",
    "MetricRegistry",
    "OptimizationDirection",
    "PredictionType",
    "RegisteredMetric",
    "create_default_metric_registry",
    "evaluate_registered_metric",
    "get_default_metric_registry",
]
