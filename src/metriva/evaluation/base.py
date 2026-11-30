"""Base evaluator abstraction for task-specific evaluation runners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from metriva.core.enums import TaskType
from metriva.core.models import EvaluationConfig
from metriva.evaluation.metrics import MetricRegistry
from metriva.evaluation.predictions import NormalizedPredictions
from metriva.evaluation.results import EvaluationResult
from metriva.evaluation.validation import PreparedInputs


class BaseTaskEvaluator(ABC):
    """Abstract base class for task-specific evaluation evaluators."""

    supported_tasks: ClassVar[tuple[TaskType, ...]]

    def __init__(self, metric_registry: MetricRegistry) -> None:
        self.metric_registry = metric_registry

    @abstractmethod
    def evaluate(
        self,
        *,
        prepared: PreparedInputs,
        predictions: NormalizedPredictions,
        config: EvaluationConfig,
        duration_seconds: float,
    ) -> EvaluationResult:
        """Compute task-specific metrics and assemble an EvaluationResult."""


__all__ = ["BaseTaskEvaluator"]
