"""Extensible provider interface for optional future narrative refinement."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from metriva.ai.results import AdvisorResult


@runtime_checkable
class AdvisorNarrativeProvider(Protocol):
    """Protocol for optional offline or external narrative refinement providers.

    Providers receive an already-verified, rule-based ``AdvisorResult`` and must
    never alter measured evidence, remove rule-based issues, or invent metrics.
    """

    provider_name: str

    def refine(self, result: AdvisorResult) -> AdvisorResult:
        """Optionally refine wording/ordering strictly grounded in existing evidence."""
        ...


class RuleBasedNarrativeProvider:
    """Default local-first, offline provider requiring zero external APIs or keys."""

    provider_name: str = "deterministic_rule_engine"

    def refine(self, result: AdvisorResult) -> AdvisorResult:
        """Return deterministic rule-based result unchanged."""
        return result


__all__ = [
    "AdvisorNarrativeProvider",
    "RuleBasedNarrativeProvider",
]
