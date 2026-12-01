"""Typed exceptions for Phase 14 universal domain auditing & adversarial testing."""

from __future__ import annotations

from metriva.core.exceptions import MetrivaError


class UniversalDomainError(MetrivaError):
    """Base error for domain-specific evaluation, quality, or perturbation execution."""

    default_code = "METRIVA_UNIVERSAL_DOMAIN_ERROR"


class DomainValidationError(UniversalDomainError):
    """Raised when domain-specific inputs or contracts are invalid."""

    default_code = "METRIVA_DOMAIN_VALIDATION_ERROR"


class AdversarialBudgetError(UniversalDomainError):
    """Raised when perturbation budgets or adversarial constraints are violated."""

    default_code = "METRIVA_ADVERSARIAL_BUDGET_ERROR"


__all__ = [
    "AdversarialBudgetError",
    "DomainValidationError",
    "UniversalDomainError",
]
