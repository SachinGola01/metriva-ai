"""Standardized capability model for MetrivaAI model adapters."""

from __future__ import annotations

from pydantic import Field

from metriva.core.models import MetrivaDomainModel

CORE_CAPABILITY_NAMES: tuple[str, ...] = (
    "predict",
    "predict_proba",
    "decision_function",
    "feature_importance",
    "feature_names",
    "metadata_inspection",
    "batch_inference",
    "serialization",
    "native_loading",
)


class ModelCapabilities(MetrivaDomainModel):
    """Accurate, runtime-inspected capability flags for an adapted ML model.

    Values follow tri-state semantics:
    - ``True``: verified supported on the inspected model instance
    - ``False``: verified unsupported on the inspected model instance
    - ``None``: unknown or cannot be safely determined without execution
    """

    predict: bool | None = None
    predict_proba: bool | None = None
    decision_function: bool | None = None
    feature_importance: bool | None = None
    feature_names: bool | None = None
    metadata_inspection: bool | None = None
    batch_inference: bool | None = None
    serialization: bool | None = None
    native_loading: bool | None = None
    supported_domains: tuple[str, ...] = ()
    custom_capabilities: dict[str, bool | None] = Field(default_factory=dict)
    capability_notes: dict[str, str] = Field(default_factory=dict)

    def get_capability(self, name: str) -> bool | None:
        """Return capability support status, returning ``None`` for unknown names."""
        normalized = name.strip()
        if not normalized:
            return None
        if normalized in CORE_CAPABILITY_NAMES:
            value: bool | None = getattr(self, normalized)
            return value
        return self.custom_capabilities.get(normalized, None)

    def is_supported(self, name: str) -> bool:
        """Return ``True`` only when a capability is verified supported."""
        return self.get_capability(name) is True

    def status_label(self, name: str) -> str:
        """Return a human-readable capability status label."""
        status = self.get_capability(name)
        if status is True:
            return "supported"
        if status is False:
            return "unsupported"
        return "unknown"

    def summary(self) -> dict[str, str]:
        """Return a mapping of all core and custom capabilities to status labels."""
        result = {name: self.status_label(name) for name in CORE_CAPABILITY_NAMES}
        for custom_name in sorted(self.custom_capabilities):
            result[custom_name] = self.status_label(custom_name)
        return result


__all__ = [
    "CORE_CAPABILITY_NAMES",
    "ModelCapabilities",
]
