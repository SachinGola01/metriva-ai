"""Python SDK interface layer for MetrivaAI.

Provides programmatic entry points backed by the shared Core Engine. Currently
exposes ``audit_data_quality`` (Phase 5); full ``metriva.audit()`` model audit
workflows remain planned for the SDK phase.
"""

from __future__ import annotations

from metriva.data_quality import (
    DataQualityConfig,
    DataQualityEngine,
    DataQualityResult,
    audit_data_quality,
)

__all__ = [
    "DataQualityConfig",
    "DataQualityEngine",
    "DataQualityResult",
    "audit_data_quality",
]
