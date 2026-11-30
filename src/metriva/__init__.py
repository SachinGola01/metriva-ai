"""MetrivaAI: Local-first ML model evaluation, testing, recommendation, and optimization.

Exposes package version metadata and lightweight shared Core Engine integration
points (such as ``audit_data_quality``). Full SDK model-audit, CLI, and Web
workflows are being built incrementally across development phases.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from metriva._version import __version__, __version_info__

if TYPE_CHECKING:
    from metriva.data_quality import DataQualityResult


def audit_data_quality(*args: Any, **kwargs: Any) -> DataQualityResult:
    """Run MetrivaAI Data Quality & Data Leakage Detection on a dataset."""
    from metriva.data_quality import audit_data_quality as _audit_data_quality

    return _audit_data_quality(*args, **kwargs)


__all__ = ["__version__", "__version_info__", "audit_data_quality"]
