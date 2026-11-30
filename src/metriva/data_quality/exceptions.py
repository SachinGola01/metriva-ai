"""Data quality and leakage detection exceptions built on Phase 2 core errors."""

from __future__ import annotations

from metriva.core.exceptions import DatasetError, ValidationError


class DataQualityError(DatasetError):
    """Base exception raised by the MetrivaAI Data Quality & Leakage Engine."""

    default_code = "METRIVA_DATA_QUALITY_ERROR"


class LeakageAnalysisError(DataQualityError):
    """Raised when leakage analysis configuration or inputs are invalid."""

    default_code = "METRIVA_LEAKAGE_ANALYSIS_ERROR"


__all__ = [
    "DataQualityError",
    "DatasetError",
    "LeakageAnalysisError",
    "ValidationError",
]
