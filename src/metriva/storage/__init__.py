"""Persistent local metadata and artifact storage contracts for MetrivaAI."""

from __future__ import annotations

from metriva.storage.models import (
    JobLifecycleStatus,
    RegisteredAgentRecord,
    RegisteredDatasetRecord,
    RegisteredModelRecord,
    WebAuditRecord,
    WebComparisonRecord,
    WebExecutionMode,
)
from metriva.storage.repository import MetadataRepository
from metriva.storage.sqlite import SQLiteMetadataRepository

__all__ = [
    "JobLifecycleStatus",
    "MetadataRepository",
    "RegisteredAgentRecord",
    "RegisteredDatasetRecord",
    "RegisteredModelRecord",
    "SQLiteMetadataRepository",
    "WebAuditRecord",
    "WebComparisonRecord",
    "WebExecutionMode",
]
