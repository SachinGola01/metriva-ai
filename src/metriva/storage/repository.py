"""Backend-agnostic persistence repository protocol for PostgreSQL portability."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from metriva.storage.models import (
    RegisteredAgentRecord,
    RegisteredDatasetRecord,
    RegisteredModelRecord,
    WebAuditRecord,
    WebComparisonRecord,
)


@runtime_checkable
class MetadataRepository(Protocol):
    """Storage abstraction enabling SQLite locally and future PostgreSQL backends."""

    # Models
    def save_model(self, record: RegisteredModelRecord) -> RegisteredModelRecord: ...
    def get_model(self, model_id: str) -> RegisteredModelRecord | None: ...
    def list_models(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[RegisteredModelRecord], int]: ...
    def delete_model(self, model_id: str) -> bool: ...

    # Datasets
    def save_dataset(self, record: RegisteredDatasetRecord) -> RegisteredDatasetRecord: ...
    def get_dataset(self, dataset_id: str) -> RegisteredDatasetRecord | None: ...
    def list_datasets(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[RegisteredDatasetRecord], int]: ...
    def delete_dataset(self, dataset_id: str) -> bool: ...

    # Audits
    def save_audit(self, record: WebAuditRecord) -> WebAuditRecord: ...
    def get_audit(self, audit_id: str) -> WebAuditRecord | None: ...
    def list_audits(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
        domain: str | None = None,
        model_id: str | None = None,
        search: str | None = None,
    ) -> tuple[list[WebAuditRecord], int]: ...
    def delete_audit(self, audit_id: str) -> bool: ...

    # Comparisons
    def save_comparison(self, record: WebComparisonRecord) -> WebComparisonRecord: ...
    def get_comparison(self, comparison_id: str) -> WebComparisonRecord | None: ...
    def list_comparisons(
        self, *, limit: int = 20, offset: int = 0
    ) -> tuple[list[WebComparisonRecord], int]: ...

    # Agents
    def save_agent(self, record: RegisteredAgentRecord) -> RegisteredAgentRecord: ...
    def get_agent(self, agent_id: str) -> RegisteredAgentRecord | None: ...
    def get_latest_agent(self) -> RegisteredAgentRecord | None: ...
    def list_agents(self) -> list[RegisteredAgentRecord]: ...

    # Maintenance
    def cleanup_retention(
        self,
        *,
        max_age_days: int | None = None,
        max_audits: int | None = None,
    ) -> int: ...


__all__ = ["MetadataRepository"]
