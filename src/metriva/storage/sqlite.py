"""Thread-safe SQLite metadata repository implementing MetadataRepository."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from metriva.core.exceptions import StorageError
from metriva.storage.models import (
    RegisteredAgentRecord,
    RegisteredDatasetRecord,
    RegisteredModelRecord,
    WebAuditRecord,
    WebComparisonRecord,
)


def _dumps_json(obj: Any) -> str:
    try:
        return json.dumps(obj, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise StorageError(f"Failed to serialize storage JSON payload: {exc}", cause=exc) from exc


class SQLiteMetadataRepository:
    """Local SQLite metadata persistence (zero raw weights/rows or plaintext tokens)."""

    def __init__(self, db_path: str | Path = ".metriva/metriva.db") -> None:
        raw_path = Path(db_path)
        if str(raw_path) != ":memory:":
            raw_path = raw_path.expanduser().resolve()
            raw_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = raw_path
        self._lock = Lock()
        self._conn = sqlite3.connect(
            ":memory:" if str(db_path) == ":memory:" else str(self.db_path),
            check_same_thread=False,
            timeout=15.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection idempotently."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS models (
                    model_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS datasets (
                    dataset_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audits (
                    audit_id TEXT PRIMARY KEY,
                    model_id TEXT,
                    model_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audits_created ON audits(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_audits_status ON audits(status);
                CREATE TABLE IF NOT EXISTS comparisons (
                    comparison_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    last_heartbeat_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------ Models
    def save_model(self, record: RegisteredModelRecord) -> RegisteredModelRecord:
        raw = _dumps_json(record.model_dump(mode="json"))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO models (model_id, name, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    name = excluded.name,
                    payload_json = excluded.payload_json
                """,
                (record.model_id, record.name, record.created_at.isoformat(), raw),
            )
            self._conn.commit()
        return record

    def get_model(self, model_id: str) -> RegisteredModelRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM models WHERE model_id = ?",
                (model_id,),
            ).fetchone()
        if row is None:
            return None
        return RegisteredModelRecord.model_validate_json(row["payload_json"])

    def list_models(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[RegisteredModelRecord], int]:
        with self._lock:
            total = int(self._conn.execute("SELECT COUNT(*) FROM models").fetchone()[0])
            rows = self._conn.execute(
                "SELECT payload_json FROM models ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [RegisteredModelRecord.model_validate_json(r["payload_json"]) for r in rows], total

    def delete_model(self, model_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM models WHERE model_id = ?", (model_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ---------------------------------------------------------------- Datasets
    def save_dataset(self, record: RegisteredDatasetRecord) -> RegisteredDatasetRecord:
        raw = _dumps_json(record.model_dump(mode="json"))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO datasets (dataset_id, name, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    name = excluded.name,
                    payload_json = excluded.payload_json
                """,
                (record.dataset_id, record.name, record.created_at.isoformat(), raw),
            )
            self._conn.commit()
        return record

    def get_dataset(self, dataset_id: str) -> RegisteredDatasetRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM datasets WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
        if row is None:
            return None
        return RegisteredDatasetRecord.model_validate_json(row["payload_json"])

    def list_datasets(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[RegisteredDatasetRecord], int]:
        with self._lock:
            total = int(self._conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0])
            rows = self._conn.execute(
                "SELECT payload_json FROM datasets ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [RegisteredDatasetRecord.model_validate_json(r["payload_json"]) for r in rows], total

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM datasets WHERE dataset_id = ?", (dataset_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------ Audits
    def save_audit(self, record: WebAuditRecord) -> WebAuditRecord:
        raw = _dumps_json(record.model_dump(mode="json"))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audits (
                    audit_id, model_id, model_name, status, domain, created_at, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(audit_id) DO UPDATE SET
                    status = excluded.status,
                    domain = excluded.domain,
                    payload_json = excluded.payload_json
                """,
                (
                    record.audit_id,
                    record.model_id,
                    record.model_name,
                    record.status.value,
                    record.domain,
                    record.created_at.isoformat(),
                    raw,
                ),
            )
            self._conn.commit()
        return record

    def get_audit(self, audit_id: str) -> WebAuditRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM audits WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
        if row is None:
            return None
        return WebAuditRecord.model_validate_json(row["payload_json"])

    def list_audits(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
        domain: str | None = None,
        model_id: str | None = None,
        search: str | None = None,
    ) -> tuple[list[WebAuditRecord], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status.strip().lower())
        if domain:
            clauses.append("domain = ?")
            params.append(domain.strip().lower())
        if model_id:
            clauses.append("model_id = ?")
            params.append(model_id)
        if search:
            clauses.append("(LOWER(model_name) LIKE ? OR LOWER(audit_id) LIKE ?)")
            term = f"%{search.strip().lower()}%"
            params.extend([term, term])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            total = int(
                self._conn.execute(f"SELECT COUNT(*) FROM audits {where_sql}", params).fetchone()[0]
            )
            rows = self._conn.execute(
                f"SELECT payload_json FROM audits {where_sql} "
                "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [WebAuditRecord.model_validate_json(r["payload_json"]) for r in rows], total

    def delete_audit(self, audit_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM audits WHERE audit_id = ?", (audit_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------- Comparisons
    def save_comparison(self, record: WebComparisonRecord) -> WebComparisonRecord:
        raw = _dumps_json(record.model_dump(mode="json"))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO comparisons (comparison_id, created_at, payload_json)
                VALUES (?, ?, ?)
                ON CONFLICT(comparison_id) DO UPDATE SET
                    payload_json = excluded.payload_json
                """,
                (record.comparison_id, record.created_at.isoformat(), raw),
            )
            self._conn.commit()
        return record

    def get_comparison(self, comparison_id: str) -> WebComparisonRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM comparisons WHERE comparison_id = ?",
                (comparison_id,),
            ).fetchone()
        if row is None:
            return None
        return WebComparisonRecord.model_validate_json(row["payload_json"])

    def list_comparisons(
        self, *, limit: int = 20, offset: int = 0
    ) -> tuple[list[WebComparisonRecord], int]:
        with self._lock:
            total = int(self._conn.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0])
            rows = self._conn.execute(
                "SELECT payload_json FROM comparisons ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [WebComparisonRecord.model_validate_json(r["payload_json"]) for r in rows], total

    # ------------------------------------------------------------------ Agents
    def save_agent(self, record: RegisteredAgentRecord) -> RegisteredAgentRecord:
        raw = _dumps_json(record.model_dump(mode="json"))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agents (agent_id, last_heartbeat_at, payload_json)
                VALUES (?, ?, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    last_heartbeat_at = excluded.last_heartbeat_at,
                    payload_json = excluded.payload_json
                """,
                (record.agent_id, record.last_heartbeat_at.isoformat(), raw),
            )
            self._conn.commit()
        return record

    def get_agent(self, agent_id: str) -> RegisteredAgentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM agents WHERE agent_id = ?",
                (agent_id,),
            ).fetchone()
        if row is None:
            return None
        return RegisteredAgentRecord.model_validate_json(row["payload_json"])

    def get_latest_agent(self) -> RegisteredAgentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM agents ORDER BY last_heartbeat_at DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return RegisteredAgentRecord.model_validate_json(row["payload_json"])

    def list_agents(self) -> list[RegisteredAgentRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM agents ORDER BY last_heartbeat_at DESC"
            ).fetchall()
        return [RegisteredAgentRecord.model_validate_json(r["payload_json"]) for r in rows]

    # ------------------------------------------------------------- Maintenance
    def cleanup_retention(
        self,
        *,
        max_age_days: int | None = None,
        max_audits: int | None = None,
    ) -> int:
        """Delete old terminal audit records strictly obeying retention bounds."""
        removed = 0
        terminal = ("completed", "completed_with_warnings", "failed", "cancelled")
        with self._lock:
            if max_age_days is not None and max_age_days >= 0:
                cutoff = (datetime.now(timezone.utc) - timedelta(days=max_age_days)).isoformat()
                cur = self._conn.execute(
                    "DELETE FROM audits WHERE status IN (?, ?, ?, ?) AND created_at < ?",
                    (*terminal, cutoff),
                )
                removed += int(cur.rowcount)
            if max_audits is not None and max_audits >= 0:
                rows = self._conn.execute(
                    "SELECT audit_id FROM audits WHERE status IN (?, ?, ?, ?) "
                    "ORDER BY created_at DESC",
                    terminal,
                ).fetchall()
                to_drop = [r["audit_id"] for r in rows[max_audits:]]
                if to_drop:
                    placeholders = ",".join("?" for _ in to_drop)
                    cur = self._conn.execute(
                        f"DELETE FROM audits WHERE audit_id IN ({placeholders})",
                        to_drop,
                    )
                    removed += int(cur.rowcount)
            self._conn.commit()
        return removed


__all__ = ["SQLiteMetadataRepository"]
