"""Local-first audit history storage, indexing, filtering, and run comparison."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from metriva._version import __version__
from metriva.core.exceptions import ReportingError
from metriva.reporting.builder import ReportBuilder
from metriva.reporting.config import HistoryConfig, ReportConfig
from metriva.reporting.schemas import (
    REPORT_SCHEMA_VERSION,
    AuditHistoryComparison,
    AuditHistoryEntry,
    HistoricalMetricDelta,
    StructuredAuditReport,
    StructuredComparisonReport,
)
from metriva.reporting.serializers import (
    payload_to_dict,
    redact_sensitive_data,
    validate_safe_history_id,
    validate_safe_output_path,
)


def _parse_iso_dt(value: datetime | str | None, *, field_name: str) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ReportingError(
            f"Invalid ISO datetime for '{field_name}': {value!r}.",
            context={"field": field_name, "value": str(value)},
            cause=exc,
        ) from exc
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _atomic_write_text(target: Path, content: str) -> None:
    """Safely write UTF-8 text atomically within the target directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ReportingError(
            f"Failed to write local audit history file '{target}': {exc}",
            context={"path": str(target)},
            cause=exc,
        ) from exc


class LocalAuditHistoryStore:
    """Persistent local JSON audit history under `.metriva/history` (never transmitted remotely)."""

    def __init__(
        self,
        history_dir: str | Path | None = None,
        *,
        config: HistoryConfig | None = None,
        builder: ReportBuilder | None = None,
    ) -> None:
        cfg = config or HistoryConfig()
        raw_dir = history_dir if history_dir is not None else cfg.history_dir
        self.history_dir = validate_safe_output_path(raw_dir, field_name="history_dir").resolve()
        self.config = cfg.model_copy(update={"history_dir": self.history_dir})
        self.builder = builder or ReportBuilder()
        self.index_path = self.history_dir / "index.json"
        self.entries_dir = self.history_dir / "entries"

    def _read_index(self) -> tuple[list[AuditHistoryEntry], list[str]]:
        """Read valid entries from `index.json` while isolating corrupted records safely."""
        warnings: list[str] = []
        if not self.index_path.is_file():
            return [], warnings
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            warnings.append(
                f"History index '{self.index_path}' is corrupted ({exc}); "
                "scanning entry files cleanly."
            )
            return self._scan_entries_fallback(warnings), warnings

        raw_list = (
            raw.get("entries", [])
            if isinstance(raw, dict)
            else (raw if isinstance(raw, list) else [])
        )
        valid: list[AuditHistoryEntry] = []
        for idx, item in enumerate(raw_list):
            if not isinstance(item, dict):
                warnings.append(f"Skipped malformed history index row #{idx}.")
                continue
            try:
                valid.append(AuditHistoryEntry.model_validate(item))
            except Exception as exc:
                warnings.append(f"Skipped corrupted history entry #{idx}: {exc}")
        return valid, warnings

    def _scan_entries_fallback(self, warnings: list[str]) -> list[AuditHistoryEntry]:
        """Recover valid stored history payloads when `index.json` is damaged."""
        recovered: list[AuditHistoryEntry] = []
        if not self.entries_dir.is_dir():
            return recovered
        for json_file in sorted(self.entries_dir.glob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                built = self.builder.build(data)
                if isinstance(built, StructuredAuditReport):
                    ex = built.executive_summary
                    recovered.append(
                        AuditHistoryEntry(
                            history_id=json_file.stem,
                            audit_id=ex.audit_id,
                            recorded_at=built.metadata.generated_at,
                            audited_at=ex.audit_timestamp,
                            report_version=built.metadata.schema_version,
                            metriva_version=built.metadata.metriva_version,
                            report_kind="audit",
                            model_name=ex.model_name,
                            task_type=ex.task_type,
                            framework=ex.framework,
                            overall_health_score=ex.overall_health_score,
                            health_status=ex.health_status,
                            score_coverage=ex.score_coverage,
                            critical_findings_count=ex.critical_findings_count,
                            recommendation_count=ex.recommendation_count,
                            payload_file=f"entries/{json_file.name}",
                        )
                    )
            except Exception as exc:
                warnings.append(f"Skipped corrupted history payload '{json_file.name}': {exc}")
        return recovered

    def save(
        self,
        report_or_payload: Any,
        *,
        history_id: str | None = None,
        report_config: ReportConfig | None = None,
    ) -> AuditHistoryEntry:
        """Persist redacted report metadata and structured payload locally."""
        if not self.config.enabled:
            raise ReportingError("Local audit history is disabled by configuration.")

        cfg = report_config or ReportConfig(redact_sensitive_metadata=True)
        structured = self.builder.build(report_or_payload, config=cfg)

        hid = (
            validate_safe_history_id(history_id)
            if history_id is not None
            else f"hist_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
        )
        rel_file = f"entries/{hid}.json"
        payload_path = validate_safe_output_path(
            self.history_dir / rel_file,
            allowed_root=self.history_dir,
            field_name="history_payload_path",
        )

        # Strip raw sample arrays / secret tokens before storing to disk by default
        raw_dict = payload_to_dict(structured)
        if not self.config.include_dataset_samples:
            raw_dict = redact_sensitive_data(raw_dict, strip_dataset_rows=True)
        _atomic_write_text(payload_path, json.dumps(raw_dict, indent=2, allow_nan=False))

        now_ts = datetime.now(timezone.utc)
        if isinstance(structured, StructuredAuditReport):
            ex = structured.executive_summary
            perf_metrics = structured.performance.get("metrics") or {}
            first_metric = (
                next(iter(perf_metrics.keys()), None) if isinstance(perf_metrics, dict) else None
            )
            first_val = (
                float(perf_metrics[first_metric])
                if first_metric and isinstance(perf_metrics.get(first_metric), (int, float))
                else None
            )
            entry = AuditHistoryEntry(
                history_id=hid,
                audit_id=ex.audit_id,
                recorded_at=now_ts,
                audited_at=ex.audit_timestamp,
                report_version=REPORT_SCHEMA_VERSION,
                metriva_version=__version__,
                report_kind="audit",
                model_name=ex.model_name,
                task_type=ex.task_type,
                framework=ex.framework,
                overall_health_score=ex.overall_health_score,
                health_status=ex.health_status,
                score_coverage=ex.score_coverage,
                primary_metric=first_metric,
                primary_metric_value=first_val,
                critical_findings_count=ex.critical_findings_count,
                recommendation_count=ex.recommendation_count,
                payload_file=rel_file,
            )
        else:
            winner = str(structured.recommendation.get("overall_winner") or "comparison")
            entry = AuditHistoryEntry(
                history_id=hid,
                audit_id=structured.comparison_id,
                recorded_at=now_ts,
                audited_at=structured.compared_at,
                report_version=REPORT_SCHEMA_VERSION,
                metriva_version=__version__,
                report_kind="comparison",
                model_name=f"comparison:{winner}",
                task_type=structured.task_type,
                framework="multi_model",
                overall_health_score=None,
                health_status=str(structured.recommendation.get("status") or "comparison"),
                score_coverage=1.0,
                primary_metric=structured.primary_metric,
                primary_metric_value=None,
                critical_findings_count=0,
                recommendation_count=0,
                payload_file=rel_file,
            )

        entries, _warnings = self._read_index()
        filtered = [e for e in entries if e.history_id != entry.history_id]
        filtered.append(entry)
        filtered.sort(key=lambda e: e.recorded_at, reverse=True)
        filtered = filtered[: self.config.max_entries]

        index_doc = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "updated_at": now_ts.isoformat(),
            "entries": [item.model_dump(mode="json") for item in filtered],
        }
        _atomic_write_text(self.index_path, json.dumps(index_doc, indent=2, allow_nan=False))
        return entry

    def list_entries(
        self,
        *,
        model_name: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        report_kind: str | None = None,
        limit: int | None = None,
    ) -> tuple[list[AuditHistoryEntry], list[str]]:
        """List stored audit history entries with optional model/date filtering & warnings."""
        entries, warnings = self._read_index()
        since_dt = _parse_iso_dt(since, field_name="since")
        until_dt = _parse_iso_dt(until, field_name="until")
        model_needle = model_name.strip().lower() if model_name else None
        kind_needle = report_kind.strip().lower() if report_kind else None

        matched: list[AuditHistoryEntry] = []
        for entry in entries:
            if model_needle and model_needle not in entry.model_name.lower():
                continue
            if kind_needle and entry.report_kind != kind_needle:
                continue
            ref_ts = entry.audited_at or entry.recorded_at
            if since_dt is not None and ref_ts < since_dt:
                continue
            if until_dt is not None and ref_ts > until_dt:
                continue
            matched.append(entry)

        matched.sort(key=lambda e: e.recorded_at, reverse=True)
        if limit is not None and limit >= 0:
            matched = matched[:limit]
        return matched, warnings

    def load(
        self,
        history_id: str,
    ) -> tuple[AuditHistoryEntry, StructuredAuditReport | StructuredComparisonReport]:
        """Load and validate a previously saved historical report cleanly."""
        hid = validate_safe_history_id(history_id)
        entries, _warnings = self._read_index()
        matched = next((e for e in entries if e.history_id == hid), None)
        rel_file = matched.payload_file if matched is not None else f"entries/{hid}.json"
        target = validate_safe_output_path(
            self.history_dir / rel_file,
            allowed_root=self.history_dir,
            field_name="history_payload_path",
        )
        if not target.is_file():
            raise ReportingError(
                f"History report '{hid}' was not found in '{self.history_dir}'.",
                context={"history_id": hid, "path": str(target)},
            )
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ReportingError(
                f"Failed to read or parse historical report '{hid}': {exc}",
                context={"history_id": hid, "path": str(target)},
                cause=exc,
            ) from exc

        report = self.builder.build(raw)
        if matched is None:
            if isinstance(report, StructuredAuditReport):
                ex = report.executive_summary
                matched = AuditHistoryEntry(
                    history_id=hid,
                    audit_id=ex.audit_id,
                    recorded_at=report.metadata.generated_at,
                    audited_at=ex.audit_timestamp,
                    report_kind="audit",
                    model_name=ex.model_name,
                    task_type=ex.task_type,
                    framework=ex.framework,
                    overall_health_score=ex.overall_health_score,
                    health_status=ex.health_status,
                    score_coverage=ex.score_coverage,
                    payload_file=rel_file,
                )
            else:
                matched = AuditHistoryEntry(
                    history_id=hid,
                    audit_id=report.comparison_id,
                    recorded_at=report.metadata.generated_at,
                    audited_at=report.compared_at,
                    report_kind="comparison",
                    model_name="comparison",
                    task_type=report.task_type,
                    payload_file=rel_file,
                )
        return matched, report

    def compare(self, baseline_id: str, current_id: str) -> AuditHistoryComparison:
        """Compare two locally persisted historical audit reports where compatible."""
        entry_a, rep_a = self.load(baseline_id)
        entry_b, rep_b = self.load(current_id)

        if not isinstance(rep_a, StructuredAuditReport) or not isinstance(
            rep_b, StructuredAuditReport
        ):
            raise ReportingError(
                "Historical comparison requires two audit reports (not comparison reports).",
                context={"baseline_id": baseline_id, "current_id": current_id},
            )

        ex_a = rep_a.executive_summary
        ex_b = rep_b.executive_summary
        compatible = ex_a.task_type == ex_b.task_type
        notes: list[str] = []
        if not compatible:
            notes.append(
                f"Task types differ ({ex_a.task_type} vs {ex_b.task_type}); "
                "common metric deltas may be empty or non-comparable."
            )
        if ex_a.model_name != ex_b.model_name:
            notes.append(f"Comparing distinct models: '{ex_a.model_name}' vs '{ex_b.model_name}'.")

        health_delta: float | None = None
        if ex_a.overall_health_score is not None and ex_b.overall_health_score is not None:
            health_delta = round(ex_b.overall_health_score - ex_a.overall_health_score, 2)

        metrics_a = rep_a.performance.get("metrics") or {}
        metrics_b = rep_b.performance.get("metrics") or {}
        common_keys = sorted(set(metrics_a.keys()) & set(metrics_b.keys()))
        deltas: list[HistoricalMetricDelta] = []
        for k in common_keys:
            va = metrics_a.get(k)
            vb = metrics_b.get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                deltas.append(
                    HistoricalMetricDelta(
                        metric_name=k,
                        baseline_value=float(va),
                        current_value=float(vb),
                        delta=round(float(vb) - float(va), 6),
                    )
                )

        if not deltas:
            notes.append(
                "No shared numeric performance metrics found across the two historical runs."
            )

        return AuditHistoryComparison(
            baseline_history_id=entry_a.history_id,
            current_history_id=entry_b.history_id,
            model_names=(ex_a.model_name, ex_b.model_name),
            task_types=(ex_a.task_type, ex_b.task_type),
            compatible=compatible,
            health_score_delta=health_delta,
            metric_deltas=deltas,
            recommendation_count_delta=(ex_b.recommendation_count - ex_a.recommendation_count),
            critical_findings_delta=(ex_b.critical_findings_count - ex_a.critical_findings_count),
            notes=notes,
        )


__all__ = ["LocalAuditHistoryStore"]
