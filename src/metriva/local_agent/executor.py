"""Local Agent bounded background job executor calling MetrivaAI Core Engine."""

from __future__ import annotations

import hmac
import platform
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from metriva._version import __version__
from metriva.core.enums import ModelDomain
from metriva.core.exceptions import MetrivaError, SecurityError
from metriva.core.logging import get_logger, redact_sensitive_data, redact_sensitive_text
from metriva.deployment import DeploymentConfig
from metriva.local_agent.config import LocalAgentConfig
from metriva.local_agent.contracts import (
    AgentAuditSubmitRequest,
    AgentCompareSubmitRequest,
    AgentHealthResponse,
    AgentHeartbeatResponse,
    AgentJobResultResponse,
    AgentJobStatusResponse,
    AgentPairRequest,
    AgentPairResponse,
    AgentVersionResponse,
)
from metriva.reporting import ReportBuilder, export_report
from metriva.reporting.serializers import payload_to_dict
from metriva.sdk import AdversarialTestConfig, MetrivaClient, TestRegime, UniversalAuditConfig
from metriva.security import (
    EphemeralTokenManager,
    TokenRecord,
    generate_session_token,
    inspect_and_authorize_artifact,
    is_loopback_host,
    validate_scoped_path,
)
from metriva.storage import (
    JobLifecycleStatus,
    SQLiteMetadataRepository,
    WebAuditRecord,
    WebComparisonRecord,
    WebExecutionMode,
)

_LOGGER = get_logger("metriva.local_agent.executor")


class LocalAgentExecutor:
    """Authenticated local-first job orchestrator backed by Core Engine & SQLite."""

    def __init__(
        self,
        config: LocalAgentConfig | None = None,
        *,
        pairing_secret: str | None = None,
        repository: SQLiteMetadataRepository | None = None,
    ) -> None:
        self.config = config or LocalAgentConfig()
        self.agent_id = f"agent-{uuid4().hex[:12]}"
        self.pairing_secret = pairing_secret or generate_session_token(24)
        self.repo = repository or SQLiteMetadataRepository(self.config.storage_db_path)
        self.token_manager = EphemeralTokenManager(
            default_ttl_seconds=self.config.token_ttl_seconds
        )
        self._pool = ThreadPoolExecutor(
            max_workers=self.config.max_workers,
            thread_name_prefix="metriva-agent",
        )
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_jobs: set[str] = set()
        self._logs: deque[dict[str, Any]] = deque(maxlen=250)
        self._closed = False
        self._record_log("info", "Local Agent initialized", {"agent_id": self.agent_id})

    def _record_log(self, level: str, message: str, context: dict[str, Any] | None = None) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level.upper(),
            "message": redact_sensitive_text(message),
            "context": redact_sensitive_data(context or {}),
        }
        with self._lock:
            self._logs.append(entry)

    def get_logs(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent redacted local agent execution log records."""
        with self._lock:
            items = list(self._logs)
        return items[-max(1, limit) :]

    def pair(self, req: AgentPairRequest) -> AgentPairResponse:
        """Verify pairing secret in constant time and issue an ephemeral bearer token."""
        if not hmac.compare_digest(req.pairing_secret, self.pairing_secret):
            self._record_log("warning", "Rejected invalid pairing secret attempt")
            raise SecurityError(
                "Invalid Local Agent pairing secret.",
                context={"client_name": req.client_name},
            )
        token, rec = self.token_manager.issue(
            agent_id=self.agent_id,
            ttl_seconds=req.ttl_seconds,
            scopes=["agent:execute", "agent:read"],
        )
        self._record_log(
            "info",
            "Issued short-lived Local Agent session token",
            {"client_name": req.client_name, "token_id": rec.token_id},
        )
        return AgentPairResponse(
            agent_id=self.agent_id,
            agent_name=self.config.agent_name,
            token_id=rec.token_id,
            access_token=token,
            expires_at=rec.expires_at,
            approved_directories=[str(p) for p in self.config.approved_directories],
        )

    def authenticate_header(self, authorization: str | None) -> TokenRecord:
        """Validate `Authorization: Bearer <token>` HTTP header."""
        if not authorization:
            raise SecurityError("Missing Authorization header.")
        parts = authorization.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise SecurityError("Authorization header must use Bearer scheme.")
        return self.token_manager.authenticate(parts[1])

    def revoke_tokens(self) -> int:
        """Revoke all active session bearer tokens issued for this Local Agent."""
        revoked = self.token_manager.revoke_all(agent_id=self.agent_id)
        self._record_log(
            "warning",
            "Revoked active Local Agent session tokens",
            {"agent_id": self.agent_id, "revoked_count": revoked},
        )
        return revoked

    def health(self) -> AgentHealthResponse:
        """Return safe health telemetry without exposing secrets or paths."""
        with self._lock:
            active_n = len(self._active_jobs)
        return AgentHealthResponse(
            agent_id=self.agent_id,
            agent_name=self.config.agent_name,
            version=__version__,
            bind_host=self.config.host,
            port=self.config.port,
            local_only=is_loopback_host(self.config.host),
            telemetry_enabled=self.config.telemetry_enabled,
            approved_directory_count=len(self.config.approved_directories),
            active_jobs=active_n,
        )

    def version(self) -> AgentVersionResponse:
        """Return version and platform information."""
        return AgentVersionResponse(
            agent_version=__version__,
            metriva_version=__version__,
            python_version=sys.version.split()[0],
            platform=f"{platform.system()} {platform.release()}",
        )

    def heartbeat(self) -> AgentHeartbeatResponse:
        """Return live heartbeat state."""
        with self._lock:
            active_n = len(self._active_jobs)
        return AgentHeartbeatResponse(
            agent_id=self.agent_id,
            active_jobs=active_n,
            heartbeat_at=datetime.now(timezone.utc),
        )

    def inspect_local_model(self, model_path: str) -> dict[str, Any]:
        """Validate path scope and inspect artifact metadata without deserializing weights."""
        scoped = validate_scoped_path(
            model_path,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=True,
            field_name="model_path",
        )
        max_bytes = self.config.max_model_size_mb * 1024 * 1024
        inspection = inspect_and_authorize_artifact(
            scoped,
            # Inspection never deserializes; surfaces requires_trust_opt_in safely.
            trust_model=True,
            max_size_bytes=max_bytes,
        )
        data: dict[str, Any] = dict(payload_to_dict(inspection))
        data["resolved_path"] = str(scoped)
        return data

    def inspect_local_dataset(
        self,
        *,
        dataset_path: str,
        domain: str = "tabular",
        target_column: str | None = None,
        text_column: str | None = None,
        timestamp_column: str | None = None,
    ) -> dict[str, Any]:
        """Validate path scope and profile dataset structure safely without executing code."""
        from metriva.cli.loaders import load_domain_dataset, load_tabular_dataset

        scoped = validate_scoped_path(
            dataset_path,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=None if domain == "vision" else True,
            field_name="dataset_path",
        )
        size_bytes = scoped.stat().st_size if scoped.is_file() else 0
        if domain == "tabular":
            loaded = load_tabular_dataset(scoped, target_column=target_column, allow_empty=True)
            return {
                "resolved_path": str(scoped),
                "domain": domain,
                "dataset_format": scoped.suffix.lstrip(".").lower() or "csv",
                "size_bytes": size_bytes,
                "row_count": loaded.row_count,
                "feature_count": len(loaded.feature_names),
                "feature_names": list(loaded.feature_names),
                "warnings": list(loaded.warnings),
            }
        dom_loaded = load_domain_dataset(
            scoped,
            domain=domain,
            target_column=target_column,
            text_column=text_column,
            timestamp_column=timestamp_column,
            allow_empty=True,
        )
        return {
            "resolved_path": str(scoped),
            "domain": dom_loaded.domain.value,
            "dataset_format": (
                "image_dir" if scoped.is_dir() else (scoped.suffix.lstrip(".").lower() or "json")
            ),
            "size_bytes": size_bytes,
            "row_count": dom_loaded.row_count,
            "feature_count": len(dom_loaded.feature_names),
            "feature_names": list(dom_loaded.feature_names),
            "timestamp_column": dom_loaded.timestamp_column,
            "warnings": list(dom_loaded.warnings),
        }

    def submit_audit(self, req: AgentAuditSubmitRequest) -> AgentJobStatusResponse:
        """Validate request security preconditions and enqueue bounded local audit."""
        audit_id = req.audit_id or str(uuid4())
        model_path = validate_scoped_path(
            req.model_path,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=True,
            field_name="model_path",
        )
        dataset_path = validate_scoped_path(
            req.dataset_path,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=None if req.domain == "vision" else True,
            field_name="dataset_path",
        )
        cur_path: Path | None = None
        if req.current_dataset_path:
            cur_path = validate_scoped_path(
                req.current_dataset_path,
                approved_roots=self.config.approved_directories,
                must_exist=True,
                expect_file=None if req.domain == "vision" else True,
                field_name="current_dataset_path",
            )
        inspect_and_authorize_artifact(
            model_path,
            trust_model=req.trust_model or self.config.trust_pickle_default,
            max_size_bytes=self.config.max_model_size_mb * 1024 * 1024,
        )

        record = WebAuditRecord(
            audit_id=audit_id,
            model_name=req.model_name or model_path.stem,
            dataset_name=req.dataset_name or dataset_path.name,
            execution_mode=WebExecutionMode.LOCAL_FIRST,
            status=JobLifecycleStatus.QUEUED,
            progress_pct=0.0,
            current_stage="queued",
            domain=req.domain,
            task_type=req.task_type,
            config=req.model_dump(mode="json"),
            agent_id=self.agent_id,
        )
        self.repo.save_audit(record)
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[audit_id] = cancel_ev
            self._active_jobs.add(audit_id)

        self._record_log(
            "info",
            "Queued local audit job",
            {"audit_id": audit_id, "domain": req.domain},
        )
        self._pool.submit(
            self._run_audit_job,
            audit_id,
            req,
            model_path,
            dataset_path,
            cur_path,
            cancel_ev,
        )
        return AgentJobStatusResponse(
            audit_id=audit_id,
            status=record.status,
            progress_pct=0.0,
            current_stage="queued",
        )

    def _update_audit_progress(
        self,
        audit_id: str,
        *,
        status: JobLifecycleStatus,
        progress_pct: float,
        stage: str,
        started_at: datetime | None = None,
    ) -> None:
        rec = self.repo.get_audit(audit_id)
        if rec is None:
            return
        updates: dict[str, Any] = {
            "status": status,
            "progress_pct": progress_pct,
            "current_stage": stage,
        }
        if started_at is not None and rec.started_at is None:
            updates["started_at"] = started_at
        self.repo.save_audit(rec.model_copy(update=updates))

    def _run_audit_job(
        self,
        audit_id: str,
        req: AgentAuditSubmitRequest,
        model_path: Path,
        dataset_path: Path,
        cur_path: Path | None,
        cancel_ev: threading.Event,
    ) -> None:
        started_at = datetime.now(timezone.utc)
        try:
            from metriva.cli.loaders import (
                load_domain_dataset,
                load_model_for_cli,
                load_tabular_dataset,
            )

            if cancel_ev.is_set():
                raise InterruptedError("Cancelled before execution.")

            self._update_audit_progress(
                audit_id,
                status=JobLifecycleStatus.RUNNING,
                progress_pct=15.0,
                stage="loading_model_and_data",
                started_at=started_at,
            )
            trust = req.trust_model or self.config.trust_pickle_default
            adapter = load_model_for_cli(model_path, trust_model=trust)

            if req.domain == ModelDomain.TABULAR.value:
                loaded = load_tabular_dataset(
                    dataset_path, target_column=req.target_column, seed=req.seed
                )
                cur_loaded = (
                    load_tabular_dataset(cur_path, target_column=req.target_column, seed=req.seed)
                    if cur_path is not None
                    else None
                )
                X_in: Any = loaded.X
                y_in: Any = loaded.y
                X_cur: Any = cur_loaded.X if cur_loaded is not None else None
                y_cur: Any = cur_loaded.y if cur_loaded is not None else None
                feat_names: tuple[str, ...] | None = loaded.feature_names
                ts_col: str | None = None
                ts_vals: tuple[Any, ...] | None = None
                cur_ts_vals: tuple[Any, ...] | None = None
            else:
                dom_loaded = load_domain_dataset(
                    dataset_path,
                    domain=req.domain,
                    task_type=req.task_type,
                    target_column=req.target_column,
                    text_column=req.text_column,
                    timestamp_column=req.timestamp_column,
                    seed=req.seed,
                )
                cur_dom = (
                    load_domain_dataset(
                        cur_path,
                        domain=req.domain,
                        task_type=req.task_type,
                        target_column=req.target_column,
                        text_column=req.text_column,
                        timestamp_column=req.timestamp_column,
                        seed=req.seed,
                    )
                    if cur_path is not None
                    else None
                )
                X_in = dom_loaded.X
                y_in = dom_loaded.y
                X_cur = cur_dom.X if cur_dom is not None else None
                y_cur = cur_dom.y if cur_dom is not None else None
                feat_names = dom_loaded.feature_names or None
                ts_col = dom_loaded.timestamp_column
                ts_vals = dom_loaded.timestamps
                cur_ts_vals = cur_dom.timestamps if cur_dom is not None else None

            if cancel_ev.is_set():
                raise InterruptedError("Cancelled after dataset loading.")

            self._update_audit_progress(
                audit_id,
                status=JobLifecycleStatus.RUNNING,
                progress_pct=45.0,
                stage="executing_core_engine",
            )

            u_cfg = UniversalAuditConfig()
            if req.domain == ModelDomain.TIME_SERIES.value and req.forecast_horizon is not None:
                u_cfg = u_cfg.model_copy(
                    update={
                        "time_series": u_cfg.time_series.model_copy(
                            update={"forecast_horizon": req.forecast_horizon}
                        )
                    }
                )
            adv_cfg = (
                AdversarialTestConfig(
                    enabled=True,
                    regime=TestRegime.ADVERSARIAL_ROBUSTNESS,
                    domain=ModelDomain(req.domain),
                    epsilon=req.adversarial_epsilon,
                    random_seed=req.seed,
                )
                if req.include_adversarial
                else None
            )

            with MetrivaClient(overrides={"evaluation": {"random_seed": req.seed}}) as client:
                report = client.audit_model(
                    adapter,
                    X_in,
                    y=y_in,
                    X_reference=X_in if X_cur is not None else None,
                    y_reference=y_in if X_cur is not None else None,
                    X_current=X_cur,
                    y_current=y_cur,
                    domain=req.domain,
                    task_type=req.task_type,
                    primary_metric=req.primary_metric,
                    additional_metrics=req.additional_metrics or None,
                    feature_names=feat_names,
                    timestamp_column=ts_col,
                    timestamps=ts_vals,
                    test_timestamps=cur_ts_vals,
                    include_data_quality=req.include_data_quality,
                    include_evaluation=req.include_evaluation,
                    include_robustness=req.include_robustness,
                    include_perturbation=req.include_perturbation,
                    include_drift=req.include_drift,
                    include_explainability=req.include_explainability,
                    include_adversarial=req.include_adversarial,
                    include_advisor=req.include_advisor,
                    include_health=req.include_health,
                    universal_config=u_cfg,
                    adversarial_config=adv_cfg,
                )

                if cancel_ev.is_set():
                    raise InterruptedError("Cancelled after model audit.")

                if req.include_deployment and req.domain == ModelDomain.TABULAR.value:
                    self._update_audit_progress(
                        audit_id,
                        status=JobLifecycleStatus.RUNNING,
                        progress_pct=70.0,
                        stage="assessing_deployment",
                    )
                    dep = client.assess_deployment(
                        adapter,
                        X_in,
                        config=DeploymentConfig(),
                        artifact_path=model_path,
                        model_name=req.model_name or model_path.stem,
                    )
                    report = report.model_copy(update={"deployment_assessment": dep})

            if cancel_ev.is_set():
                raise InterruptedError("Cancelled before report generation.")

            self._update_audit_progress(
                audit_id,
                status=JobLifecycleStatus.RUNNING,
                progress_pct=85.0,
                stage="building_structured_report",
            )
            structured = ReportBuilder().build_audit_report(report)
            structured_dict = payload_to_dict(structured)

            out_dir = self.config.report_output_dir.expanduser().resolve() / audit_id
            out_dir.mkdir(parents=True, exist_ok=True)
            export_report(
                structured,
                output_format="json",
                output_path=out_dir / "audit.json",
                overwrite=True,
                structured_json=True,
            )
            export_report(
                structured,
                output_format="html",
                output_path=out_dir / "dashboard.html",
                overwrite=True,
            )

            has_warnings = bool(report.warnings)
            final_status = (
                JobLifecycleStatus.COMPLETED_WITH_WARNINGS
                if has_warnings
                else JobLifecycleStatus.COMPLETED
            )
            health_score = report.health.overall_score if report.health is not None else None
            existing = self.repo.get_audit(audit_id)
            if existing is not None:
                self.repo.save_audit(
                    existing.model_copy(
                        update={
                            "status": final_status,
                            "progress_pct": 100.0,
                            "current_stage": "completed",
                            "task_type": (
                                report.evaluation_config.task_type.value
                                if report.evaluation_config is not None
                                else req.task_type
                            ),
                            "health_score": health_score,
                            "summary": {
                                "scores": report.scores,
                                "warnings_count": len(report.warnings),
                                "findings_count": len(report.findings),
                                "domain": req.domain,
                            },
                            "report_payload": structured_dict,
                            "report_dir": str(out_dir),
                            "completed_at": datetime.now(timezone.utc),
                        }
                    )
                )
            self._record_log(
                "info",
                "Local audit job completed",
                {"audit_id": audit_id, "status": final_status.value},
            )
        except InterruptedError as exc:
            existing = self.repo.get_audit(audit_id)
            if existing is not None:
                self.repo.save_audit(
                    existing.model_copy(
                        update={
                            "status": JobLifecycleStatus.CANCELLED,
                            "current_stage": "cancelled",
                            "error_message": str(exc),
                            "completed_at": datetime.now(timezone.utc),
                        }
                    )
                )
            self._record_log("warning", "Local audit job cancelled", {"audit_id": audit_id})
        except (MetrivaError, Exception) as exc:
            safe_err = redact_sensitive_text(str(exc))
            _LOGGER.error("Local Agent audit job failed: %s", safe_err)
            existing = self.repo.get_audit(audit_id)
            if existing is not None:
                self.repo.save_audit(
                    existing.model_copy(
                        update={
                            "status": JobLifecycleStatus.FAILED,
                            "current_stage": "failed",
                            "error_message": safe_err,
                            "completed_at": datetime.now(timezone.utc),
                        }
                    )
                )
            self._record_log(
                "error",
                "Local audit job failed",
                {"audit_id": audit_id, "error": safe_err},
            )
        finally:
            with self._lock:
                self._active_jobs.discard(audit_id)
                self._cancel_events.pop(audit_id, None)

    def get_job_status(self, audit_id: str) -> AgentJobStatusResponse | None:
        """Return live status & progress for a local agent audit job."""
        rec = self.repo.get_audit(audit_id)
        if rec is None:
            return None
        return AgentJobStatusResponse(
            audit_id=rec.audit_id,
            status=rec.status,
            progress_pct=rec.progress_pct,
            current_stage=rec.current_stage,
            execution_mode=rec.execution_mode,
            error_message=rec.error_message,
            started_at=rec.started_at,
            completed_at=rec.completed_at,
        )

    def get_job_result(self, audit_id: str) -> AgentJobResultResponse | None:
        """Return completed structured report & metadata for an audit job."""
        rec = self.repo.get_audit(audit_id)
        if rec is None:
            return None
        return AgentJobResultResponse(
            audit_id=rec.audit_id,
            status=rec.status,
            execution_mode=rec.execution_mode,
            health_score=rec.health_score,
            summary=rec.summary,
            structured_report=rec.report_payload,
            report_dir=rec.report_dir,
            error_message=rec.error_message,
        )

    def cancel_job(self, audit_id: str) -> AgentJobStatusResponse | None:
        """Cooperatively signal cancellation for an active or queued audit job."""
        rec = self.repo.get_audit(audit_id)
        if rec is None:
            return None
        with self._lock:
            ev = self._cancel_events.get(audit_id)
            if ev is not None:
                ev.set()
        if rec.status in {JobLifecycleStatus.QUEUED, JobLifecycleStatus.RUNNING}:
            updated = rec.model_copy(
                update={
                    "status": JobLifecycleStatus.CANCELLED,
                    "current_stage": "cancelled",
                    "error_message": "Cancellation requested by user.",
                    "completed_at": datetime.now(timezone.utc),
                }
            )
            self.repo.save_audit(updated)
            self._record_log("warning", "Audit cancellation recorded", {"audit_id": audit_id})
            rec = updated
        return AgentJobStatusResponse(
            audit_id=rec.audit_id,
            status=rec.status,
            progress_pct=rec.progress_pct,
            current_stage=rec.current_stage,
            execution_mode=rec.execution_mode,
            error_message=rec.error_message,
            started_at=rec.started_at,
            completed_at=rec.completed_at,
        )

    def submit_comparison(self, req: AgentCompareSubmitRequest) -> WebComparisonRecord:
        """Execute a synchronous or background multi-model comparison inside approved paths."""
        comp_id = req.comparison_id or str(uuid4())
        resolved_models: list[tuple[str, Path]] = []
        for idx, raw_p in enumerate(req.model_paths):
            mp = validate_scoped_path(
                raw_p,
                approved_roots=self.config.approved_directories,
                must_exist=True,
                expect_file=True,
                field_name=f"model_paths[{idx}]",
            )
            inspect_and_authorize_artifact(
                mp,
                trust_model=req.trust_model or self.config.trust_pickle_default,
                max_size_bytes=self.config.max_model_size_mb * 1024 * 1024,
            )
            label = (
                req.model_names[idx]
                if req.model_names and idx < len(req.model_names)
                else mp.stem
            )
            resolved_models.append((label, mp))

        from metriva.cli.loaders import load_model_for_cli, load_tabular_dataset

        ds_path = validate_scoped_path(
            req.dataset_path,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=True,
            field_name="dataset_path",
        )
        loaded = load_tabular_dataset(ds_path, target_column=req.target_column, seed=req.seed)
        trust = req.trust_model or self.config.trust_pickle_default
        models_dict = {
            name: load_model_for_cli(path, trust_model=trust) for name, path in resolved_models
        }
        with MetrivaClient(overrides={"evaluation": {"random_seed": req.seed}}) as client:
            comp_res = client.compare_models(
                models_dict,
                loaded.X,
                loaded.y,
                task_type=req.task_type,
                primary_metric=req.primary_metric,
            )
        structured = ReportBuilder().build_comparison_report(comp_res)
        structured_dict = payload_to_dict(structured)
        rec = WebComparisonRecord(
            comparison_id=comp_id,
            model_ids=[name for name, _ in resolved_models],
            execution_mode=WebExecutionMode.LOCAL_FIRST,
            status=JobLifecycleStatus.COMPLETED,
            winner_name=comp_res.recommendation.overall_winner,
            summary={
                "status": comp_res.recommendation.status,
                "winner": comp_res.recommendation.overall_winner,
                "primary_metric": comp_res.primary_metric,
            },
            payload=structured_dict,
            completed_at=datetime.now(timezone.utc),
        )
        self.repo.save_comparison(rec)
        return rec

    def shutdown(self) -> None:
        """Stop executor threads and close local state store cleanly."""
        if not self._closed:
            self._pool.shutdown(wait=True, cancel_futures=False)
            self.repo.close()
            self._closed = True


__all__ = ["LocalAgentExecutor"]
