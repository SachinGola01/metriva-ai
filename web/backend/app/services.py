"""Application services coordinating Web API, Local Agent, Storage, and Core Engine."""

from __future__ import annotations

import importlib
import platform
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from metriva._version import __version__
from metriva.cli.loaders import load_domain_dataset, load_model_for_cli, load_tabular_dataset
from metriva.core.enums import ModelDomain
from metriva.core.exceptions import (
    ConfigurationError,
    MetrivaError,
    SecurityError,
    ValidationError,
)
from metriva.core.logging import get_logger, redact_sensitive_text
from metriva.local_agent import (
    AgentAuditSubmitRequest,
    AgentCompareSubmitRequest,
    AgentPairRequest,
    LocalAgentExecutor,
)
from metriva.local_agent.contracts import (
    AgentPrepareApplyRequest,
    AgentPrepareInspectRequest,
)
from metriva.local_agent.executor import (
    execute_audited_run,
    load_tabular_dataset_for_mode,
    resolve_effective_audit_target,
    suggest_optional_target_column,
)
from metriva.preparation import (
    DataPreparationEngine,
    ErrorRecoveryTranslator,
    PreparationConfig,
    PreparationMode,
    load_tabular_file_raw,
)
from metriva.reporting import ReportBuilder, export_report
from metriva.reporting.serializers import payload_to_dict
from metriva.sdk import AdversarialTestConfig, MetrivaClient, TestRegime, UniversalAuditConfig
from metriva.security import (
    generate_session_token,
    hash_token,
    inspect_and_authorize_artifact,
    validate_scoped_path,
    validate_upload_filename,
    validate_upload_size,
)
from metriva.security.paths import ALLOWED_DATASET_EXTENSIONS, ALLOWED_MODEL_EXTENSIONS
from metriva.storage import (
    JobLifecycleStatus,
    MetadataRepository,
    RegisteredAgentRecord,
    RegisteredDatasetRecord,
    RegisteredModelRecord,
    SQLiteMetadataRepository,
    WebAuditRecord,
    WebComparisonRecord,
    WebExecutionMode,
)
from web.backend.app.config import BackendSettings
from web.backend.app.schemas import (
    AgentStatusResponse,
    AgentUploadSessionResponse,
    AuditStatusResponse,
    CreateAuditRequest,
    CreateComparisonRequest,
    CreateDatasetRequest,
    CreateModelRequest,
    DashboardOverviewResponse,
    HeartbeatAgentRequest,
    PrepareApplyRequest,
    PrepareInspectRequest,
    RegisterAgentRequest,
)

_LOGGER = get_logger("metriva.web.services")


class WebPlatformService:
    """Stateless-HTTP service layer delegating ML work cleanly to Local Agent & Core Engine."""

    def __init__(
        self,
        settings: BackendSettings | None = None,
        *,
        repository: MetadataRepository | None = None,
        local_agent_executor: LocalAgentExecutor | None = None,
    ) -> None:
        self.settings = settings or BackendSettings()
        self.repo: MetadataRepository = repository or SQLiteMetadataRepository(
            self.settings.db_path
        )
        # Optional in-process LocalAgentExecutor reference for embedded/test pairing,
        # OR external agent tokens held strictly in memory (never DB plaintext).
        self._local_agent_exec = local_agent_executor
        self._agent_bearer_tokens: dict[str, str] = {}
        self._server_pool = ThreadPoolExecutor(
            max_workers=self.settings.max_server_workers,
            thread_name_prefix="metriva-web-server",
        )
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._closed = False

    def shutdown(self) -> None:
        """Cleanly terminate background workers and close SQLite connection idempotently."""
        if self._closed:
            return
        self._server_pool.shutdown(wait=True, cancel_futures=False)
        close_fn = getattr(self.repo, "close", None)
        if callable(close_fn):
            close_fn()
        self._closed = True

    # -------------------------------------------------------------- Health/Meta
    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "version": __version__,
            "execution_mode_default": self.settings.default_execution_mode.value,
            "server_execution_enabled": self.settings.allow_server_execution,
            "telemetry_enabled": self.settings.telemetry_enabled,
            "agent_connected": self.agent_status().connected,
        }

    def version_payload(self) -> dict[str, Any]:
        return {
            "api_version": self.settings.api_version,
            "metriva_version": __version__,
            "python_version": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.release()}",
        }

    def settings_payload(self) -> dict[str, Any]:
        return {
            "default_execution_mode": self.settings.default_execution_mode.value,
            "allow_server_execution": self.settings.allow_server_execution,
            "max_upload_size_mb": self.settings.max_upload_size_mb,
            "storage_backend": "sqlite",
            "db_path": str(self.settings.db_path),
            "retention_max_age_days": self.settings.retention_max_age_days,
            "retention_max_audits": self.settings.retention_max_audits,
            "telemetry_enabled": self.settings.telemetry_enabled,
            "version": __version__,
            "agent": self.agent_status().model_dump(mode="json"),
        }

    # ------------------------------------------------------------ Local Agent
    def register_agent(self, req: RegisterAgentRequest) -> RegisteredAgentRecord:
        """Pair or register a Local Agent, storing ONLY SHA-256 token hash in DB."""
        base_url = req.base_url or f"http://{req.host}:{req.port}"
        resolved_agent_id = req.agent_id
        raw_token = req.bearer_token
        roots = list(req.approved_roots)
        agent_name = req.name
        agent_version = req.agent_version

        if self._local_agent_exec is not None and req.pairing_secret is not None:
            paired = self._local_agent_exec.pair(
                AgentPairRequest(
                    client_name="metriva-web-backend", pairing_secret=req.pairing_secret
                )
            )
            resolved_agent_id = paired.agent_id
            agent_name = paired.agent_name
            raw_token = paired.access_token
            roots = paired.approved_directories
        elif req.pairing_secret is not None and raw_token is None:
            httpx = importlib.import_module("httpx")
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    f"{base_url.rstrip('/')}/pair",
                    json={
                        "client_name": "metriva-web-backend",
                        "pairing_secret": req.pairing_secret,
                    },
                )
                if resp.status_code >= 400:
                    raise SecurityError(
                        f"Local Agent pairing failed ({resp.status_code}): "
                        f"{redact_sensitive_text(resp.text)}"
                    )
                pdata = resp.json()
                resolved_agent_id = pdata["agent_id"]
                agent_name = pdata["agent_name"]
                raw_token = pdata["access_token"]
                roots = pdata.get("approved_directories", roots)

        if not raw_token:
            raw_token = generate_session_token()
        aid = resolved_agent_id or f"agent-{uuid4().hex[:12]}"
        token_hash = hash_token(raw_token)
        with self._lock:
            self._agent_bearer_tokens[aid] = raw_token

        rec = RegisteredAgentRecord(
            agent_id=aid,
            name=agent_name,
            host=req.host,
            port=req.port,
            base_url=base_url,
            token_hash=token_hash,
            approved_roots=roots,
            status="online",
            agent_version=agent_version,
            platform=req.platform,
        )
        return self.repo.save_agent(rec)

    def heartbeat_agent(self, req: HeartbeatAgentRequest) -> RegisteredAgentRecord:
        existing = self.repo.get_agent(req.agent_id)
        if existing is None:
            raise ValidationError(f"Agent '{req.agent_id}' is not registered.")
        updated = existing.model_copy(
            update={
                "status": req.status,
                "last_heartbeat_at": datetime.now(timezone.utc),
            }
        )
        return self.repo.save_agent(updated)

    def agent_status(self) -> AgentStatusResponse:
        latest = self.repo.get_latest_agent()
        if latest is None:
            if self._local_agent_exec is not None:
                h = self._local_agent_exec.health()
                return AgentStatusResponse(
                    connected=True,
                    agent_id=h.agent_id,
                    name=h.agent_name,
                    base_url=f"http://{h.bind_host}:{h.port}",
                    status="online",
                    approved_roots=[
                        str(p) for p in self._local_agent_exec.config.approved_directories
                    ],
                    agent_version=h.version,
                    platform=f"{platform.system()} {platform.release()}",
                    last_heartbeat_at=datetime.now(timezone.utc),
                    execution_mode_default=self.settings.default_execution_mode,
                    server_execution_enabled=self.settings.allow_server_execution,
                )
            return AgentStatusResponse(
                connected=False,
                status="disconnected",
                execution_mode_default=self.settings.default_execution_mode,
                server_execution_enabled=self.settings.allow_server_execution,
            )
        return AgentStatusResponse(
            connected=latest.status == "online",
            agent_id=latest.agent_id,
            name=latest.name,
            base_url=latest.base_url,
            status=latest.status,
            approved_roots=latest.approved_roots,
            agent_version=latest.agent_version,
            platform=latest.platform,
            last_heartbeat_at=latest.last_heartbeat_at,
            execution_mode_default=self.settings.default_execution_mode,
            server_execution_enabled=self.settings.allow_server_execution,
        )

    def get_agent_upload_session(self) -> AgentUploadSessionResponse:
        """Return localhost upload URL + ephemeral bearer token without persisting credentials."""
        if self._local_agent_exec is not None:
            h = self._local_agent_exec.health()
            latest = self.repo.get_latest_agent()
            token = self._agent_bearer_tokens.get(latest.agent_id) if latest is not None else None
            if not token:
                token, _ = self._local_agent_exec.token_manager.issue(
                    agent_id=self._local_agent_exec.agent_id,
                    ttl_seconds=300,
                    scopes=["agent:execute", "agent:read"],
                )
            return AgentUploadSessionResponse(
                agent_id=h.agent_id,
                base_url=f"http://{h.bind_host}:{h.port}",
                access_token=token,
                max_model_size_mb=self._local_agent_exec.config.max_model_size_mb,
                max_dataset_size_mb=self._local_agent_exec.config.max_dataset_size_mb,
                approved_roots=[str(p) for p in self._local_agent_exec.config.approved_directories],
            )

        agent = self.repo.get_latest_agent()
        if agent is None or agent.status != "online":
            raise SecurityError(
                "No Local Agent is connected. Start `metriva agent start` and pair it in "
                "Settings before uploading local models or datasets."
            )
        token = self._agent_bearer_tokens.get(agent.agent_id)
        if not token:
            raise SecurityError(
                "Local Agent session token is unavailable; re-pair the Local Agent in Settings."
            )
        return AgentUploadSessionResponse(
            agent_id=agent.agent_id,
            base_url=agent.base_url,
            access_token=token,
            max_model_size_mb=500,
            max_dataset_size_mb=100,
            approved_roots=list(agent.approved_roots),
        )

    # ----------------------------------------------------------- Models CRUD
    def _ensure_server_mode_enabled(self) -> None:
        if not self.settings.allow_server_execution:
            raise SecurityError(
                "Server execution mode is disabled. Local-First execution via the Local Agent "
                "is active by default; set `allow_server_execution=True` explicitly to allow "
                "server-side artifact uploads or execution."
            )

    def register_model(self, req: CreateModelRequest) -> RegisteredModelRecord:
        if req.execution_mode == WebExecutionMode.SERVER:
            self._ensure_server_mode_enabled()

        if not req.local_path:
            raise ValidationError("`local_path` is required to register a model artifact.")

        inspected: dict[str, Any] | None = None
        if req.execution_mode == WebExecutionMode.LOCAL_FIRST:
            if self._local_agent_exec is not None:
                inspected = self._local_agent_exec.inspect_local_model(req.local_path)
            else:
                agent = self.repo.get_latest_agent()
                if agent is not None and agent.approved_roots:
                    scoped = validate_scoped_path(
                        req.local_path,
                        approved_roots=agent.approved_roots,
                        must_exist=True,
                        expect_file=True,
                        field_name="local_path",
                    )
                    res_insp = inspect_and_authorize_artifact(
                        scoped,
                        trust_model=True,
                        max_size_bytes=self.settings.max_upload_size_mb * 1024 * 1024,
                    )
                    inspected = payload_to_dict(res_insp)
                    inspected["resolved_path"] = str(scoped)
                else:
                    raise SecurityError(
                        "Local-First registration requires a paired Local Agent with approved "
                        "directories. Never register arbitrary un-scoped paths silently."
                    )
        else:
            scoped = validate_scoped_path(
                req.local_path,
                approved_roots=[self.settings.upload_dir],
                must_exist=True,
                expect_file=True,
                field_name="local_path",
            )
            res_insp = inspect_and_authorize_artifact(
                scoped,
                trust_model=True,
                max_size_bytes=self.settings.max_upload_size_mb * 1024 * 1024,
            )
            inspected = payload_to_dict(res_insp)
            inspected["resolved_path"] = str(scoped)

        resolved_p = Path(str(inspected.get("resolved_path") or req.local_path))
        cands = [str(fw) for fw in inspected.get("candidate_frameworks") or []]
        inferred_fw = req.framework or str(
            inspected.get("inferred_framework") or (cands[0] if cands else "unknown")
        )
        merged_meta = dict(req.metadata)
        if inspected.get("missing_dependencies"):
            merged_meta["missing_dependencies"] = list(inspected["missing_dependencies"])
        if inspected.get("warnings"):
            merged_meta["warnings"] = list(inspected["warnings"])
        if cands:
            merged_meta["candidate_frameworks"] = cands
        record = RegisteredModelRecord(
            name=req.name or resolved_p.stem,
            framework=inferred_fw,
            domain=req.domain,
            artifact_format=req.artifact_format
            or str(inspected.get("detected_format") or "unknown"),
            local_path=str(resolved_p),
            execution_mode=req.execution_mode,
            size_bytes=int(inspected.get("size_bytes") or 0),
            sha256_prefix=inspected.get("sha256_prefix"),
            requires_trust_opt_in=bool(inspected.get("requires_trust_opt_in", False)),
            trust_approved=req.trust_model,
            inspection_status="inspected" if inspected.get("exists", True) else "missing",
            metadata=merged_meta,
        )
        return self.repo.save_model(record)

    def upload_server_model(
        self,
        *,
        filename: str,
        content: bytes,
        domain: str = "tabular",
        trust_model: bool = False,
    ) -> RegisteredModelRecord:
        self._ensure_server_mode_enabled()
        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        validate_upload_size(len(content), max_bytes=max_bytes)
        safe_name = validate_upload_filename(filename, allowed_extensions=ALLOWED_MODEL_EXTENSIONS)
        dest_dir = self.settings.upload_dir.expanduser().resolve() / "models"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{uuid4().hex[:8]}_{safe_name}"
        dest_path.write_bytes(content)
        try:
            return self.register_model(
                CreateModelRequest(
                    name=Path(safe_name).stem,
                    domain=domain,
                    local_path=str(dest_path),
                    execution_mode=WebExecutionMode.SERVER,
                    trust_model=trust_model,
                )
            )
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

    def delete_model(self, model_id: str) -> bool:
        """Delete registered model metadata and remove server-uploaded copy if applicable."""
        existing = self.repo.get_model(model_id)
        if existing is None:
            return False
        deleted = self.repo.delete_model(model_id)
        if deleted and existing.execution_mode == WebExecutionMode.SERVER and existing.local_path:
            self._remove_scoped_upload(existing.local_path)
        return deleted

    # --------------------------------------------------------- Datasets CRUD
    def register_dataset(self, req: CreateDatasetRequest) -> RegisteredDatasetRecord:
        if req.execution_mode == WebExecutionMode.SERVER:
            self._ensure_server_mode_enabled()
        if not req.local_path:
            raise ValidationError("`local_path` is required to register a dataset.")

        if req.execution_mode == WebExecutionMode.LOCAL_FIRST:
            if self._local_agent_exec is not None:
                profile = self._local_agent_exec.inspect_local_dataset(
                    dataset_path=req.local_path,
                    domain=req.domain,
                    target_column=req.target_column,
                    text_column=req.text_column,
                    timestamp_column=req.timestamp_column,
                )
            else:
                agent = self.repo.get_latest_agent()
                if agent is None or not agent.approved_roots:
                    raise SecurityError(
                        "Local-First dataset registration requires a paired Local Agent."
                    )
                scoped = validate_scoped_path(
                    req.local_path,
                    approved_roots=agent.approved_roots,
                    must_exist=True,
                    expect_file=None if req.domain == "vision" else True,
                    field_name="local_path",
                )
                profile = self._profile_scoped_dataset(scoped, req)
        else:
            scoped = validate_scoped_path(
                req.local_path,
                approved_roots=[self.settings.upload_dir],
                must_exist=True,
                expect_file=None if req.domain == "vision" else True,
                field_name="local_path",
            )
            profile = self._profile_scoped_dataset(scoped, req)

        resolved_p = Path(str(profile.get("resolved_path") or req.local_path))
        merged_meta = dict(req.metadata or {})
        if profile.get("available_columns") is not None:
            merged_meta["available_columns"] = list(profile["available_columns"])
        if profile.get("suggested_target_column"):
            merged_meta["suggested_target_column"] = profile["suggested_target_column"]
        if profile.get("suggested_target_reason"):
            merged_meta["suggested_target_reason"] = profile["suggested_target_reason"]
        record = RegisteredDatasetRecord(
            name=req.name or resolved_p.name,
            domain=str(profile.get("domain") or req.domain),
            dataset_format=req.dataset_format or str(profile.get("dataset_format") or "csv"),
            local_path=str(resolved_p),
            execution_mode=req.execution_mode,
            size_bytes=int(profile.get("size_bytes") or 0),
            row_count=profile.get("row_count"),
            feature_count=profile.get("feature_count"),
            feature_names=list(profile.get("feature_names") or []),
            target_column=req.target_column,
            timestamp_column=req.timestamp_column or profile.get("timestamp_column"),
            text_column=req.text_column,
            validation_status="validated",
            metadata=merged_meta,
        )
        return self.repo.save_dataset(record)

    def _profile_scoped_dataset(self, scoped: Path, req: CreateDatasetRequest) -> dict[str, Any]:
        size_bytes = scoped.stat().st_size if scoped.is_file() else 0
        if req.domain == "tabular" and scoped.suffix.lower() not in {".npz", ".npy"}:
            loaded = load_tabular_dataset(scoped, target_column=req.target_column, allow_empty=True)
            suggested_col, suggested_reason, avail_cols = suggest_optional_target_column(
                loaded, explicit_target=req.target_column
            )
            return {
                "resolved_path": str(scoped),
                "domain": "tabular",
                "dataset_format": scoped.suffix.lstrip(".").lower() or "csv",
                "size_bytes": size_bytes,
                "row_count": loaded.row_count,
                "feature_count": len(loaded.feature_names),
                "feature_names": list(loaded.feature_names),
                "available_columns": avail_cols,
                "suggested_target_column": suggested_col,
                "suggested_target_reason": suggested_reason,
            }
        dom_loaded = load_domain_dataset(
            scoped,
            domain=req.domain,
            target_column=req.target_column,
            text_column=req.text_column,
            timestamp_column=req.timestamp_column,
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
        }

    def upload_server_dataset(
        self,
        *,
        filename: str,
        content: bytes,
        domain: str = "tabular",
        target_column: str | None = None,
        timestamp_column: str | None = None,
        text_column: str | None = None,
    ) -> RegisteredDatasetRecord:
        self._ensure_server_mode_enabled()
        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        validate_upload_size(len(content), max_bytes=max_bytes)
        safe_name = validate_upload_filename(
            filename, allowed_extensions=ALLOWED_DATASET_EXTENSIONS
        )
        dest_dir = self.settings.upload_dir.expanduser().resolve() / "datasets"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{uuid4().hex[:8]}_{safe_name}"
        dest_path.write_bytes(content)
        try:
            return self.register_dataset(
                CreateDatasetRequest(
                    name=Path(safe_name).name,
                    domain=domain,
                    local_path=str(dest_path),
                    execution_mode=WebExecutionMode.SERVER,
                    target_column=target_column,
                    timestamp_column=timestamp_column,
                    text_column=text_column,
                )
            )
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

    def delete_dataset(self, dataset_id: str) -> bool:
        """Delete registered dataset metadata and remove server-uploaded copy if applicable."""
        existing = self.repo.get_dataset(dataset_id)
        if existing is None:
            return False
        deleted = self.repo.delete_dataset(dataset_id)
        if deleted and existing.execution_mode == WebExecutionMode.SERVER and existing.local_path:
            self._remove_scoped_upload(existing.local_path)
        return deleted

    def _remove_scoped_upload(self, candidate_path: str) -> None:
        """Safely delete an uploaded server artifact only when strictly inside upload_dir."""
        try:
            scoped = validate_scoped_path(
                candidate_path,
                approved_roots=[self.settings.upload_dir],
                must_exist=False,
                expect_file=True,
                field_name="upload_cleanup",
            )
            if scoped.is_file():
                scoped.unlink(missing_ok=True)
        except SecurityError:
            _LOGGER.warning("Skipped deletion of non-scoped path during artifact cleanup.")

    # -------------------------------------------------------- Data Preparation
    def _agent_headers_for_prep(self) -> tuple[str, dict[str, str]]:
        agent = self.repo.get_latest_agent()
        if agent is None or agent.status != "online":
            raise SecurityError(
                "No Local Agent is connected. Start and pair `metriva agent start` before "
                "preparing Local-First datasets."
            )
        token = self._agent_bearer_tokens.get(agent.agent_id)
        if not token:
            raise SecurityError(
                "Local Agent session token is not present in memory; re-pair the Local Agent."
            )
        return agent.base_url.rstrip("/"), {"Authorization": f"Bearer {token}"}

    def inspect_dataset_preparation(
        self,
        dataset_id: str,
        req: PrepareInspectRequest,
    ) -> dict[str, Any]:
        ds_rec = self.repo.get_dataset(dataset_id)
        if ds_rec is None:
            raise ValidationError(f"Dataset '{dataset_id}' not found.")
        model_rec = self.repo.get_model(req.model_id) if req.model_id else None
        if req.model_id and model_rec is None:
            raise ValidationError(f"Model '{req.model_id}' not found.")
        eff_domain = req.domain or ds_rec.domain or "tabular"
        eff_target = req.target_column or ds_rec.target_column
        eff_time = req.time_column or ds_rec.timestamp_column

        if ds_rec.execution_mode == WebExecutionMode.LOCAL_FIRST:
            if not ds_rec.local_path:
                raise ValidationError("Local-First dataset requires a local_path.")
            agent_req = AgentPrepareInspectRequest(
                dataset_path=ds_rec.local_path,
                model_path=model_rec.local_path if model_rec else None,
                trust_model=req.trust_model or bool(model_rec and model_rec.trust_approved),
                domain=eff_domain,
                target_column=eff_target,
                time_column=eff_time,
                mode=req.mode,
                preparation_config=req.preparation_config,
            )
            if self._local_agent_exec is not None:
                res = self._local_agent_exec.inspect_dataset_preparation(agent_req)
            else:
                base_url, headers = self._agent_headers_for_prep()
                httpx = importlib.import_module("httpx")
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(
                        f"{base_url}/prepare/inspect",
                        json=agent_req.model_dump(mode="json"),
                        headers=headers,
                    )
                    if resp.status_code >= 400:
                        raise SecurityError(
                            f"Local Agent rejected preparation inspect ({resp.status_code}): "
                            f"{redact_sensitive_text(resp.text)}"
                        )
                    res = resp.json()
            return {"dataset_id": dataset_id, "execution_mode": "local_first", **res}

        self._ensure_server_mode_enabled()
        scoped_ds = validate_scoped_path(
            str(ds_rec.local_path),
            approved_roots=[self.settings.upload_dir],
            must_exist=True,
            expect_file=None if eff_domain == "vision" else True,
            field_name="dataset_path",
        )
        raw_loaded = load_tabular_file_raw(scoped_ds)
        adapter = None
        if model_rec and model_rec.local_path:
            scoped_mp = validate_scoped_path(
                str(model_rec.local_path),
                approved_roots=[self.settings.upload_dir],
                must_exist=True,
                expect_file=True,
                field_name="model_path",
            )
            adapter = load_model_for_cli(
                scoped_mp,
                trust_model=req.trust_model or model_rec.trust_approved,
            )
        cfg = PreparationConfig.model_validate(
            {
                **req.preparation_config,
                "domain": eff_domain,
                "mode": PreparationMode(req.mode.lower().strip()),
                **({"target_column": eff_target} if eff_target else {}),
                **({"time_column": eff_time} if eff_time else {}),
            }
        )
        inspection = DataPreparationEngine().inspect(
            raw_loaded["data"],
            target=raw_loaded.get("target"),
            config=cfg,
            model=adapter,
        )
        return {
            "dataset_id": dataset_id,
            "execution_mode": "server",
            "resolved_path": str(scoped_ds),
            "inspection": inspection.model_dump(mode="json"),
        }

    def apply_dataset_preparation(
        self,
        dataset_id: str,
        req: PrepareApplyRequest,
    ) -> dict[str, Any]:
        ds_rec = self.repo.get_dataset(dataset_id)
        if ds_rec is None:
            raise ValidationError(f"Dataset '{dataset_id}' not found.")
        model_rec = self.repo.get_model(req.model_id) if req.model_id else None
        if req.model_id and model_rec is None:
            raise ValidationError(f"Model '{req.model_id}' not found.")
        eff_domain = req.domain or ds_rec.domain or "tabular"
        eff_target = req.target_column or ds_rec.target_column
        eff_time = req.time_column or ds_rec.timestamp_column

        if ds_rec.execution_mode == WebExecutionMode.LOCAL_FIRST:
            if not ds_rec.local_path:
                raise ValidationError("Local-First dataset requires a local_path.")
            agent_req = AgentPrepareApplyRequest(
                dataset_path=ds_rec.local_path,
                model_path=model_rec.local_path if model_rec else None,
                trust_model=req.trust_model or bool(model_rec and model_rec.trust_approved),
                domain=eff_domain,
                target_column=eff_target,
                time_column=eff_time,
                mode=req.mode,
                approved_step_ids=req.approved_step_ids,
                rejected_step_ids=req.rejected_step_ids,
                preparation_config=req.preparation_config,
                export_format=req.export_format,
            )
            if self._local_agent_exec is not None:
                res = self._local_agent_exec.apply_dataset_preparation(agent_req)
            else:
                base_url, headers = self._agent_headers_for_prep()
                httpx = importlib.import_module("httpx")
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(
                        f"{base_url}/prepare/apply",
                        json=agent_req.model_dump(mode="json"),
                        headers=headers,
                    )
                    if resp.status_code >= 400:
                        raise SecurityError(
                            f"Local Agent rejected preparation apply ({resp.status_code}): "
                            f"{redact_sensitive_text(resp.text)}"
                        )
                    res = resp.json()
        else:
            self._ensure_server_mode_enabled()
            scoped_ds = validate_scoped_path(
                str(ds_rec.local_path),
                approved_roots=[self.settings.upload_dir],
                must_exist=True,
                expect_file=None if eff_domain == "vision" else True,
                field_name="dataset_path",
            )
            raw_loaded = load_tabular_file_raw(scoped_ds)
            adapter = None
            if model_rec and model_rec.local_path:
                scoped_mp = validate_scoped_path(
                    str(model_rec.local_path),
                    approved_roots=[self.settings.upload_dir],
                    must_exist=True,
                    expect_file=True,
                    field_name="model_path",
                )
                adapter = load_model_for_cli(
                    scoped_mp,
                    trust_model=req.trust_model or model_rec.trust_approved,
                )
            prep_dir = self.settings.upload_dir / "prepared"
            prep_dir.mkdir(parents=True, exist_ok=True)
            fmt = req.export_format or (
                "npz" if str(raw_loaded["format"]) in {"npz", "npy"} else "csv"
            )
            cfg = PreparationConfig.model_validate(
                {
                    **req.preparation_config,
                    "domain": eff_domain,
                    "mode": PreparationMode(req.mode.lower().strip()),
                    "approved_step_ids": req.approved_step_ids,
                    "rejected_step_ids": req.rejected_step_ids,
                    "export_dir": str(prep_dir),
                    "export_format": fmt,
                    **({"target_column": eff_target} if eff_target else {}),
                    **({"time_column": eff_time} if eff_time else {}),
                }
            )
            bundle = DataPreparationEngine().prepare(
                raw_loaded["data"],
                target=raw_loaded.get("target"),
                config=cfg,
                model=adapter,
                export_stem=f"{scoped_ds.stem}_prepared_{uuid4().hex[:6]}",
            )
            exp_ds = bundle.outcome.exported_paths.get("dataset", "")
            res = {
                "source_path": str(scoped_ds),
                "prepared_path": exp_ds,
                "prepared_filename": Path(exp_ds).name if exp_ds else "",
                "metadata_path": bundle.outcome.exported_paths.get("metadata", ""),
                "domain": eff_domain,
                "dataset_format": fmt,
                "row_count": bundle.outcome.prepared_summary.row_count,
                "feature_count": len(bundle.feature_columns),
                "feature_names": list(bundle.feature_columns),
                "target_column": bundle.target_column,
                "outcome": bundle.outcome.model_dump(mode="json"),
            }

        prepared_dataset_record: RegisteredDatasetRecord | None = None
        prepared_path = res.get("prepared_path")
        if req.register_prepared and prepared_path:
            prepared_rec = RegisteredDatasetRecord(
                name=req.prepared_name or f"{ds_rec.name} (Prepared)",
                domain=str(res.get("domain") or ds_rec.domain),
                dataset_format=str(res.get("dataset_format") or "csv"),
                local_path=str(prepared_path),
                execution_mode=ds_rec.execution_mode,
                size_bytes=0,
                row_count=res.get("row_count"),
                feature_count=res.get("feature_count"),
                feature_names=list(res.get("feature_names") or []),
                target_column=res.get("target_column") or eff_target,
                timestamp_column=eff_time,
                text_column=ds_rec.text_column,
                validation_status="validated",
                metadata={
                    "source_dataset_id": dataset_id,
                    "prepared_filename": res.get("prepared_filename"),
                    "mode": res["outcome"].get("config", {}).get("mode", "assisted"),
                    "random_seed": res["outcome"].get("random_seed", 42),
                    "original_summary": res["outcome"].get("original_summary"),
                    "prepared_summary": res["outcome"]["prepared_summary"],
                    "approved_step_ids": res["outcome"].get("approved_step_ids", []),
                    "rejected_step_ids": res["outcome"].get("rejected_step_ids", []),
                    "compatibility_after": res["outcome"].get("compatibility_after"),
                },
            )
            prepared_dataset_record = self.repo.save_dataset(prepared_rec)

        return {
            "source_dataset_id": dataset_id,
            "execution_mode": ds_rec.execution_mode.value,
            "prepared_dataset": (
                prepared_dataset_record.model_dump(mode="json")
                if prepared_dataset_record is not None
                else None
            ),
            **res,
        }

    def download_prepared_dataset(self, filename: str) -> tuple[bytes, str]:
        if not filename or Path(filename).name != filename or ".." in filename:
            raise SecurityError("Invalid prepared dataset filename.")
        if self._local_agent_exec is not None:
            target = self._local_agent_exec.resolve_prepared_export_file(filename)
            suffix = target.suffix.lower()
            media = (
                "text/csv"
                if suffix == ".csv"
                else "application/json"
                if suffix == ".json"
                else "application/octet-stream"
            )
            return target.read_bytes(), media

        if self.settings.default_execution_mode == WebExecutionMode.LOCAL_FIRST:
            try:
                base_url, headers = self._agent_headers_for_prep()
                httpx = importlib.import_module("httpx")
                with httpx.Client(timeout=30.0) as client:
                    resp = client.get(f"{base_url}/prepare/export/{filename}", headers=headers)
                    if resp.status_code == 200:
                        return resp.content, resp.headers.get(
                            "content-type", "application/octet-stream"
                        )
            except Exception:
                pass

        if self.settings.allow_server_execution:
            prep_dir = self.settings.upload_dir / "prepared"
            target = validate_scoped_path(
                prep_dir / filename,
                approved_roots=[self.settings.upload_dir],
                must_exist=True,
                expect_file=True,
                field_name="filename",
            )
            suffix = target.suffix.lower()
            media = (
                "text/csv"
                if suffix == ".csv"
                else "application/json"
                if suffix == ".json"
                else "application/octet-stream"
            )
            return target.read_bytes(), media
        raise ValidationError(f"Prepared file '{filename}' is not accessible.")

    # ------------------------------------------------------------------ Audits
    def start_audit(self, req: CreateAuditRequest) -> WebAuditRecord:
        model_rec = self.repo.get_model(req.model_id)
        if model_rec is None:
            raise ValidationError(f"Model '{req.model_id}' not found.")
        ds_rec = self.repo.get_dataset(req.dataset_id)
        if ds_rec is None:
            raise ValidationError(f"Dataset '{req.dataset_id}' not found.")
        cur_ds_rec: RegisteredDatasetRecord | None = None
        if req.current_dataset_id:
            cur_ds_rec = self.repo.get_dataset(req.current_dataset_id)
            if cur_ds_rec is None:
                raise ValidationError(
                    f"Current drift dataset '{req.current_dataset_id}' not found."
                )

        mode = req.execution_mode or self.settings.default_execution_mode
        if mode == WebExecutionMode.SERVER:
            self._ensure_server_mode_enabled()
            if (
                model_rec.execution_mode != WebExecutionMode.SERVER
                or ds_rec.execution_mode != WebExecutionMode.SERVER
            ):
                raise SecurityError(
                    "Server execution cannot access Local-First artifacts without explicit upload."
                )

        effective_trust = req.trust_model or model_rec.trust_approved
        if model_rec.requires_trust_opt_in and not effective_trust:
            raise SecurityError(
                f"Model '{model_rec.name}' ({model_rec.artifact_format}) requires explicit "
                "`trust_model=True` confirmation before execution."
            )

        load_target, exclude_col, resolved_mode = resolve_effective_audit_target(
            req.target_column,
            ds_rec.target_column,
            req.audit_mode,
        )
        resolved_domain = req.domain or ds_rec.domain or model_rec.domain or "tabular"
        audit_id = str(uuid4())
        audit_rec = WebAuditRecord(
            audit_id=audit_id,
            model_id=model_rec.model_id,
            model_name=model_rec.name,
            dataset_id=ds_rec.dataset_id,
            dataset_name=ds_rec.name,
            execution_mode=mode,
            status=JobLifecycleStatus.QUEUED,
            progress_pct=0.0,
            current_stage="queued",
            domain=resolved_domain,
            task_type=req.task_type,
            config={**req.model_dump(mode="json"), "resolved_audit_mode": resolved_mode},
        )

        if mode == WebExecutionMode.LOCAL_FIRST:
            if not model_rec.local_path or not ds_rec.local_path:
                raise ValidationError("Local-First model and dataset require local paths.")
            agent_req = AgentAuditSubmitRequest(
                audit_id=audit_id,
                model_path=model_rec.local_path,
                dataset_path=ds_rec.local_path,
                model_name=model_rec.name,
                dataset_name=ds_rec.name,
                domain=resolved_domain,
                task_type=req.task_type,
                audit_mode=req.audit_mode,
                target_column=exclude_col if resolved_mode == "unlabelled" else load_target,
                current_dataset_path=cur_ds_rec.local_path if cur_ds_rec else None,
                text_column=req.text_column or ds_rec.text_column,
                timestamp_column=req.timestamp_column or ds_rec.timestamp_column,
                forecast_horizon=req.forecast_horizon,
                primary_metric=req.primary_metric,
                additional_metrics=req.additional_metrics,
                trust_model=effective_trust,
                seed=req.seed,
                include_data_quality=req.include_data_quality,
                include_evaluation=req.include_evaluation,
                include_robustness=req.include_robustness,
                include_perturbation=req.include_perturbation,
                include_drift=req.include_drift,
                include_explainability=req.include_explainability,
                include_adversarial=req.include_adversarial,
                include_deployment=req.include_deployment,
                include_advisor=req.include_advisor,
                include_health=req.include_health,
                adversarial_epsilon=req.adversarial_epsilon,
                auto_prepare=req.auto_prepare,
                preparation_config=req.preparation_config,
            )
            if self._local_agent_exec is not None:
                audit_rec = audit_rec.model_copy(
                    update={"agent_id": self._local_agent_exec.agent_id}
                )
                self.repo.save_audit(audit_rec)
                self._local_agent_exec.submit_audit(agent_req)
                self._server_pool.submit(
                    self._sync_inproc_agent_audit,
                    audit_id,
                    self._local_agent_exec,
                )
                return audit_rec

            agent = self.repo.get_latest_agent()
            if agent is None or agent.status != "online":
                raise SecurityError(
                    "No Local Agent is connected. Start and pair `metriva agent start` or "
                    "explicitly switch to Server Execution mode (never silent fallback)."
                )
            token = self._agent_bearer_tokens.get(agent.agent_id)
            if not token:
                raise SecurityError(
                    "Local Agent session token is not present in memory; re-pair the Local Agent."
                )
            httpx = importlib.import_module("httpx")
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(
                    f"{agent.base_url.rstrip('/')}/audits",
                    json=agent_req.model_dump(mode="json"),
                    headers={"Authorization": f"Bearer {token}"},
                )
                if resp.status_code >= 400:
                    raise SecurityError(
                        f"Local Agent rejected audit ({resp.status_code}): "
                        f"{redact_sensitive_text(resp.text)}"
                    )
            audit_rec = audit_rec.model_copy(update={"agent_id": agent.agent_id})
            self.repo.save_audit(audit_rec)
            self._server_pool.submit(self._poll_remote_agent_audit, audit_id, agent.base_url, token)
            return audit_rec

        # Explicit SERVER mode execution
        self.repo.save_audit(audit_rec)
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[audit_id] = cancel_ev
        self._server_pool.submit(
            self._run_server_audit,
            audit_id,
            req,
            model_rec,
            ds_rec,
            cur_ds_rec,
            effective_trust,
            cancel_ev,
        )
        return audit_rec

    def _attach_dataset_prep_provenance(
        self,
        dataset_id: str | None,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if payload is None or not isinstance(payload, dict) or not dataset_id:
            return payload
        existing_dp = payload.get("data_preparation")
        if isinstance(existing_dp, dict) and existing_dp.get("available"):
            return payload
        ds_rec = self.repo.get_dataset(dataset_id)
        if ds_rec is None or not isinstance(ds_rec.metadata, dict):
            return payload
        meta = ds_rec.metadata
        if not meta.get("source_dataset_id") and not meta.get("prepared_summary"):
            return payload
        enriched = dict(payload)
        enriched["data_preparation"] = {
            "available": True,
            "random_seed": meta.get("random_seed", 42),
            "original_summary": meta.get("original_summary"),
            "prepared_summary": meta.get("prepared_summary"),
            "approved_step_ids": meta.get("approved_step_ids", []),
            "rejected_step_ids": meta.get("rejected_step_ids", []),
            "compatibility_after": meta.get("compatibility_after"),
            "config": {
                "mode": meta.get("mode", "assisted"),
                "random_seed": meta.get("random_seed", 42),
            },
            "operations": [],
            "warnings": [],
        }
        return enriched

    def _sync_inproc_agent_audit(self, audit_id: str, agent_exec: LocalAgentExecutor) -> None:
        while True:
            st = agent_exec.get_job_status(audit_id)
            if st is None:
                return
            rec = self.repo.get_audit(audit_id)
            if rec is not None and st.status in {
                JobLifecycleStatus.COMPLETED,
                JobLifecycleStatus.COMPLETED_WITH_WARNINGS,
                JobLifecycleStatus.FAILED,
                JobLifecycleStatus.CANCELLED,
            }:
                res = agent_exec.get_job_result(audit_id)
                report_payload = self._attach_dataset_prep_provenance(
                    rec.dataset_id,
                    res.structured_report if res else None,
                )
                self.repo.save_audit(
                    rec.model_copy(
                        update={
                            "status": st.status,
                            "progress_pct": st.progress_pct,
                            "current_stage": st.current_stage,
                            "health_score": res.health_score if res else None,
                            "summary": res.summary if res else {},
                            "report_payload": report_payload,
                            "report_dir": res.report_dir if res else None,
                            "error_message": st.error_message,
                            "started_at": st.started_at,
                            "completed_at": st.completed_at,
                        }
                    )
                )
                return
            if rec is not None and (rec.status != st.status or rec.progress_pct != st.progress_pct):
                self.repo.save_audit(
                    rec.model_copy(
                        update={
                            "status": st.status,
                            "progress_pct": st.progress_pct,
                            "current_stage": st.current_stage,
                            "started_at": st.started_at,
                        }
                    )
                )
            time.sleep(0.05)

    def _poll_remote_agent_audit(self, audit_id: str, base_url: str, token: str) -> None:
        httpx = importlib.import_module("httpx")
        headers = {"Authorization": f"Bearer {token}"}
        with httpx.Client(timeout=15.0) as client:
            for _ in range(1200):
                st_resp = client.get(
                    f"{base_url.rstrip('/')}/audits/{audit_id}/status", headers=headers
                )
                if st_resp.status_code >= 400:
                    return
                st_data = st_resp.json()
                status_val = JobLifecycleStatus(st_data["status"])
                rec = self.repo.get_audit(audit_id)
                if status_val in {
                    JobLifecycleStatus.COMPLETED,
                    JobLifecycleStatus.COMPLETED_WITH_WARNINGS,
                    JobLifecycleStatus.FAILED,
                    JobLifecycleStatus.CANCELLED,
                }:
                    res_resp = client.get(
                        f"{base_url.rstrip('/')}/audits/{audit_id}", headers=headers
                    )
                    res_data = res_resp.json() if res_resp.status_code < 400 else {}
                    if rec is not None:
                        report_payload = self._attach_dataset_prep_provenance(
                            rec.dataset_id,
                            res_data.get("structured_report"),
                        )
                        self.repo.save_audit(
                            rec.model_copy(
                                update={
                                    "status": status_val,
                                    "progress_pct": float(st_data.get("progress_pct", 100.0)),
                                    "current_stage": str(st_data.get("current_stage", "done")),
                                    "health_score": res_data.get("health_score"),
                                    "summary": res_data.get("summary") or {},
                                    "report_payload": report_payload,
                                    "report_dir": res_data.get("report_dir"),
                                    "error_message": st_data.get("error_message"),
                                    "completed_at": datetime.now(timezone.utc),
                                }
                            )
                        )
                    return
                if rec is not None:
                    self.repo.save_audit(
                        rec.model_copy(
                            update={
                                "status": status_val,
                                "progress_pct": float(st_data.get("progress_pct", 0.0)),
                                "current_stage": str(st_data.get("current_stage", "running")),
                            }
                        )
                    )
                time.sleep(0.25)

    def _run_server_audit(
        self,
        audit_id: str,
        req: CreateAuditRequest,
        model_rec: RegisteredModelRecord,
        ds_rec: RegisteredDatasetRecord,
        cur_ds_rec: RegisteredDatasetRecord | None,
        effective_trust: bool,
        cancel_ev: threading.Event,
    ) -> None:
        started_at = datetime.now(timezone.utc)
        try:
            rec = self.repo.get_audit(audit_id)
            if rec is None or cancel_ev.is_set():
                return
            self.repo.save_audit(
                rec.model_copy(
                    update={
                        "status": JobLifecycleStatus.RUNNING,
                        "progress_pct": 20.0,
                        "current_stage": "loading_server_artifacts",
                        "started_at": started_at,
                    }
                )
            )
            model_path = validate_scoped_path(
                str(model_rec.local_path),
                approved_roots=[self.settings.upload_dir],
                must_exist=True,
                expect_file=True,
                field_name="model_path",
            )
            ds_path = validate_scoped_path(
                str(ds_rec.local_path),
                approved_roots=[self.settings.upload_dir],
                must_exist=True,
                expect_file=True,
                field_name="dataset_path",
            )
            adapter = load_model_for_cli(model_path, trust_model=effective_trust)
            domain_val = req.domain or ds_rec.domain or "tabular"
            load_target, exclude_col, resolved_mode = resolve_effective_audit_target(
                req.target_column,
                ds_rec.target_column,
                req.audit_mode,
            )
            if domain_val == ModelDomain.TABULAR.value:
                loaded = load_tabular_dataset_for_mode(
                    ds_path,
                    load_target=load_target,
                    exclude_column=exclude_col,
                    seed=req.seed,
                )
                X_in: Any = loaded.X
                y_in: Any = loaded.y if resolved_mode == "labelled" else None
                feat_names: tuple[str, ...] | None = loaded.feature_names
                ts_vals = None
                ts_col = None
            else:
                dom_loaded = load_domain_dataset(
                    ds_path,
                    domain=domain_val,
                    task_type=req.task_type,
                    target_column=load_target,
                    text_column=req.text_column or ds_rec.text_column,
                    timestamp_column=req.timestamp_column or ds_rec.timestamp_column,
                    seed=req.seed,
                )
                X_in = dom_loaded.X
                y_in = dom_loaded.y if resolved_mode == "labelled" else None
                feat_names = dom_loaded.feature_names or None
                ts_vals = dom_loaded.timestamps
                ts_col = dom_loaded.timestamp_column

            if cancel_ev.is_set():
                raise InterruptedError("Audit cancelled by user.")

            with MetrivaClient(overrides={"evaluation": {"random_seed": req.seed}}) as client:
                u_cfg = UniversalAuditConfig()
                if domain_val == ModelDomain.TIME_SERIES.value and req.forecast_horizon is not None:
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
                        domain=ModelDomain(domain_val),
                        epsilon=req.adversarial_epsilon,
                        random_seed=req.seed,
                    )
                    if req.include_adversarial
                    else None
                )
                report = execute_audited_run(
                    client,
                    adapter=adapter,
                    X_in=X_in,
                    y_in=y_in,
                    domain=domain_val,
                    task_type=req.task_type,
                    primary_metric=req.primary_metric,
                    additional_metrics=list(req.additional_metrics or []),
                    feature_names=feat_names,
                    timestamp_column=ts_col,
                    timestamps=ts_vals,
                    include_data_quality=req.include_data_quality,
                    include_evaluation=req.include_evaluation,
                    include_robustness=req.include_robustness,
                    include_perturbation=req.include_perturbation,
                    include_drift=req.include_drift,
                    include_explainability=req.include_explainability,
                    include_adversarial=req.include_adversarial,
                    include_deployment=req.include_deployment,
                    include_advisor=req.include_advisor,
                    include_health=req.include_health,
                    universal_config=u_cfg,
                    adversarial_config=adv_cfg,
                    model_path=model_path,
                    model_name=model_rec.name,
                    resolved_audit_mode="labelled" if y_in is not None else "unlabelled",
                    target_column=load_target,
                )

            structured = ReportBuilder().build_audit_report(report)
            structured_dict = payload_to_dict(structured)
            structured_dict = (
                self._attach_dataset_prep_provenance(ds_rec.dataset_id, structured_dict)
                or structured_dict
            )
            out_dir = self.settings.report_dir.expanduser().resolve() / audit_id
            out_dir.mkdir(parents=True, exist_ok=True)
            export_report(
                structured,
                output_format="json",
                output_path=out_dir / "audit.json",
                overwrite=True,
                structured_json=True,
            )
            final_status = (
                JobLifecycleStatus.COMPLETED_WITH_WARNINGS
                if report.warnings
                else JobLifecycleStatus.COMPLETED
            )
            cur = self.repo.get_audit(audit_id)
            if cur is not None:
                self.repo.save_audit(
                    cur.model_copy(
                        update={
                            "status": final_status,
                            "progress_pct": 100.0,
                            "current_stage": "completed",
                            "task_type": (
                                report.evaluation_config.task_type.value
                                if report.evaluation_config is not None
                                else req.task_type
                            ),
                            "health_score": (
                                report.health.overall_score if report.health else None
                            ),
                            "summary": {
                                "scores": report.scores,
                                "warnings_count": len(report.warnings),
                                "findings_count": len(report.findings),
                                "domain": domain_val,
                            },
                            "report_payload": structured_dict,
                            "report_dir": str(out_dir),
                            "completed_at": datetime.now(timezone.utc),
                        }
                    )
                )
        except InterruptedError as exc:
            cur = self.repo.get_audit(audit_id)
            if cur is not None:
                self.repo.save_audit(
                    cur.model_copy(
                        update={
                            "status": JobLifecycleStatus.CANCELLED,
                            "current_stage": "cancelled",
                            "error_message": str(exc),
                            "completed_at": datetime.now(timezone.utc),
                        }
                    )
                )
        except (MetrivaError, Exception) as exc:
            detail = ErrorRecoveryTranslator.translate(exc)
            safe_err = redact_sensitive_text(detail.what_happened)
            _LOGGER.error("Server audit failed: %s", safe_err)
            cur = self.repo.get_audit(audit_id)
            if cur is not None:
                self.repo.save_audit(
                    cur.model_copy(
                        update={
                            "status": JobLifecycleStatus.FAILED,
                            "current_stage": "failed",
                            "error_message": f"{safe_err} ({detail.recommended_action})",
                            "completed_at": datetime.now(timezone.utc),
                        }
                    )
                )
        finally:
            with self._lock:
                self._cancel_events.pop(audit_id, None)

    def get_audit_status(self, audit_id: str) -> AuditStatusResponse | None:
        rec = self.repo.get_audit(audit_id)
        if rec is None:
            return None
        return AuditStatusResponse(
            audit_id=rec.audit_id,
            status=rec.status,
            progress_pct=rec.progress_pct,
            current_stage=rec.current_stage,
            execution_mode=rec.execution_mode,
            error_message=rec.error_message,
            started_at=rec.started_at,
            completed_at=rec.completed_at,
        )

    def cancel_audit(self, audit_id: str) -> AuditStatusResponse | None:
        rec = self.repo.get_audit(audit_id)
        if rec is None:
            return None
        if rec.execution_mode == WebExecutionMode.LOCAL_FIRST:
            if self._local_agent_exec is not None:
                self._local_agent_exec.cancel_job(audit_id)
            elif rec.agent_id and rec.agent_id in self._agent_bearer_tokens:
                agent = self.repo.get_agent(rec.agent_id)
                if agent is not None:
                    httpx = importlib.import_module("httpx")
                    with httpx.Client(timeout=10.0) as client:
                        tok = self._agent_bearer_tokens[rec.agent_id]
                        client.post(
                            f"{agent.base_url.rstrip('/')}/audits/{audit_id}/cancel",
                            headers={"Authorization": f"Bearer {tok}"},
                        )
        with self._lock:
            ev = self._cancel_events.get(audit_id)
            if ev is not None:
                ev.set()

        if rec.status in {JobLifecycleStatus.QUEUED, JobLifecycleStatus.RUNNING}:
            rec = self.repo.save_audit(
                rec.model_copy(
                    update={
                        "status": JobLifecycleStatus.CANCELLED,
                        "current_stage": "cancelled",
                        "error_message": "Cancellation requested by user.",
                        "completed_at": datetime.now(timezone.utc),
                    }
                )
            )
        return AuditStatusResponse(
            audit_id=rec.audit_id,
            status=rec.status,
            progress_pct=rec.progress_pct,
            current_stage=rec.current_stage,
            execution_mode=rec.execution_mode,
            error_message=rec.error_message,
            started_at=rec.started_at,
            completed_at=rec.completed_at,
        )

    def export_audit_report(self, audit_id: str, fmt: str) -> tuple[str | bytes, str]:
        rec = self.repo.get_audit(audit_id)
        if rec is None or rec.report_payload is None:
            raise ValidationError(f"Completed report for audit '{audit_id}' is not available.")
        fmt_norm = fmt.strip().lower()
        if fmt_norm == "pdf":
            from metriva.reporting.exporters.pdf import render_pdf_bytes

            return render_pdf_bytes(rec.report_payload), "application/pdf"
        rendered, _ = export_report(
            rec.report_payload,
            output_format=fmt_norm,
            structured_json=fmt_norm == "json",
        )
        media_map = {
            "json": "application/json",
            "html": "text/html; charset=utf-8",
            "csv": "text/csv; charset=utf-8",
            "human": "text/plain; charset=utf-8",
        }
        return rendered, media_map.get(fmt_norm, "text/plain; charset=utf-8")

    # ------------------------------------------------------------ Comparisons
    def run_comparison(self, req: CreateComparisonRequest) -> WebComparisonRecord:
        models: list[RegisteredModelRecord] = []
        for mid in req.model_ids:
            m = self.repo.get_model(mid)
            if m is None:
                raise ValidationError(f"Model '{mid}' not found.")
            models.append(m)
        ds = self.repo.get_dataset(req.dataset_id)
        if ds is None:
            raise ValidationError(f"Dataset '{req.dataset_id}' not found.")

        mode = req.execution_mode or self.settings.default_execution_mode
        if mode == WebExecutionMode.SERVER:
            self._ensure_server_mode_enabled()

        effective_trust = req.trust_model or all(m.trust_approved for m in models)
        for m in models:
            if m.requires_trust_opt_in and not (req.trust_model or m.trust_approved):
                raise SecurityError(
                    f"Model '{m.name}' requires explicit `trust_model=True` confirmation."
                )

        if mode == WebExecutionMode.LOCAL_FIRST:
            model_paths = [str(m.local_path) for m in models]
            model_names = [m.name for m in models]
            comp_req = AgentCompareSubmitRequest(
                model_paths=model_paths,
                model_names=model_names,
                dataset_path=str(ds.local_path),
                task_type=req.task_type,
                target_column=req.target_column or ds.target_column,
                primary_metric=req.primary_metric,
                trust_model=effective_trust,
                seed=req.seed,
            )
            if self._local_agent_exec is not None:
                rec = self._local_agent_exec.submit_comparison(comp_req)
                rec = rec.model_copy(
                    update={"model_ids": req.model_ids, "dataset_id": req.dataset_id}
                )
                return self.repo.save_comparison(rec)
            agent = self.repo.get_latest_agent()
            if agent is None or agent.status != "online":
                raise SecurityError("Local-First comparison requires a paired online Local Agent.")
            token = self._agent_bearer_tokens.get(agent.agent_id)
            if not token:
                raise SecurityError("Local Agent token missing; re-pair agent.")
            httpx = importlib.import_module("httpx")
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    f"{agent.base_url.rstrip('/')}/comparisons",
                    json=comp_req.model_dump(mode="json"),
                    headers={"Authorization": f"Bearer {token}"},
                )
                if resp.status_code >= 400:
                    raise SecurityError(f"Local Agent comparison failed: {resp.text}")
                rec = WebComparisonRecord.model_validate(resp.json()).model_copy(
                    update={"model_ids": req.model_ids, "dataset_id": req.dataset_id}
                )
                return self.repo.save_comparison(rec)

        # SERVER comparison mode
        ds_path = validate_scoped_path(
            str(ds.local_path),
            approved_roots=[self.settings.upload_dir],
            must_exist=True,
            expect_file=True,
            field_name="dataset_path",
        )
        loaded = load_tabular_dataset(
            ds_path, target_column=req.target_column or ds.target_column, seed=req.seed
        )
        models_dict = {
            m.name: load_model_for_cli(
                validate_scoped_path(
                    str(m.local_path),
                    approved_roots=[self.settings.upload_dir],
                    must_exist=True,
                    expect_file=True,
                    field_name="model_path",
                ),
                trust_model=effective_trust,
            )
            for m in models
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
        rec = WebComparisonRecord(
            model_ids=req.model_ids,
            dataset_id=req.dataset_id,
            execution_mode=WebExecutionMode.SERVER,
            status=JobLifecycleStatus.COMPLETED,
            winner_name=comp_res.recommendation.overall_winner,
            summary={
                "status": comp_res.recommendation.status,
                "winner": comp_res.recommendation.overall_winner,
                "primary_metric": comp_res.primary_metric,
            },
            payload=payload_to_dict(structured),
            completed_at=datetime.now(timezone.utc),
        )
        return self.repo.save_comparison(rec)

    # -------------------------------------------------------------- Dashboard
    def dashboard_overview(self) -> DashboardOverviewResponse:
        audits, total_audits = self.repo.list_audits(limit=50, offset=0)
        models, total_models = self.repo.list_models(limit=50, offset=0)
        _ = models
        _, total_datasets = self.repo.list_datasets(limit=1, offset=0)
        comps, _ = self.repo.list_comparisons(limit=10, offset=0)

        succ = sum(
            1
            for a in audits
            if a.status
            in {JobLifecycleStatus.COMPLETED, JobLifecycleStatus.COMPLETED_WITH_WARNINGS}
        )
        fail = sum(1 for a in audits if a.status == JobLifecycleStatus.FAILED)
        active = sum(
            1 for a in audits if a.status in {JobLifecycleStatus.QUEUED, JobLifecycleStatus.RUNNING}
        )
        health_vals = [float(a.health_score) for a in audits if a.health_score is not None]
        avg_health = round(sum(health_vals) / len(health_vals), 2) if health_vals else None

        recs: list[dict[str, Any]] = []
        for a in audits:
            rep = a.report_payload or {}
            adv = rep.get("advisor") if isinstance(rep, dict) else None
            if isinstance(adv, dict):
                for item in adv.get("recommendations") or []:
                    if isinstance(item, dict) and len(recs) < 10:
                        recs.append({**item, "audit_id": a.audit_id, "model_name": a.model_name})

        return DashboardOverviewResponse(
            total_audits=total_audits,
            successful_audits=succ,
            failed_audits=fail,
            active_audits=active,
            average_health_score=avg_health,
            total_models=total_models,
            total_datasets=total_datasets,
            recent_audits=audits[:10],
            recent_comparisons=comps[:5],
            recent_recommendations=recs,
            agent_status=self.agent_status(),
        )

    def cleanup_storage(self) -> dict[str, int]:
        removed = self.repo.cleanup_retention(
            max_age_days=self.settings.retention_max_age_days,
            max_audits=self.settings.retention_max_audits,
        )
        return {"removed_audits": removed}


_ = ConfigurationError  # re-exported usage check

__all__ = ["WebPlatformService"]
