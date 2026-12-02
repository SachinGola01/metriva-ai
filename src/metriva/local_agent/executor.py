"""Local Agent bounded background job executor calling MetrivaAI Core Engine."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import importlib.util
import math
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
from metriva.adapters import ArtifactFormat, MissingDependencyError
from metriva.core.enums import ModelDomain
from metriva.core.exceptions import (
    MetrivaError,
    ModelLoadError,
    SecurityError,
    UnsupportedModelError,
    ValidationError,
)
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
    AgentPrepareApplyRequest,
    AgentPrepareInspectRequest,
    AgentUploadDatasetResponse,
    AgentUploadModelResponse,
    AgentVersionResponse,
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
    ALLOWED_DATASET_EXTENSIONS,
    ALLOWED_MODEL_EXTENSIONS,
    EphemeralTokenManager,
    TokenRecord,
    generate_session_token,
    inspect_and_authorize_artifact,
    is_loopback_host,
    validate_scoped_path,
    validate_upload_filename,
    validate_upload_size,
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
        cands = [str(fw) for fw in data.get("candidate_frameworks") or []]
        if cands and not data.get("inferred_framework"):
            data["inferred_framework"] = cands[0]
        data["resolved_path"] = str(scoped)
        return data

    def _resolve_upload_dir(self, kind: str) -> Path:
        root_dir = self.config.approved_directories[0]
        scoped = validate_scoped_path(
            root_dir / self.config.upload_subdir / kind,
            approved_roots=self.config.approved_directories,
            must_exist=False,
            field_name=f"upload_{kind}_dir",
        )
        scoped.mkdir(parents=True, exist_ok=True)
        return scoped

    def save_uploaded_model(
        self,
        *,
        filename: str,
        content: bytes,
        overwrite: bool = False,
    ) -> AgentUploadModelResponse:
        """Validate and store a browser-selected model strictly inside approved workspace."""
        if len(content) == 0:
            raise ValidationError("Uploaded model file is empty (0 bytes).")
        max_bytes = self.config.max_model_size_mb * 1024 * 1024
        validate_upload_size(len(content), max_bytes=max_bytes)
        safe_name = validate_upload_filename(filename, allowed_extensions=ALLOWED_MODEL_EXTENSIONS)
        dest_dir = self._resolve_upload_dir("models")
        existing_matches = [
            p
            for p in dest_dir.iterdir()
            if p.is_file() and (p.name == safe_name or p.name.endswith(f"_{safe_name}"))
        ]
        if existing_matches and not overwrite:
            raise ValidationError(
                f"A local model file named '{safe_name}' already exists in the approved "
                "workspace. Rename the file or confirm replacement explicitly.",
                context={"duplicate_filename": safe_name, "code": "duplicate_filename"},
            )

        dest_path = dest_dir / f"{uuid4().hex[:8]}_{safe_name}"
        dest_path.write_bytes(content)
        try:
            insp = self.inspect_local_model(str(dest_path))
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

        if overwrite:
            for old_path in existing_matches:
                if old_path != dest_path:
                    old_path.unlink(missing_ok=True)

        sha_prefix = hashlib.sha256(content).hexdigest()[:16]
        cands = [str(fw) for fw in insp.get("candidate_frameworks") or []]
        missing = [str(m) for m in insp.get("missing_dependencies") or []]
        inferred_fw = str(insp.get("inferred_framework") or (cands[0] if cands else "unknown"))
        self._record_log(
            "info",
            "Saved local uploaded model inside approved workspace",
            {"filename": safe_name, "size_bytes": len(content), "sha256_prefix": sha_prefix},
        )
        return AgentUploadModelResponse(
            resolved_path=str(dest_path),
            filename=filename,
            sanitized_filename=safe_name,
            size_bytes=len(content),
            detected_format=str(insp.get("detected_format") or "unknown"),
            inferred_framework=inferred_fw,
            candidate_frameworks=cands,
            missing_dependencies=missing,
            requires_trust_opt_in=bool(insp.get("requires_trust_opt_in", True)),
            sha256_prefix=sha_prefix,
            warnings=[str(w) for w in insp.get("warnings") or []],
            overwritten=bool(existing_matches and overwrite),
        )

    def _extract_dataset_preview(
        self,
        dataset_path: Path,
        *,
        domain: str,
        target_column: str | None,
        text_column: str | None,
        timestamp_column: str | None,
    ) -> list[dict[str, Any]]:
        """Extract at most 5 JSON-finite preview rows without storing raw rows in DB."""
        from metriva.cli.loaders import load_domain_dataset, load_tabular_dataset

        preview: list[dict[str, Any]] = []
        try:
            if domain == "tabular" and dataset_path.suffix.lower() not in {".npz", ".npy"}:
                loaded = load_tabular_dataset(
                    dataset_path, target_column=target_column, sample_size=5, allow_empty=True
                )
                X_val = loaded.X
                y_val = loaded.y
                cols = list(loaded.feature_names)[:8]
                if hasattr(X_val, "iloc"):
                    for i in range(min(5, len(X_val))):
                        row_dict: dict[str, Any] = {
                            c: self._json_safe_cell(X_val.iloc[i][c]) for c in cols
                        }
                        if y_val is not None and target_column:
                            row_dict[target_column] = self._json_safe_cell(y_val.iloc[i])
                        preview.append(row_dict)
                else:
                    arr = X_val
                    for i in range(min(5, len(arr))):
                        row_dict = {
                            cols[j] if j < len(cols) else f"f{j}": self._json_safe_cell(arr[i][j])
                            for j in range(min(len(arr[i]), len(cols) or len(arr[i])))
                        }
                        if y_val is not None and target_column and i < len(y_val):
                            row_dict[target_column] = self._json_safe_cell(y_val[i])
                        preview.append(row_dict)
            else:
                dom = load_domain_dataset(
                    dataset_path,
                    domain=domain,
                    target_column=target_column,
                    text_column=text_column,
                    timestamp_column=timestamp_column,
                    sample_size=5,
                    allow_empty=True,
                )
                if isinstance(dom.X, list):
                    for i, item in enumerate(dom.X[:5]):
                        row_d: dict[str, Any] = {
                            "sample": self._json_safe_cell(
                                item if not isinstance(item, (list, dict)) else str(item)[:120]
                            )
                        }
                        if dom.y is not None and i < len(dom.y):
                            row_d["target"] = self._json_safe_cell(dom.y[i])
                        preview.append(row_d)
        except Exception:
            return []
        return preview

    @staticmethod
    def _json_safe_cell(val: Any) -> Any:
        if val is None or isinstance(val, (bool, str, int)):
            return val
        if isinstance(val, float):
            return val if math.isfinite(val) else None
        item_fn = getattr(val, "item", None)
        if callable(item_fn):
            return LocalAgentExecutor._json_safe_cell(item_fn())
        return str(val)[:120]

    def save_uploaded_dataset(
        self,
        *,
        filename: str,
        content: bytes,
        domain: str = "tabular",
        target_column: str | None = None,
        text_column: str | None = None,
        timestamp_column: str | None = None,
        overwrite: bool = False,
    ) -> AgentUploadDatasetResponse:
        """Validate and store a browser-selected dataset strictly inside approved workspace."""
        if len(content) == 0:
            raise ValidationError("Uploaded dataset file is empty (0 bytes).")
        max_bytes = self.config.max_dataset_size_mb * 1024 * 1024
        validate_upload_size(len(content), max_bytes=max_bytes)
        safe_name = validate_upload_filename(
            filename, allowed_extensions=ALLOWED_DATASET_EXTENSIONS
        )
        dest_dir = self._resolve_upload_dir("datasets")
        existing_matches = [
            p
            for p in dest_dir.iterdir()
            if p.is_file() and (p.name == safe_name or p.name.endswith(f"_{safe_name}"))
        ]
        if existing_matches and not overwrite:
            raise ValidationError(
                f"A local dataset file named '{safe_name}' already exists in the approved "
                "workspace. Rename the file or confirm replacement explicitly.",
                context={"duplicate_filename": safe_name, "code": "duplicate_filename"},
            )

        dest_path = dest_dir / f"{uuid4().hex[:8]}_{safe_name}"
        dest_path.write_bytes(content)
        try:
            profile = self.inspect_local_dataset(
                dataset_path=str(dest_path),
                domain=domain,
                target_column=target_column,
                text_column=text_column,
                timestamp_column=timestamp_column,
            )
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

        if overwrite:
            for old_path in existing_matches:
                if old_path != dest_path:
                    old_path.unlink(missing_ok=True)

        preview_rows = self._extract_dataset_preview(
            dest_path,
            domain=domain,
            target_column=target_column,
            text_column=text_column,
            timestamp_column=timestamp_column,
        )
        self._record_log(
            "info",
            "Saved local uploaded dataset inside approved workspace",
            {"filename": safe_name, "domain": domain, "size_bytes": len(content)},
        )
        return AgentUploadDatasetResponse(
            resolved_path=str(dest_path),
            filename=filename,
            sanitized_filename=safe_name,
            domain=str(profile.get("domain") or domain),
            dataset_format=str(profile.get("dataset_format") or dest_path.suffix.lstrip(".")),
            size_bytes=len(content),
            row_count=profile.get("row_count"),
            feature_count=profile.get("feature_count"),
            feature_names=[str(f) for f in profile.get("feature_names") or []],
            timestamp_column=profile.get("timestamp_column"),
            preview_rows=preview_rows,
            warnings=[str(w) for w in profile.get("warnings") or []],
            overwritten=bool(existing_matches and overwrite),
        )

    def _load_agent_model_artifact(self, model_path: Path, *, trust_model: bool) -> Any:
        """Load any supported artifact format cleanly via adapters with trust & extra checks."""
        from metriva.cli.loaders import load_model_for_cli
        from metriva.sdk import inspect_model_artifact, load_model

        inspection = inspect_model_artifact(model_path)
        fmt = inspection.detected_format
        if fmt in {ArtifactFormat.ONNX, ArtifactFormat.JOBLIB, ArtifactFormat.PICKLE}:
            return load_model_for_cli(model_path, trust_model=trust_model)

        if inspection.requires_trust_opt_in and not trust_model:
            raise SecurityError(
                f"Refusing automatic deserialization of '{model_path.name}' "
                f"(format={fmt.value}). Explicit `trust_model=True` confirmation is required.",
                context={"format": fmt.value, "requires_trust_opt_in": True},
            )

        try:
            if fmt == ArtifactFormat.TORCH_CHECKPOINT:
                if importlib.util.find_spec("torch") is None:
                    raise MissingDependencyError("pytorch", ["torch"], install_extra="pytorch")
                torch = importlib.import_module("torch")
                try:
                    loaded_obj = torch.jit.load(str(model_path), map_location="cpu")
                except Exception:
                    loaded_obj = torch.load(str(model_path), map_location="cpu", weights_only=False)
                if not isinstance(loaded_obj, torch.nn.Module):
                    raise ModelLoadError(
                        f"PyTorch file '{model_path.name}' is not a full torch.nn.Module or "
                        "TorchScript module (raw state_dict dictionaries require model code).",
                        context={"format": fmt.value},
                    )
                return load_model(loaded_obj, model_ref=model_path)

            if fmt in {ArtifactFormat.HDF5, ArtifactFormat.KERAS}:
                has_tf = importlib.util.find_spec("tensorflow") is not None
                has_keras = importlib.util.find_spec("keras") is not None
                if not has_tf and not has_keras:
                    raise MissingDependencyError(
                        "tensorflow", ["tensorflow"], install_extra="tensorflow"
                    )
                keras_mod = (
                    importlib.import_module("tensorflow.keras.models")
                    if has_tf
                    else importlib.import_module("keras.models")
                )
                loaded_obj = keras_mod.load_model(str(model_path))
                return load_model(loaded_obj, model_ref=model_path)

            if fmt in {ArtifactFormat.XGBOOST_JSON, ArtifactFormat.XGBOOST_UBJ}:
                if importlib.util.find_spec("xgboost") is None:
                    raise MissingDependencyError("xgboost", ["xgboost"], install_extra="xgboost")
                xgb = importlib.import_module("xgboost")
                booster = xgb.Booster()
                booster.load_model(str(model_path))
                return load_model(booster, model_ref=model_path)

            if fmt == ArtifactFormat.LIGHTGBM_TEXT:
                if importlib.util.find_spec("lightgbm") is None:
                    raise MissingDependencyError("lightgbm", ["lightgbm"], install_extra="lightgbm")
                lgb = importlib.import_module("lightgbm")
                booster = lgb.Booster(model_file=str(model_path))
                return load_model(booster, model_ref=model_path)
        except (SecurityError, MissingDependencyError, ModelLoadError, UnsupportedModelError):
            raise
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load '{model_path.name}' ({fmt.value}): {exc}",
                context={"format": fmt.value, "path": str(model_path)},
                cause=exc,
            ) from exc

        return load_model_for_cli(model_path, trust_model=trust_model)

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
        if domain == "tabular" and scoped.suffix.lower() not in {".npz", ".npy"}:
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

    def _build_prep_config_from_payload(
        self,
        *,
        domain: str,
        mode: str,
        target_column: str | None,
        time_column: str | None,
        approved_step_ids: list[str] | None = None,
        rejected_step_ids: list[str] | None = None,
        overrides: dict[str, Any] | None = None,
        export_dir: Path | None = None,
        export_format: str | None = None,
    ) -> PreparationConfig:
        raw_cfg: dict[str, Any] = dict(overrides or {})
        raw_cfg.setdefault("domain", domain)
        raw_cfg.setdefault("mode", PreparationMode(mode.lower().strip()))
        if target_column is not None:
            raw_cfg["target_column"] = target_column
        if time_column is not None:
            raw_cfg["time_column"] = time_column
        if approved_step_ids is not None:
            existing = list(raw_cfg.get("approved_step_ids") or [])
            raw_cfg["approved_step_ids"] = list(dict.fromkeys([*existing, *approved_step_ids]))
        if rejected_step_ids is not None:
            existing_rej = list(raw_cfg.get("rejected_step_ids") or [])
            raw_cfg["rejected_step_ids"] = list(dict.fromkeys([*existing_rej, *rejected_step_ids]))
        if export_dir is not None:
            raw_cfg["export_dir"] = str(export_dir)
        if export_format is not None:
            raw_cfg["export_format"] = export_format
        return PreparationConfig.model_validate(raw_cfg)

    def _load_model_or_meta_for_prep(
        self,
        model_path: str | None,
        *,
        trust_model: bool,
    ) -> tuple[Any | None, dict[str, Any] | None]:
        if not model_path:
            return None, None
        scoped_mp = validate_scoped_path(
            model_path,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=True,
            field_name="model_path",
        )
        trust = trust_model or self.config.trust_pickle_default
        insp_info = inspect_and_authorize_artifact(
            scoped_mp,
            trust_model=trust,
            max_size_bytes=self.config.max_model_size_mb * 1024 * 1024,
        )
        if trust or not insp_info.requires_trust_opt_in:
            try:
                adapter = self._load_agent_model_artifact(scoped_mp, trust_model=trust)
                return adapter, None
            except Exception:
                pass
        cands = list(insp_info.candidate_frameworks or [])
        return None, {
            "framework": str(cands[0].value if hasattr(cands[0], "value") else cands[0])
            if cands
            else "unknown",
            "model_class": scoped_mp.stem,
        }

    def _load_raw_data_for_prep(
        self,
        scoped_ds: Path,
        *,
        domain: str,
        target_column: str | None,
        time_column: str | None,
    ) -> tuple[Any, Any, list[str] | None, str]:
        if domain == ModelDomain.TABULAR.value:
            raw = load_tabular_file_raw(scoped_ds)
            return raw["data"], raw.get("target"), None, str(raw["format"])
        from metriva.cli.loaders import load_domain_dataset

        dom_loaded = load_domain_dataset(
            scoped_ds,
            domain=domain,
            target_column=target_column,
            timestamp_column=time_column,
            allow_empty=True,
        )
        return (
            dom_loaded.X,
            dom_loaded.y,
            list(dom_loaded.feature_names) if dom_loaded.feature_names else None,
            "json",
        )

    def inspect_dataset_preparation(self, req: AgentPrepareInspectRequest) -> dict[str, Any]:
        """Inspect messy local dataset, model compatibility, and safe vs gated repair steps."""
        scoped_ds = validate_scoped_path(
            req.dataset_path,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=None if req.domain == "vision" else True,
            field_name="dataset_path",
        )
        raw_data, raw_target, feat_names, _fmt = self._load_raw_data_for_prep(
            scoped_ds,
            domain=req.domain,
            target_column=req.target_column,
            time_column=req.time_column,
        )
        adapter, model_meta = self._load_model_or_meta_for_prep(
            req.model_path, trust_model=req.trust_model
        )
        cfg = self._build_prep_config_from_payload(
            domain=req.domain,
            mode=req.mode,
            target_column=req.target_column,
            time_column=req.time_column,
            overrides=req.preparation_config,
        )
        result = DataPreparationEngine().inspect(
            raw_data,
            target=raw_target,
            feature_names=feat_names,
            config=cfg,
            model=adapter,
            model_metadata=model_meta,
        )
        return {
            "resolved_path": str(scoped_ds),
            "inspection": result.model_dump(mode="json"),
        }

    def apply_dataset_preparation(self, req: AgentPrepareApplyRequest) -> dict[str, Any]:
        """Run non-mutating preparation and save prepared dataset copy inside workspace."""
        scoped_ds = validate_scoped_path(
            req.dataset_path,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=None if req.domain == "vision" else True,
            field_name="dataset_path",
        )
        raw_data, raw_target, feat_names, detected_fmt = self._load_raw_data_for_prep(
            scoped_ds,
            domain=req.domain,
            target_column=req.target_column,
            time_column=req.time_column,
        )
        adapter, model_meta = self._load_model_or_meta_for_prep(
            req.model_path, trust_model=req.trust_model
        )
        export_dir = self._resolve_upload_dir("prepared")
        target_fmt = req.export_format or ("npz" if detected_fmt in {"npz", "npy"} else "csv")
        safe_stem = req.export_stem or f"{scoped_ds.stem}_prepared_{uuid4().hex[:6]}"
        cfg = self._build_prep_config_from_payload(
            domain=req.domain,
            mode=req.mode,
            target_column=req.target_column,
            time_column=req.time_column,
            approved_step_ids=req.approved_step_ids,
            rejected_step_ids=req.rejected_step_ids,
            overrides=req.preparation_config,
            export_dir=export_dir,
            export_format=target_fmt,
        )
        bundle = DataPreparationEngine().prepare(
            raw_data,
            target=raw_target,
            feature_names=feat_names,
            config=cfg,
            model=adapter,
            model_metadata=model_meta,
            export_stem=safe_stem,
        )
        exported_ds_path = bundle.outcome.exported_paths.get("dataset", "")
        exported_name = Path(exported_ds_path).name if exported_ds_path else ""
        return {
            "source_path": str(scoped_ds),
            "prepared_path": exported_ds_path,
            "prepared_filename": exported_name,
            "metadata_path": bundle.outcome.exported_paths.get("metadata", ""),
            "domain": req.domain,
            "dataset_format": target_fmt,
            "row_count": bundle.outcome.prepared_summary.row_count,
            "feature_count": len(bundle.feature_columns),
            "feature_names": list(bundle.feature_columns),
            "target_column": bundle.target_column,
            "outcome": bundle.outcome.model_dump(mode="json"),
        }

    def resolve_prepared_export_file(self, filename: str) -> Path:
        """Resolve an exported prepared file strictly inside the approved workspace."""
        if not filename or Path(filename).name != filename or ".." in filename:
            raise SecurityError("Invalid prepared export filename.")
        prep_dir = self._resolve_upload_dir("prepared")
        return validate_scoped_path(
            prep_dir / filename,
            approved_roots=self.config.approved_directories,
            must_exist=True,
            expect_file=True,
            field_name="filename",
        )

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
            adapter = self._load_agent_model_artifact(model_path, trust_model=trust)

            prep_bundle = None
            if (
                req.domain == ModelDomain.TABULAR.value
                and dataset_path.suffix.lower() not in {".npz", ".npy"}
                and not (req.auto_prepare or req.preparation_config is not None)
            ):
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
            elif req.domain == ModelDomain.TABULAR.value and (
                req.auto_prepare or req.preparation_config is not None
            ):
                raw_loaded = load_tabular_file_raw(dataset_path)
                prep_cfg = self._build_prep_config_from_payload(
                    domain=req.domain,
                    mode=str((req.preparation_config or {}).get("mode") or "assisted"),
                    target_column=req.target_column,
                    time_column=req.timestamp_column,
                    overrides=req.preparation_config,
                )
                prep_engine = DataPreparationEngine()
                compat_pre = prep_engine.check_compatibility(
                    data=raw_loaded["data"],
                    model=adapter,
                    target=raw_loaded.get("target"),
                    config=prep_cfg,
                )
                if compat_pre.status.value == "incompatible":
                    reason = "; ".join(compat_pre.blocking_reasons) or compat_pre.summary
                    raise ValidationError(reason)
                prep_bundle = prep_engine.prepare(
                    raw_loaded["data"],
                    target=raw_loaded.get("target"),
                    config=prep_cfg,
                    model=adapter,
                )
                X_in = prep_bundle.train_features
                y_in = prep_bundle.train_target
                X_cur = None
                y_cur = None
                feat_names = (
                    tuple(prep_bundle.feature_columns) if prep_bundle.feature_columns else None
                )
                ts_col = None
                ts_vals = None
                cur_ts_vals = None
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

            if prep_bundle is not None:
                report = report.model_copy(
                    update={
                        "preparation_outcome": prep_bundle.outcome,
                        "compatibility_report": prep_bundle.outcome.compatibility_after,
                    }
                )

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
            detail = ErrorRecoveryTranslator.translate(exc)
            safe_err = redact_sensitive_text(detail.what_happened)
            _LOGGER.error("Local Agent audit job failed: %s", safe_err)
            existing = self.repo.get_audit(audit_id)
            if existing is not None:
                self.repo.save_audit(
                    existing.model_copy(
                        update={
                            "status": JobLifecycleStatus.FAILED,
                            "current_stage": "failed",
                            "error_message": f"{safe_err} ({detail.recommended_action})",
                            "summary": {
                                **(existing.summary or {}),
                                "actionable_error": detail.model_dump(mode="json"),
                            },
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
                req.model_names[idx] if req.model_names and idx < len(req.model_names) else mp.stem
            )
            resolved_models.append((label, mp))

        from metriva.cli.loaders import load_tabular_dataset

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
            name: self._load_agent_model_artifact(path, trust_model=trust)
            for name, path in resolved_models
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
