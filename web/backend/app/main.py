"""FastAPI Web Platform Backend entry point mounted at `/api/v1`."""

from __future__ import annotations

import importlib
import importlib.util
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from metriva._version import __version__
from metriva.core.exceptions import (
    ConfigurationError,
    MetrivaError,
    SecurityError,
    StorageError,
    ValidationError,
)
from metriva.local_agent import LocalAgentExecutor
from metriva.security import (
    expand_loopback_origins,
    validate_host_header,
    validate_origin_header,
    validate_sec_fetch_site,
)
from metriva.storage import MetadataRepository
from web.backend.app.config import BackendSettings
from web.backend.app.schemas import (
    CreateAuditRequest,
    CreateComparisonRequest,
    CreateDatasetRequest,
    CreateModelRequest,
    HeartbeatAgentRequest,
    PaginatedAuditsResponse,
    PaginatedDatasetsResponse,
    PaginatedModelsResponse,
    PrepareApplyRequest,
    PrepareInspectRequest,
    RegisterAgentRequest,
)
from web.backend.app.services import WebPlatformService


def create_backend_app(
    settings: BackendSettings | None = None,
    *,
    repository: MetadataRepository | None = None,
    local_agent_executor: LocalAgentExecutor | None = None,
    frontend_dist_dir: Path | None = None,
) -> Any:
    """Create the FastAPI ASGI app for MetrivaAI Web Platform API v1."""
    if importlib.util.find_spec("fastapi") is None:
        raise MetrivaError(
            'FastAPI is required for the Web Backend. Install with `pip install "metriva-ai[web]"`.'
        )

    fastapi = importlib.import_module("fastapi")
    cors = importlib.import_module("fastapi.middleware.cors")
    responses = importlib.import_module("fastapi.responses")
    base_mw = importlib.import_module("starlette.middleware.base")
    FastAPI = fastapi.FastAPI
    APIRouter = fastapi.APIRouter
    File = fastapi.File
    Form = fastapi.Form
    Query = fastapi.Query
    CORSMiddleware = cors.CORSMiddleware
    JSONResponse = responses.JSONResponse
    Response = responses.Response
    BaseHTTPMiddleware = base_mw.BaseHTTPMiddleware

    cfg = settings or BackendSettings()
    svc = WebPlatformService(
        cfg,
        repository=repository,
        local_agent_executor=local_agent_executor,
    )

    @asynccontextmanager
    async def _lifespan(_app: Any) -> Any:
        try:
            yield
        finally:
            svc.shutdown()

    app = FastAPI(
        title=cfg.api_title,
        version=cfg.api_version,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=_lifespan,
    )
    app.state.service = svc

    allowed_hosts = list(dict.fromkeys([*cfg.allowed_hosts, cfg.host]))
    allowed_origins = expand_loopback_origins(cfg.allowed_origins)

    async def origin_guard(request: Any, call_next: Any) -> Any:
        try:
            host = request.headers.get("host")
            validate_host_header(host, allowed_hosts=allowed_hosts)
            origin = request.headers.get("origin")
            if origin is not None:
                validate_origin_header(origin, allowed_origins=allowed_origins)
            validate_sec_fetch_site(
                request.headers.get("sec-fetch-site"),
                request.method,
                origin_header=origin,
                allowed_origins=allowed_origins,
                host_header=host,
            )
        except SecurityError as exc:
            return JSONResponse(status_code=403, content=exc.to_dict())
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=origin_guard)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    async def _sec_err(_request: Any, exc: SecurityError) -> Any:
        return JSONResponse(status_code=403, content=exc.to_dict())

    async def _val_err(_request: Any, exc: ValidationError) -> Any:
        return JSONResponse(status_code=422, content=exc.to_dict())

    async def _cfg_err(_request: Any, exc: ConfigurationError) -> Any:
        return JSONResponse(status_code=400, content=exc.to_dict())

    async def _store_err(_request: Any, exc: StorageError) -> Any:
        return JSONResponse(status_code=500, content=exc.to_dict())

    async def _metriva_err(_request: Any, exc: MetrivaError) -> Any:
        return JSONResponse(status_code=400, content=exc.to_dict())

    app.add_exception_handler(SecurityError, _sec_err)
    app.add_exception_handler(ValidationError, _val_err)
    app.add_exception_handler(ConfigurationError, _cfg_err)
    app.add_exception_handler(StorageError, _store_err)
    app.add_exception_handler(MetrivaError, _metriva_err)

    router = APIRouter(prefix="/api/v1")
    upload_file_param = File(...)

    def get_health() -> Any:
        return svc.health_payload()

    def get_version() -> Any:
        return svc.version_payload()

    def get_dashboard() -> Any:
        return svc.dashboard_overview().model_dump(mode="json")

    def get_settings() -> Any:
        return svc.settings_payload()

    def post_storage_cleanup() -> Any:
        return svc.cleanup_storage()

    def list_models(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Any:
        items, total = svc.repo.list_models(limit=limit, offset=offset)
        return PaginatedModelsResponse(
            items=items, total=total, limit=limit, offset=offset
        ).model_dump(mode="json")

    def create_model(body: CreateModelRequest) -> Any:
        return svc.register_model(body).model_dump(mode="json")

    async def upload_model(
        file: Any = upload_file_param,
        domain: str = Form(default="tabular"),
        trust_model: bool = Form(default=False),
    ) -> Any:
        data = await file.read()
        rec = svc.upload_server_model(
            filename=str(file.filename or "model.onnx"),
            content=data,
            domain=domain,
            trust_model=trust_model,
        )
        return rec.model_dump(mode="json")

    def get_model(model_id: str) -> Any:
        rec = svc.repo.get_model(model_id)
        if rec is None:
            return JSONResponse(status_code=404, content={"detail": "Model not found."})
        return rec.model_dump(mode="json")

    def delete_model(model_id: str) -> Any:
        deleted = svc.delete_model(model_id)
        if not deleted:
            return JSONResponse(status_code=404, content={"detail": "Model not found."})
        return {"deleted": True, "model_id": model_id}

    def list_datasets(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Any:
        items, total = svc.repo.list_datasets(limit=limit, offset=offset)
        return PaginatedDatasetsResponse(
            items=items, total=total, limit=limit, offset=offset
        ).model_dump(mode="json")

    def create_dataset(body: CreateDatasetRequest) -> Any:
        return svc.register_dataset(body).model_dump(mode="json")

    async def upload_dataset(
        file: Any = upload_file_param,
        domain: str = Form(default="tabular"),
        target_column: str | None = Form(default=None),
        timestamp_column: str | None = Form(default=None),
        text_column: str | None = Form(default=None),
    ) -> Any:
        data = await file.read()
        rec = svc.upload_server_dataset(
            filename=str(file.filename or "dataset.csv"),
            content=data,
            domain=domain,
            target_column=target_column,
            timestamp_column=timestamp_column,
            text_column=text_column,
        )
        return rec.model_dump(mode="json")

    def get_dataset(dataset_id: str) -> Any:
        rec = svc.repo.get_dataset(dataset_id)
        if rec is None:
            return JSONResponse(status_code=404, content={"detail": "Dataset not found."})
        return rec.model_dump(mode="json")

    def delete_dataset(dataset_id: str) -> Any:
        deleted = svc.delete_dataset(dataset_id)
        if not deleted:
            return JSONResponse(status_code=404, content={"detail": "Dataset not found."})
        return {"deleted": True, "dataset_id": dataset_id}

    def prepare_inspect_dataset(dataset_id: str, body: PrepareInspectRequest) -> Any:
        return svc.inspect_dataset_preparation(dataset_id, body)

    def prepare_apply_dataset(dataset_id: str, body: PrepareApplyRequest) -> Any:
        return svc.apply_dataset_preparation(dataset_id, body)

    def download_prepared_dataset(filename: str) -> Any:
        content, media_type = svc.download_prepared_dataset(filename)
        return Response(
            content=content,
            media_type=media_type,
            headers={
                "X-Content-Type-Options": "nosniff",
                "Content-Disposition": f'attachment; filename="{Path(filename).name}"',
            },
        )

    def create_audit(body: CreateAuditRequest) -> Any:
        return svc.start_audit(body).model_dump(mode="json")

    def list_audits(
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        status: str | None = Query(default=None),
        domain: str | None = Query(default=None),
        model_id: str | None = Query(default=None),
        search: str | None = Query(default=None),
    ) -> Any:
        items, total = svc.repo.list_audits(
            limit=limit,
            offset=offset,
            status=status,
            domain=domain,
            model_id=model_id,
            search=search,
        )
        return PaginatedAuditsResponse(
            items=items, total=total, limit=limit, offset=offset
        ).model_dump(mode="json")

    def get_audit(audit_id: str) -> Any:
        rec = svc.repo.get_audit(audit_id)
        if rec is None:
            return JSONResponse(status_code=404, content={"detail": "Audit not found."})
        return rec.model_dump(mode="json")

    def get_audit_status(audit_id: str) -> Any:
        st = svc.get_audit_status(audit_id)
        if st is None:
            return JSONResponse(status_code=404, content={"detail": "Audit not found."})
        return st.model_dump(mode="json")

    def cancel_audit(audit_id: str) -> Any:
        st = svc.cancel_audit(audit_id)
        if st is None:
            return JSONResponse(status_code=404, content={"detail": "Audit not found."})
        return st.model_dump(mode="json")

    def get_audit_report(audit_id: str) -> Any:
        rec = svc.repo.get_audit(audit_id)
        if rec is None:
            return JSONResponse(status_code=404, content={"detail": "Audit not found."})
        if rec.report_payload is None:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": f"Audit '{audit_id}' report not ready (status={rec.status.value})."
                },
            )
        return rec.report_payload

    def export_audit_report(audit_id: str, fmt: str) -> Any:
        content, media_type = svc.export_audit_report(audit_id, fmt)
        headers: dict[str, str] = {"X-Content-Type-Options": "nosniff"}
        if fmt.strip().lower() == "html":
            headers["Content-Security-Policy"] = (
                "default-src 'none'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; img-src data:; "
                "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
            )
        return Response(content=content, media_type=media_type, headers=headers)

    def create_comparison(body: CreateComparisonRequest) -> Any:
        return svc.run_comparison(body).model_dump(mode="json")

    def list_comparisons(
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Any:
        items, total = svc.repo.list_comparisons(limit=limit, offset=offset)
        return {
            "items": [c.model_dump(mode="json") for c in items],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    def get_comparison(comparison_id: str) -> Any:
        rec = svc.repo.get_comparison(comparison_id)
        if rec is None:
            return JSONResponse(status_code=404, content={"detail": "Comparison not found."})
        return rec.model_dump(mode="json")

    def get_agent_status() -> Any:
        return svc.agent_status().model_dump(mode="json")

    def get_agent_session() -> Any:
        return JSONResponse(
            content=svc.get_agent_upload_session().model_dump(mode="json"),
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    def post_agent_register(body: RegisterAgentRequest) -> Any:
        rec = svc.register_agent(body)
        return {
            "agent_id": rec.agent_id,
            "name": rec.name,
            "base_url": rec.base_url,
            "status": rec.status,
            "approved_roots": rec.approved_roots,
            "agent_version": rec.agent_version,
            "last_heartbeat_at": rec.last_heartbeat_at.isoformat(),
        }

    def post_agent_heartbeat(body: HeartbeatAgentRequest) -> Any:
        rec = svc.heartbeat_agent(body)
        return {
            "agent_id": rec.agent_id,
            "status": rec.status,
            "last_heartbeat_at": rec.last_heartbeat_at.isoformat(),
        }

    router.add_api_route("/health", get_health, methods=["GET"])
    router.add_api_route("/version", get_version, methods=["GET"])
    router.add_api_route("/dashboard", get_dashboard, methods=["GET"])
    router.add_api_route("/settings", get_settings, methods=["GET"])
    router.add_api_route("/storage/cleanup", post_storage_cleanup, methods=["POST"])

    router.add_api_route("/models", list_models, methods=["GET"])
    router.add_api_route("/models", create_model, methods=["POST"], status_code=201)
    router.add_api_route("/models/upload", upload_model, methods=["POST"], status_code=201)
    router.add_api_route("/models/{model_id}", get_model, methods=["GET"])
    router.add_api_route("/models/{model_id}", delete_model, methods=["DELETE"])

    router.add_api_route("/datasets", list_datasets, methods=["GET"])
    router.add_api_route("/datasets", create_dataset, methods=["POST"], status_code=201)
    router.add_api_route("/datasets/upload", upload_dataset, methods=["POST"], status_code=201)
    router.add_api_route("/datasets/{dataset_id}", get_dataset, methods=["GET"])
    router.add_api_route("/datasets/{dataset_id}", delete_dataset, methods=["DELETE"])
    router.add_api_route(
        "/datasets/{dataset_id}/prepare/inspect",
        prepare_inspect_dataset,
        methods=["POST"],
    )
    router.add_api_route(
        "/datasets/{dataset_id}/prepare/apply",
        prepare_apply_dataset,
        methods=["POST"],
    )
    router.add_api_route(
        "/datasets/prepared/{filename}/download",
        download_prepared_dataset,
        methods=["GET"],
    )

    router.add_api_route("/audits", create_audit, methods=["POST"], status_code=202)
    router.add_api_route("/audits", list_audits, methods=["GET"])
    router.add_api_route("/audits/{audit_id}", get_audit, methods=["GET"])
    router.add_api_route("/audits/{audit_id}/status", get_audit_status, methods=["GET"])
    router.add_api_route("/audits/{audit_id}/cancel", cancel_audit, methods=["POST"])
    router.add_api_route("/audits/{audit_id}/report", get_audit_report, methods=["GET"])
    router.add_api_route("/audits/{audit_id}/report/{fmt}", export_audit_report, methods=["GET"])

    router.add_api_route("/comparisons", create_comparison, methods=["POST"], status_code=201)
    router.add_api_route("/comparisons", list_comparisons, methods=["GET"])
    router.add_api_route("/comparisons/{comparison_id}", get_comparison, methods=["GET"])

    router.add_api_route("/agent/status", get_agent_status, methods=["GET"])
    router.add_api_route("/agent/session", get_agent_session, methods=["GET"])
    router.add_api_route("/agent/register", post_agent_register, methods=["POST"], status_code=201)
    router.add_api_route("/agent/heartbeat", post_agent_heartbeat, methods=["POST"])

    app.include_router(router)

    if frontend_dist_dir is not None and frontend_dist_dir.is_dir():
        staticfiles = importlib.import_module("fastapi.staticfiles")
        app.mount(
            "/",
            staticfiles.StaticFiles(directory=str(frontend_dist_dir), html=True),
            name="frontend",
        )

    _ = __version__
    return app


__all__ = ["create_backend_app"]
