"""FastAPI HTTP server exposing the authenticated localhost MetrivaAI Local Agent."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from metriva.core.exceptions import MetrivaError, SecurityError, ValidationError
from metriva.local_agent.config import LocalAgentConfig
from metriva.local_agent.contracts import (
    AgentAuditSubmitRequest,
    AgentCompareSubmitRequest,
    AgentHeartbeatRequest,
    AgentInspectDatasetRequest,
    AgentInspectModelRequest,
    AgentPairRequest,
    AgentPrepareApplyRequest,
    AgentPrepareInspectRequest,
)
from metriva.local_agent.executor import LocalAgentExecutor
from metriva.security import (
    expand_loopback_origins,
    validate_host_header,
    validate_origin_header,
    validate_sec_fetch_site,
)


def create_local_agent_app(
    executor: LocalAgentExecutor | None = None,
    *,
    config: LocalAgentConfig | None = None,
) -> Any:
    """Build a hardened FastAPI ASGI application for the localhost Local Agent."""
    if importlib.util.find_spec("fastapi") is None:
        raise MetrivaError(
            "FastAPI is required to run the Local Agent server. Install with `pip install "
            '"metriva-ai[web]"`.'
        )

    fastapi = importlib.import_module("fastapi")
    cors = importlib.import_module("fastapi.middleware.cors")
    responses = importlib.import_module("fastapi.responses")
    base_mw = importlib.import_module("starlette.middleware.base")
    FastAPI = fastapi.FastAPI
    File = fastapi.File
    Form = fastapi.Form
    Header = fastapi.Header
    CORSMiddleware = cors.CORSMiddleware
    JSONResponse = responses.JSONResponse
    Response = responses.Response
    BaseHTTPMiddleware = base_mw.BaseHTTPMiddleware

    active_exec = executor or LocalAgentExecutor(config=config)
    cfg = active_exec.config

    app = FastAPI(
        title="MetrivaAI Local Agent",
        version=active_exec.version().agent_version,
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.executor = active_exec

    allowed_hosts = list(dict.fromkeys([*cfg.allowed_hosts, cfg.host]))
    allowed_origins = expand_loopback_origins(cfg.allowed_origins)

    async def security_header_guard(request: Any, call_next: Any) -> Any:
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

    app.add_middleware(BaseHTTPMiddleware, dispatch=security_header_guard)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    async def _sec_err(_request: Any, exc: SecurityError) -> Any:
        msg_l = exc.message.lower()
        status_code = 401 if ("token" in msg_l or "authorization" in msg_l) else 403
        return JSONResponse(status_code=status_code, content=exc.to_dict())

    async def _val_err(_request: Any, exc: ValidationError) -> Any:
        code = 409 if exc.context.get("code") == "duplicate_filename" else 422
        return JSONResponse(status_code=code, content=exc.to_dict())

    async def _metriva_err(_request: Any, exc: MetrivaError) -> Any:
        return JSONResponse(status_code=400, content=exc.to_dict())

    app.add_exception_handler(SecurityError, _sec_err)
    app.add_exception_handler(ValidationError, _val_err)
    app.add_exception_handler(MetrivaError, _metriva_err)

    upload_file_param = File(...)

    def _require_auth(authorization: str | None) -> None:
        active_exec.authenticate_header(authorization)

    def get_health() -> Any:
        return active_exec.health().model_dump(mode="json")

    def get_version() -> Any:
        return active_exec.version().model_dump(mode="json")

    def post_pair(body: AgentPairRequest) -> Any:
        return active_exec.pair(body).model_dump(mode="json")

    def post_heartbeat(
        _body: AgentHeartbeatRequest | None = None,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        return active_exec.heartbeat().model_dump(mode="json")

    def post_inspect_model(
        body: AgentInspectModelRequest,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        return active_exec.inspect_local_model(body.model_path)

    async def post_upload_model(
        file: Any = upload_file_param,
        overwrite: bool = Form(default=False),
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        data = await file.read()
        return active_exec.save_uploaded_model(
            filename=str(file.filename or ""),
            content=data,
            overwrite=overwrite,
        ).model_dump(mode="json")

    async def post_upload_dataset(
        file: Any = upload_file_param,
        domain: str = Form(default="tabular"),
        target_column: str | None = Form(default=None),
        text_column: str | None = Form(default=None),
        timestamp_column: str | None = Form(default=None),
        overwrite: bool = Form(default=False),
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        data = await file.read()
        return active_exec.save_uploaded_dataset(
            filename=str(file.filename or ""),
            content=data,
            domain=domain,
            target_column=target_column,
            text_column=text_column,
            timestamp_column=timestamp_column,
            overwrite=overwrite,
        ).model_dump(mode="json")

    def post_inspect_dataset(
        body: AgentInspectDatasetRequest,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        return active_exec.inspect_local_dataset(
            dataset_path=body.dataset_path,
            domain=body.domain,
            target_column=body.target_column,
            text_column=body.text_column,
            timestamp_column=body.timestamp_column,
        )

    def post_prepare_inspect(
        body: AgentPrepareInspectRequest,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        return active_exec.inspect_dataset_preparation(body)

    def post_prepare_apply(
        body: AgentPrepareApplyRequest,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        return active_exec.apply_dataset_preparation(body)

    def get_prepared_export(
        filename: str,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        target_path = active_exec.resolve_prepared_export_file(filename)
        suffix = target_path.suffix.lower()
        media_type = (
            "text/csv"
            if suffix == ".csv"
            else "application/json"
            if suffix == ".json"
            else "application/octet-stream"
        )
        return Response(
            content=target_path.read_bytes(),
            media_type=media_type,
            headers={
                "X-Content-Type-Options": "nosniff",
                "Content-Disposition": f'attachment; filename="{target_path.name}"',
            },
        )

    def post_audit(
        body: AgentAuditSubmitRequest,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        return active_exec.submit_audit(body).model_dump(mode="json")

    def get_audit(
        audit_id: str,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        res = active_exec.get_job_result(audit_id)
        if res is None:
            return JSONResponse(status_code=404, content={"detail": "Audit job not found."})
        return res.model_dump(mode="json")

    def get_audit_status(
        audit_id: str,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        st = active_exec.get_job_status(audit_id)
        if st is None:
            return JSONResponse(status_code=404, content={"detail": "Audit job not found."})
        return st.model_dump(mode="json")

    def post_cancel_audit(
        audit_id: str,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        st = active_exec.cancel_job(audit_id)
        if st is None:
            return JSONResponse(status_code=404, content={"detail": "Audit job not found."})
        return st.model_dump(mode="json")

    def post_comparison(
        body: AgentCompareSubmitRequest,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        rec = active_exec.submit_comparison(body)
        return rec.model_dump(mode="json")

    def post_revoke_tokens(
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        count = active_exec.revoke_tokens()
        return {"revoked": True, "revoked_count": count}

    def get_logs(
        limit: int = 100,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _require_auth(authorization)
        return {"logs": active_exec.get_logs(limit=limit)}

    app.add_api_route("/health", get_health, methods=["GET"])
    app.add_api_route("/version", get_version, methods=["GET"])
    app.add_api_route("/pair", post_pair, methods=["POST"])
    app.add_api_route("/heartbeat", post_heartbeat, methods=["POST"])
    app.add_api_route("/inspect/model", post_inspect_model, methods=["POST"])
    app.add_api_route("/inspect/dataset", post_inspect_dataset, methods=["POST"])
    app.add_api_route("/prepare/inspect", post_prepare_inspect, methods=["POST"])
    app.add_api_route("/prepare/apply", post_prepare_apply, methods=["POST"])
    app.add_api_route("/prepare/export/{filename}", get_prepared_export, methods=["GET"])
    app.add_api_route("/upload/model", post_upload_model, methods=["POST"], status_code=201)
    app.add_api_route("/upload/dataset", post_upload_dataset, methods=["POST"], status_code=201)
    app.add_api_route("/audits", post_audit, methods=["POST"], status_code=202)
    app.add_api_route("/audits/{audit_id}", get_audit, methods=["GET"])
    app.add_api_route("/audits/{audit_id}/status", get_audit_status, methods=["GET"])
    app.add_api_route("/audits/{audit_id}/cancel", post_cancel_audit, methods=["POST"])
    app.add_api_route("/comparisons", post_comparison, methods=["POST"], status_code=202)
    app.add_api_route("/tokens/revoke", post_revoke_tokens, methods=["POST"])
    app.add_api_route("/logs", get_logs, methods=["GET"])

    return app


def run_local_agent_server(
    config: LocalAgentConfig | None = None,
    *,
    pairing_secret: str | None = None,
) -> None:
    """Start Uvicorn for the localhost-bound MetrivaAI Local Agent."""
    if importlib.util.find_spec("uvicorn") is None:
        raise MetrivaError(
            "Uvicorn is required to serve the Local Agent. Install with `pip install "
            '"metriva-ai[web]"`.'
        )
    uvicorn = importlib.import_module("uvicorn")
    executor = LocalAgentExecutor(config=config, pairing_secret=pairing_secret)
    app = create_local_agent_app(executor)
    try:
        uvicorn.run(app, host=executor.config.host, port=executor.config.port, log_level="info")
    finally:
        executor.shutdown()


__all__ = ["create_local_agent_app", "run_local_agent_server"]
