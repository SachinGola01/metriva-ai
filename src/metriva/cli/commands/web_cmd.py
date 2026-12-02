"""CLI command (`metriva web start`) to launch the MetrivaAI Web Platform API server."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Annotated

import typer

from metriva.cli.output import CLIState, handle_cli_exception, resolve_format
from metriva.core.exceptions import MetrivaError
from metriva.storage import WebExecutionMode

web_app = typer.Typer(
    help="Start the MetrivaAI Web Platform API server (local-first by default)."
)


@web_app.command("start")
def web_start(
    ctx: typer.Context,
    host: Annotated[
        str, typer.Option("--host", help="Bind host (default: 127.0.0.1).")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="HTTP port to bind.")] = 8000,
    allow_server_execution: Annotated[
        bool,
        typer.Option(
            "--allow-server-execution",
            help="Explicitly allow optional server-side uploads/execution alongside Local-First.",
        ),
    ] = False,
    frontend_dist: Annotated[
        Path | None,
        typer.Option("--frontend-dist", help="Optional built Vite frontend dist directory."),
    ] = None,
) -> None:
    """Launch the FastAPI Web Backend (`uvicorn`) serving `/api/v1`."""
    state: CLIState = ctx.obj
    fmt = resolve_format(None, state)
    try:
        has_web = (
            importlib.util.find_spec("fastapi") is not None
            and importlib.util.find_spec("uvicorn") is not None
        )
        if not has_web:
            raise MetrivaError(
                'Web Platform dependencies missing. Install with `pip install "metriva-ai[web]"`.'
            )
        repo_root: Path | None = None
        if importlib.util.find_spec("web") is None:
            for candidate in (Path.cwd().resolve(), Path(__file__).resolve().parents[4]):
                if (candidate / "web" / "backend" / "app" / "__init__.py").is_file():
                    if str(candidate) not in sys.path:
                        sys.path.insert(0, str(candidate))
                    repo_root = candidate
                    break

        backend_mod = importlib.import_module("web.backend.app")
        uvicorn = importlib.import_module("uvicorn")

        settings = backend_mod.BackendSettings(
            host=host,
            port=port,
            default_execution_mode=WebExecutionMode.LOCAL_FIRST,
            allow_server_execution=allow_server_execution,
        )
        cwd_dist = Path("web/frontend/dist")
        pkg_dist = (repo_root / "web" / "frontend" / "dist") if repo_root else None
        fallback_dist = pkg_dist if pkg_dist and pkg_dist.is_dir() else None
        dist_dir = frontend_dist or (cwd_dist if cwd_dist.is_dir() else fallback_dist)
        asgi_app = backend_mod.create_backend_app(settings, frontend_dist_dir=dist_dir)
        typer.echo(
            f"Starting MetrivaAI Web Platform API on http://{host}:{port} "
            f"(default_mode=local_first, server_execution={allow_server_execution})"
        )
        uvicorn.run(asgi_app, host=host, port=port, log_level="info")
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["web_app"]
