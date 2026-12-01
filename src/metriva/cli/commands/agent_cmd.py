"""CLI commands for managing and starting the local-first MetrivaAI Local Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.security import generate_session_token
from metriva.storage import SQLiteMetadataRepository

agent_app = typer.Typer(
    help="Start and manage the local-first MetrivaAI Local Agent for the Web Platform."
)


@agent_app.command("start")
def agent_start(
    ctx: typer.Context,
    host: Annotated[
        str, typer.Option("--host", help="Loopback bind host (default: 127.0.0.1).")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Local port to bind.")] = 8765,
    workspace: Annotated[
        list[Path] | None,
        typer.Option("--workspace", "-w", help="Approved local directories (repeatable)."),
    ] = None,
    pairing_secret: Annotated[
        str | None,
        typer.Option("--pairing-secret", help="Explicit pairing secret (generated if omitted)."),
    ] = None,
    trust_pickle: Annotated[
        bool,
        typer.Option("--trust-pickle", help="Allow trusted pickle/joblib execution by default."),
    ] = False,
) -> None:
    """Start the authenticated localhost MetrivaAI Local Agent server."""
    state: CLIState = ctx.obj
    fmt = resolve_format(None, state)
    try:
        from metriva.local_agent import LocalAgentConfig, run_local_agent_server

        roots = workspace if workspace else [Path.cwd().resolve()]
        secret = pairing_secret or generate_session_token(24)
        cfg = LocalAgentConfig(
            host=host,
            port=port,
            approved_directories=roots,
            trust_pickle_default=trust_pickle,
        )
        typer.echo(
            f"Starting MetrivaAI Local Agent on http://{cfg.host}:{cfg.port} "
            f"(local-only, approved_roots={len(cfg.approved_directories)})"
        )
        typer.echo(f"Pairing Secret (enter in Web Platform once): {secret}")
        run_local_agent_server(cfg, pairing_secret=secret)
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@agent_app.command("status")
def agent_status(
    ctx: typer.Context,
    db_path: Annotated[
        Path, typer.Option("--db", help="Path to local agent/web SQLite database.")
    ] = Path(".metriva/agent_state.db"),
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json.")
    ] = None,
) -> None:
    """Inspect local agent configuration and registered agent status without network calls."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        from metriva.local_agent import LocalAgentConfig

        cfg = LocalAgentConfig(storage_db_path=db_path)
        repo = SQLiteMetadataRepository(db_path)
        agents = repo.list_agents()
        payload = {
            "local_only_default": True,
            "telemetry_enabled": cfg.telemetry_enabled,
            "default_bind": f"{cfg.host}:{cfg.port}",
            "approved_directories": [str(p) for p in cfg.approved_directories],
            "registered_agents": [a.model_dump(mode="json") for a in agents],
        }
        repo.close()
        emit_rendered_output(payload, fmt=fmt, state=state, title="MetrivaAI Local Agent Status")
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@agent_app.command("pair")
def agent_pair_info(
    ctx: typer.Context,
    ttl_seconds: Annotated[
        int, typer.Option("--ttl", help="Token lifetime in seconds.")
    ] = 3600,
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json.")
    ] = None,
) -> None:
    """Generate a pairing secret & verify ephemeral SHA-256 token issuance locally."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        from metriva.local_agent import LocalAgentConfig, LocalAgentExecutor

        cfg = LocalAgentConfig(
            storage_db_path=Path(":memory:"),
            token_ttl_seconds=ttl_seconds,
        )
        ex = LocalAgentExecutor(config=cfg)
        payload = {
            "agent_id": ex.agent_id,
            "bind_url": f"http://{cfg.host}:{cfg.port}",
            "pairing_secret": ex.pairing_secret,
            "token_ttl_seconds": cfg.token_ttl_seconds,
            "approved_directories": [str(p) for p in cfg.approved_directories],
        }
        ex.shutdown()
        emit_rendered_output(payload, fmt=fmt, state=state, title="MetrivaAI Local Agent Pairing")
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["agent_app"]
