"""Root Typer application entry point (`metriva = metriva.cli.main:app`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from metriva import __version__
from metriva.cli.commands import (
    advisor_cmd,
    agent_cmd,
    compare_cmd,
    config_cmd,
    data_cmd,
    deployment_cmd,
    doctor,
    health_cmd,
    model_cmd,
    report_cmd,
    web_cmd,
)
from metriva.cli.output import CLIState, handle_cli_exception
from metriva.reporting import ReportExportFormat, normalize_report_format

app = typer.Typer(
    name="metriva",
    help="MetrivaAI CLI — local-first ML model inspection, data quality, evaluation, and testing.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"metriva-ai {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show MetrivaAI version and exit.",
        ),
    ] = False,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional YAML/JSON configuration file path."),
    ] = None,
    format: Annotated[
        str,
        typer.Option("--format", help="Default terminal output format: human|json|html."),
    ] = "human",
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable verbose diagnostics."),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress stdout summary output."),
    ] = False,
    no_color: Annotated[
        bool,
        typer.Option("--no-color", help="Disable ANSI color sequences."),
    ] = False,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Global random seed override."),
    ] = None,
) -> None:
    """Configure shared MetrivaAI CLI runtime options."""
    _ = version
    fallback_state = CLIState(
        config_path=config,
        verbose=verbose,
        quiet=quiet,
        no_color=no_color,
        seed=seed,
    )
    try:
        resolved_fmt: ReportExportFormat = normalize_report_format(format)
    except Exception as exc:
        handle_cli_exception(exc, fmt=ReportExportFormat.HUMAN, state=fallback_state)
    ctx.obj = CLIState(
        config_path=config,
        output_format=resolved_fmt,
        verbose=verbose,
        quiet=quiet,
        no_color=no_color,
        seed=seed,
    )


app.add_typer(model_cmd.model_app, name="model")
app.add_typer(agent_cmd.agent_app, name="agent")
app.add_typer(web_cmd.web_app, name="web")
app.add_typer(deployment_cmd.deployment_app, name="deployment")
app.add_typer(compare_cmd.compare_app, name="compare")
app.add_typer(advisor_cmd.advisor_app, name="advisor")
app.add_typer(health_cmd.health_app, name="health")
app.add_typer(data_cmd.data_app, name="data")
app.add_typer(report_cmd.report_app, name="report")
app.add_typer(config_cmd.config_app, name="config")
doctor.register(app)


__all__ = ["app"]
