"""Report formatting and export CLI commands (`metriva report export`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.reporting import load_report_payload

report_app = typer.Typer(
    help="Export saved MetrivaAI JSON results to human, JSON, or HTML reports."
)


@report_app.command("export")
def report_export(
    ctx: typer.Context,
    input_path: Annotated[
        Path, typer.Argument(help="Path to a saved MetrivaAI JSON result payload.")
    ],
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Target report format: human|json|html.",
        ),
    ] = "json",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional output file path (required or recommended for HTML).",
        ),
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
    title: Annotated[
        str | None, typer.Option("--title", help="Optional custom report title.")
    ] = None,
) -> None:
    """Export a saved MetrivaAI JSON result to human, strict JSON, or self-contained HTML."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        payload = load_report_payload(input_path)
        emit_rendered_output(
            payload,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title=title or f"MetrivaAI Report ({input_path.name})",
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["report_app"]
