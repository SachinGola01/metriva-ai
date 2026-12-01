"""Terminal output formatting, Rich/plain console helpers, and error rendering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import typer
from rich.console import Console

from metriva.cli.exit_codes import ExitCode, exit_code_for_exception
from metriva.core.exceptions import MetrivaError, ValidationError
from metriva.reporting import (
    ReportConfig,
    ReportExportFormat,
    export_report,
    normalize_report_format,
)


@dataclass
class CLIState:
    """Shared global CLI runtime options populated by the root Typer callback."""

    config_path: Path | None = None
    output_format: ReportExportFormat = ReportExportFormat.HUMAN
    verbose: bool = False
    quiet: bool = False
    no_color: bool = False
    seed: int | None = None


def make_console(*, no_color: bool = False, stderr: bool = False) -> Console:
    """Create a Rich console safe for both interactive terminals and CI environments."""
    return Console(
        stderr=stderr,
        no_color=no_color,
        force_terminal=False if no_color else None,
        highlight=not no_color,
        soft_wrap=True,
    )


def resolve_format(
    local_format: str | None,
    state: CLIState,
) -> ReportExportFormat:
    """Resolve command-level format override against global CLI format option."""
    if local_format is not None:
        return normalize_report_format(local_format)
    return state.output_format


def emit_rendered_output(
    payload: Any,
    *,
    fmt: ReportExportFormat,
    output_path: Path | None = None,
    overwrite: bool = False,
    state: CLIState,
    title: str | None = None,
    has_actionable_findings: bool = False,
    fail_on_findings: bool = False,
    structured_json: bool = False,
    csv_table: str | None = None,
    report_config: ReportConfig | None = None,
) -> None:
    """Render and optionally save output cleanly according to CLI flags."""
    if fmt == ReportExportFormat.PDF and output_path is None:
        raise ValidationError("PDF format requires `--output` (`-o`) file path.")

    rendered, saved_path = export_report(
        payload,
        output_format=fmt,
        output_path=output_path,
        overwrite=overwrite,
        title=title,
        config=report_config,
        structured_json=structured_json,
        csv_table=csv_table,
    )
    console = make_console(no_color=state.no_color, stderr=False)

    if not state.quiet:
        if fmt == ReportExportFormat.JSON:
            typer.echo(rendered)
        elif fmt in (ReportExportFormat.HTML, ReportExportFormat.PDF) and saved_path is not None:
            console.print(f"{fmt.value.upper()} report saved to: {saved_path}", markup=False)
        else:
            console.print(rendered, markup=False)
            if saved_path is not None:
                console.print(f"\nReport saved to: {saved_path}", markup=False)
    elif saved_path is not None and fmt == ReportExportFormat.JSON:
        typer.echo(json.dumps({"saved_path": str(saved_path)}, allow_nan=False))

    if fail_on_findings and has_actionable_findings:
        raise typer.Exit(code=int(ExitCode.FINDINGS_ATTENTION))


def handle_cli_exception(
    exc: BaseException,
    *,
    fmt: ReportExportFormat,
    state: CLIState,
) -> NoReturn:
    """Render a consistent error payload and exit with the mapped ExitCode."""
    if isinstance(exc, typer.Exit):
        raise exc

    code = exit_code_for_exception(exc)
    error_code = exc.error_code if isinstance(exc, MetrivaError) else type(exc).__name__
    message = exc.message if isinstance(exc, MetrivaError) else str(exc)

    if fmt == ReportExportFormat.JSON:
        payload: dict[str, Any] = {
            "status": "error",
            "exit_code": int(code),
            "error_type": type(exc).__name__,
            "error_code": error_code,
            "message": message,
        }
        if isinstance(exc, MetrivaError) and exc.context:
            payload["context"] = exc.context
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        err_console = make_console(no_color=state.no_color, stderr=True)
        err_console.print(f"Error [{error_code}]: {message}", markup=False)
        if state.verbose and exc.__cause__ is not None:
            err_console.print(f"Cause: {exc.__cause__!r}", markup=False)

    raise typer.Exit(code=int(code))


__all__ = [
    "CLIState",
    "emit_rendered_output",
    "handle_cli_exception",
    "make_console",
    "resolve_format",
]
