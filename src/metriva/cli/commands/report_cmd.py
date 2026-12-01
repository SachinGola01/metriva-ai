"""Report formatting, dashboard viewing, and audit history CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from metriva.cli.output import (
    CLIState,
    emit_rendered_output,
    handle_cli_exception,
    make_console,
    resolve_format,
)
from metriva.core.exceptions import ValidationError
from metriva.reporting import (
    ReportConfig,
    ReportExportFormat,
    ReportingEngine,
    ReportTheme,
    load_report_payload,
)

report_app = typer.Typer(
    help="Build, view, export (HTML, PDF, JSON, CSV), and inspect audit report history."
)


def _resolve_input_path(input_arg: Path | None, input_flag: Path | None) -> Path:
    if input_arg is not None and input_flag is not None and input_arg != input_flag:
        raise ValidationError(
            "Provide either positional INPUT_PATH or `--input`, not two different paths.",
        )
    chosen = input_flag or input_arg
    if chosen is None:
        raise ValidationError("Missing report input file path. Pass INPUT_PATH or `--input`.")
    return chosen


@report_app.command("export")
def report_export(
    ctx: typer.Context,
    input_path: Annotated[
        Path | None,
        typer.Argument(help="Optional positional path to saved MetrivaAI JSON payload."),
    ] = None,
    input_file: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Path to a saved MetrivaAI JSON result payload."),
    ] = None,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Target report format: human|json|html|pdf|csv.",
        ),
    ] = "json",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output file path (required for PDF, recommended for HTML/CSV).",
        ),
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
    title: Annotated[
        str | None, typer.Option("--title", help="Optional custom report title.")
    ] = None,
    table: Annotated[
        str | None,
        typer.Option(
            "--table",
            help=(
                "Optional CSV table name (summary|evaluation_metrics|"
                "health_dimensions|recommendations|...)."
            ),
        ),
    ] = None,
    structured_json: Annotated[
        bool,
        typer.Option(
            "--structured-json",
            help="Emit full schema-versioned Phase 12 structured JSON report.",
        ),
    ] = False,
    redact: Annotated[
        bool,
        typer.Option(
            "--redact/--no-redact",
            help="Redact secret tokens and raw dataset arrays in report payloads.",
        ),
    ] = True,
) -> None:
    """Export a saved MetrivaAI JSON result to human, JSON, HTML, PDF, or CSV."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        resolved_in = _resolve_input_path(input_path, input_file)
        payload = load_report_payload(resolved_in)
        cfg = ReportConfig(
            title=title or f"MetrivaAI Report ({resolved_in.name})",
            redact_sensitive_metadata=redact,
            csv_table=table,
        )
        emit_rendered_output(
            payload,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title=cfg.title,
            structured_json=structured_json,
            csv_table=table,
            report_config=cfg,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@report_app.command("show")
def report_show(
    ctx: typer.Context,
    input_path: Annotated[
        Path | None,
        typer.Argument(help="Optional positional path to saved MetrivaAI JSON payload."),
    ] = None,
    input_file: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Path to a saved MetrivaAI JSON report."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Optional HTML file path to save the interactive dashboard."
        ),
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing dashboard HTML file.")
    ] = False,
    theme: Annotated[
        str, typer.Option("--theme", help="Dashboard color theme: light|dark.")
    ] = "light",
    open_browser: Annotated[
        bool,
        typer.Option(
            "--open/--no-open", help="Open saved local dashboard HTML in default browser."
        ),
    ] = False,
    title: Annotated[str | None, typer.Option("--title", help="Optional dashboard title.")] = None,
    format: Annotated[
        str | None,
        typer.Option("--format", "-f", help="Terminal summary format: human|json|html."),
    ] = None,
) -> None:
    """Build and view an interactive offline dashboard from a saved MetrivaAI JSON report."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        resolved_in = _resolve_input_path(input_path, input_file)
        payload = load_report_payload(resolved_in)
        try:
            resolved_theme = ReportTheme(theme.strip().lower())
        except ValueError as exc:
            raise ValidationError(
                f"Invalid dashboard theme {theme!r}. Expected light|dark|auto.",
                cause=exc,
            ) from exc

        cfg = ReportConfig(
            title=title or f"MetrivaAI Dashboard ({resolved_in.name})",
            theme=resolved_theme,
        )
        engine = ReportingEngine(default_config=cfg)
        dash = engine.show(
            payload,
            output_path=output,
            overwrite=overwrite,
            open_browser=open_browser,
            config=cfg,
        )
        console = make_console(no_color=state.no_color, stderr=False)
        if fmt == ReportExportFormat.HTML:
            typer.echo(dash.to_html())
        elif fmt == ReportExportFormat.JSON:
            typer.echo(
                json.dumps(
                    {
                        "report_id": dash.structured_report.metadata.report_id,
                        "report_kind": dash.structured_report.metadata.report_kind,
                        "charts_total": len(dash.structured_report.visualizations),
                        "charts_available": sum(
                            1
                            for c in dash.structured_report.visualizations
                            if c.status.value == "available"
                        ),
                        "output_path": str(dash.output_path) if dash.output_path else None,
                        "opened_in_browser": dash.opened_in_browser,
                        "warnings": dash.warnings,
                    },
                    indent=2,
                    allow_nan=False,
                )
            )
        else:
            emit_rendered_output(
                dash.structured_report,
                fmt=ReportExportFormat.HUMAN,
                state=state,
            )
            if dash.output_path is not None and not state.quiet:
                console.print(f"\nInteractive dashboard saved to: {dash.output_path}", markup=False)
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@report_app.command("history")
def report_history(
    ctx: typer.Context,
    history_dir: Annotated[
        Path | None,
        typer.Option("--history-dir", help="Local audit history storage directory."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Filter history entries by model name substring."),
    ] = None,
    since: Annotated[
        str | None,
        typer.Option("--since", help="Filter entries recorded/audited at or after ISO timestamp."),
    ] = None,
    until: Annotated[
        str | None,
        typer.Option("--until", help="Filter entries recorded/audited at or before ISO timestamp."),
    ] = None,
    kind: Annotated[
        str | None,
        typer.Option("--kind", help="Optional report kind filter: audit|comparison."),
    ] = None,
    limit: Annotated[int, typer.Option("--limit", help="Maximum entries to return.")] = 50,
    save_from: Annotated[
        Path | None,
        typer.Option("--save-from", help="Save an existing JSON report file into local history."),
    ] = None,
    load_id: Annotated[
        str | None,
        typer.Option("--load", help="Load a specific saved history entry by history ID."),
    ] = None,
    compare_base: Annotated[
        str | None,
        typer.Option("--compare", help="Compare two history IDs (baseline ID). Requires `--with`."),
    ] = None,
    compare_target: Annotated[
        str | None,
        typer.Option("--with", help="Target history ID to compare against `--compare`."),
    ] = None,
    format: Annotated[
        str | None, typer.Option("--format", "-f", help="Output format: human|json.")
    ] = None,
) -> None:
    """Save, list, filter, load, and compare local MetrivaAI audit history."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        engine = ReportingEngine()
        console = make_console(no_color=state.no_color, stderr=False)

        if save_from is not None:
            payload = load_report_payload(save_from)
            entry = engine.save_history(payload, history_dir=history_dir)
            if fmt == ReportExportFormat.JSON:
                typer.echo(json.dumps(entry.model_dump(mode="json"), indent=2, allow_nan=False))
            else:
                console.print(
                    f"Saved to history: {entry.history_id} | model={entry.model_name} "
                    f"| health={entry.overall_health_score}",
                    markup=False,
                )
            return

        if load_id is not None:
            entry, report_obj = engine.load_history(load_id, history_dir=history_dir)
            if fmt == ReportExportFormat.JSON:
                typer.echo(
                    json.dumps(
                        {
                            "entry": entry.model_dump(mode="json"),
                            "report": report_obj.model_dump(mode="json"),
                        },
                        indent=2,
                        allow_nan=False,
                    )
                )
            else:
                emit_rendered_output(report_obj, fmt=ReportExportFormat.HUMAN, state=state)
            return

        if compare_base is not None or compare_target is not None:
            if compare_base is None or compare_target is None:
                raise ValidationError("Both `--compare` and `--with` history IDs are required.")
            diff = engine.compare_history(compare_base, compare_target, history_dir=history_dir)
            if fmt == ReportExportFormat.JSON:
                typer.echo(json.dumps(diff.model_dump(mode="json"), indent=2, allow_nan=False))
            else:
                console.print(
                    f"History Comparison: {diff.baseline_history_id} -> {diff.current_history_id}",
                    markup=False,
                )
                console.print(
                    f"  Models: {diff.model_names[0]} -> {diff.model_names[1]} | "
                    f"Health delta: {diff.health_score_delta}",
                    markup=False,
                )
                for d in diff.metric_deltas:
                    console.print(
                        f"  - {d.metric_name}: {d.baseline_value} -> "
                        f"{d.current_value} (delta={d.delta})",
                        markup=False,
                    )
            return

        entries, warnings = engine.list_history(
            history_dir=history_dir,
            model_name=model,
            since=since,
            until=until,
            report_kind=kind,
            limit=limit,
        )
        if fmt == ReportExportFormat.JSON:
            typer.echo(
                json.dumps(
                    {
                        "count": len(entries),
                        "entries": [e.model_dump(mode="json") for e in entries],
                        "warnings": warnings,
                    },
                    indent=2,
                    allow_nan=False,
                )
            )
        else:
            console.print(f"MetrivaAI Local Audit History ({len(entries)} entries)", markup=False)
            for e in entries:
                hs = (
                    f"{e.overall_health_score:.1f}/100"
                    if e.overall_health_score is not None
                    else "n/a"
                )
                console.print(
                    f"  - {e.history_id} | {e.model_name} | {e.task_type} | "
                    f"health={hs} | {e.recorded_at.strftime('%Y-%m-%d %H:%M UTC')}",
                    markup=False,
                )
            for w in warnings:
                console.print(f"  Warning: {w}", markup=False)
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["report_app"]
