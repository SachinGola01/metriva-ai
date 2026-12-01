"""Improvement Advisor CLI command (`metriva advisor generate`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from metriva.ai import AdvisorConfig, RecommendationPriority
from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.core.exceptions import ValidationError
from metriva.reporting import load_report_payload
from metriva.sdk import MetrivaClient

advisor_app = typer.Typer(
    help="Diagnose model weaknesses, root causes, and prioritized improvement actions."
)


@advisor_app.command("generate")
def advisor_generate(
    ctx: typer.Context,
    report: Annotated[
        Path,
        typer.Option(
            "--report",
            "-r",
            help="Path to saved MetrivaAI audit or evaluation JSON report.",
        ),
    ],
    priority: Annotated[
        str | None,
        typer.Option(
            "--priority",
            "-p",
            help="Minimum priority filter: critical|high|medium|low|informational.",
        ),
    ] = None,
    max_recommendations: Annotated[
        int,
        typer.Option("--max-recommendations", help="Maximum recommendations to emit."),
    ] = 25,
    no_informational: Annotated[
        bool,
        typer.Option("--no-informational", help="Exclude informational recommendations."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Include verbose priority and root-cause rationale."),
    ] = False,
    format: Annotated[
        str | None,
        typer.Option("--format", help="Output format: human|json|html."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output file path."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite existing output file."),
    ] = False,
    fail_on_findings: Annotated[
        bool,
        typer.Option(
            "--fail-on-findings",
            help="Exit with code 5 if CRITICAL or HIGH recommendations exist.",
        ),
    ] = False,
) -> None:
    """Generate rule-based diagnostic issues and prioritized actions from an audit report."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        payload = load_report_payload(report)
        min_prio: RecommendationPriority | None = None
        if priority is not None:
            try:
                min_prio = RecommendationPriority(priority.strip().lower())
            except ValueError as exc:
                raise ValidationError(
                    (
                        f"Invalid priority {priority!r}. Expected "
                        "critical|high|medium|low|informational."
                    ),
                    cause=exc,
                ) from exc

        cfg = AdvisorConfig(
            min_priority=min_prio,
            max_recommendations=max_recommendations,
            include_informational=not no_informational,
        )
        with MetrivaClient(config_path=state.config_path) as client:
            result = client.generate_recommendations(report=payload, config=cfg)

        has_severe = any(
            rec.priority in (RecommendationPriority.CRITICAL, RecommendationPriority.HIGH)
            for rec in result.recommendations
        )
        effective_state = (
            CLIState(
                config_path=state.config_path,
                output_format=state.output_format,
                verbose=True,
                quiet=state.quiet,
                no_color=state.no_color,
                seed=state.seed,
            )
            if verbose
            else state
        )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=effective_state,
            title="MetrivaAI Improvement Advisor Report",
            has_actionable_findings=has_severe,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["advisor_app"]
