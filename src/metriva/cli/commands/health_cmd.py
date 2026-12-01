"""Model Health Score CLI command (`metriva health calculate`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from metriva.ai import HealthScoreConfig, HealthStatus, HealthWeights
from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.core.exceptions import ValidationError
from metriva.reporting import load_report_payload
from metriva.sdk import MetrivaClient

health_app = typer.Typer(
    help="Calculate multi-dimensional 0-100 Model Health Score and dimension coverage."
)


@health_app.command("calculate")
def health_calculate(
    ctx: typer.Context,
    report: Annotated[
        Path,
        typer.Option(
            "--report",
            "-r",
            help="Path to saved MetrivaAI audit or evaluation JSON report.",
        ),
    ],
    quality_weight: Annotated[
        float, typer.Option("--quality-weight", help="Weight for prediction_quality.")
    ] = 0.25,
    generalization_weight: Annotated[
        float, typer.Option("--generalization-weight", help="Weight for generalization.")
    ] = 0.20,
    data_quality_weight: Annotated[
        float, typer.Option("--data-quality-weight", help="Weight for data_quality.")
    ] = 0.15,
    robustness_weight: Annotated[
        float, typer.Option("--robustness-weight", help="Weight for robustness.")
    ] = 0.15,
    reliability_weight: Annotated[
        float, typer.Option("--reliability-weight", help="Weight for reliability.")
    ] = 0.15,
    deployment_weight: Annotated[
        float, typer.Option("--deployment-weight", help="Weight for deployment_performance.")
    ] = 0.10,
    latency_target_ms: Annotated[
        float,
        typer.Option("--latency-target-ms", help="Deployment latency target in milliseconds."),
    ] = 100.0,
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
            help="Exit with code 5 when health status is POOR, CRITICAL, or INCONCLUSIVE.",
        ),
    ] = False,
) -> None:
    """Compute a normalized 0-100 Model Health Score from an existing MetrivaAI JSON report."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        payload = load_report_payload(report)
        try:
            weights = HealthWeights(
                prediction_quality=quality_weight,
                generalization=generalization_weight,
                data_quality=data_quality_weight,
                robustness=robustness_weight,
                reliability=reliability_weight,
                deployment_performance=deployment_weight,
            )
            cfg = HealthScoreConfig(
                weights=weights,
                deployment_latency_target_ms=latency_target_ms,
            )
        except ValueError as exc:
            raise ValidationError(f"Invalid health score parameters: {exc}", cause=exc) from exc

        with MetrivaClient(config_path=state.config_path) as client:
            result = client.calculate_model_health(report=payload, config=cfg)

        unhealthy = result.status in (
            HealthStatus.POOR,
            HealthStatus.CRITICAL,
            HealthStatus.INCONCLUSIVE,
        )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Model Health Score Report",
            has_actionable_findings=unhealthy,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["health_app"]
