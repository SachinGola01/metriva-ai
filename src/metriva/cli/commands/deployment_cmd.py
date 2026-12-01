"""Deployment Readiness & Performance Testing CLI commands (`metriva deployment assess`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from metriva.cli.commands.model_cmd import _client_seed_overrides
from metriva.cli.loaders import load_model_for_cli, load_tabular_dataset
from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.core.exceptions import ValidationError
from metriva.deployment import (
    ConcurrencyConfig,
    DeploymentConfig,
    DeploymentConstraints,
    ReadinessStatus,
    SoftDeploymentPreferences,
)
from metriva.sdk import MetrivaClient

deployment_app = typer.Typer(
    help="Assess model production deployment readiness, latency, throughput, and constraints."
)


def _parse_batch_sizes(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    sizes: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise ValidationError(
                f"Invalid integer in --batch-sizes: '{part}'.",
                cause=exc,
            ) from exc
        if val < 1:
            raise ValidationError(f"All batch sizes must be >= 1 (got {val}).")
        if val not in sizes:
            sizes.append(val)
    return sizes or None


@deployment_app.command("assess")
def deployment_assess(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to saved model artifact.")],
    data: Annotated[Path, typer.Option("--data", "-d", help="Path to CSV/JSON/Parquet dataset.")],
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Optional target column name.")
    ] = None,
    feature: Annotated[
        list[str] | None,
        typer.Option("--feature", help="Optional explicit feature column name (repeatable)."),
    ] = None,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional dataset sample cap.")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed override.")] = None,
    framework: Annotated[
        str | None, typer.Option("--framework", help="Optional framework hint.")
    ] = None,
    trust_model: Annotated[
        bool,
        typer.Option(
            "--trust-model",
            help="Explicitly allow loading user-trusted pickle/joblib artifacts.",
        ),
    ] = False,
    batch_sizes: Annotated[
        str | None,
        typer.Option("--batch-sizes", help="Comma-separated batch sizes, e.g. '1,8,16,32'."),
    ] = None,
    warmup_iterations: Annotated[
        int, typer.Option("--warmup-iterations", help="Warm-up passes before measurement.")
    ] = 3,
    measured_iterations: Annotated[
        int, typer.Option("--measured-iterations", help="Measured inference passes.")
    ] = 10,
    profile_gpu: Annotated[
        bool, typer.Option("--profile-gpu", help="Enable optional CUDA/GPU telemetry probing.")
    ] = False,
    concurrency: Annotated[
        bool,
        typer.Option("--concurrency/--no-concurrency", help="Enable bounded concurrent test."),
    ] = False,
    workers: Annotated[
        int, typer.Option("--workers", help="Bounded worker thread count (1-32).")
    ] = 4,
    requests: Annotated[
        int, typer.Option("--requests", help="Total concurrent requests (1-500).")
    ] = 16,
    allow_unsafe_concurrency: Annotated[
        bool,
        typer.Option(
            "--allow-unsafe-concurrency",
            help="Override thread_safe=False guard during opt-in concurrency benchmarking.",
        ),
    ] = False,
    max_single_latency_ms: Annotated[
        float | None,
        typer.Option("--max-single-latency-ms", help="Hard cap on single-sample mean latency ms."),
    ] = None,
    max_p95_latency_ms: Annotated[
        float | None,
        typer.Option("--max-p95-latency-ms", help="Hard cap on single-sample P95 latency ms."),
    ] = None,
    max_p99_latency_ms: Annotated[
        float | None,
        typer.Option("--max-p99-latency-ms", help="Hard cap on single-sample P99 latency ms."),
    ] = None,
    max_batch_latency_ms: Annotated[
        float | None,
        typer.Option("--max-batch-latency-ms", help="Hard cap on batch mean latency ms."),
    ] = None,
    min_single_throughput_sps: Annotated[
        float | None,
        typer.Option("--min-single-throughput-sps", help="Hard min single-sample samples/sec."),
    ] = None,
    min_batch_throughput_sps: Annotated[
        float | None,
        typer.Option("--min-batch-throughput-sps", help="Hard min batch samples/sec."),
    ] = None,
    max_model_size_mb: Annotated[
        float | None,
        typer.Option("--max-model-size-mb", help="Hard cap on artifact size MB."),
    ] = None,
    max_memory_mb: Annotated[
        float | None,
        typer.Option("--max-memory-mb", help="Hard cap on peak process RSS memory MB."),
    ] = None,
    max_cpu_utilization_pct: Annotated[
        float | None,
        typer.Option("--max-cpu-utilization-pct", help="Hard cap on process CPU %."),
    ] = None,
    max_error_rate: Annotated[
        float | None,
        typer.Option("--max-error-rate", help="Hard cap on concurrent inference error rate."),
    ] = None,
    prefer_p95_under_ms: Annotated[
        float | None,
        typer.Option("--prefer-p95-under-ms", help="Soft P95 latency target ms."),
    ] = None,
    prefer_batch_throughput_over_sps: Annotated[
        float | None,
        typer.Option(
            "--prefer-batch-throughput-over-sps",
            help="Soft batch throughput target samples/sec.",
        ),
    ] = None,
    prefer_concurrency_ready: Annotated[
        bool,
        typer.Option(
            "--prefer-concurrency-ready",
            help="Soft preference for zero-error concurrency.",
        ),
    ] = False,
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json|html|pdf|csv.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Optional output file path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
    fail_on_not_ready: Annotated[
        bool,
        typer.Option(
            "--fail-on-not-ready",
            help="Exit with code 5 when readiness status is NOT_READY or INCONCLUSIVE.",
        ),
    ] = False,
) -> None:
    """Run local production deployment readiness assessment on a saved ML model."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        parsed_sizes = _parse_batch_sizes(batch_sizes)
        loaded = load_tabular_dataset(
            data,
            target_column=target,
            feature_columns=feature or None,
            sample_size=sample_size,
            seed=effective_seed,
        )
        adapter = load_model_for_cli(model, trust_model=trust_model, framework=framework)

        try:
            constraints = DeploymentConstraints(
                max_single_latency_ms=max_single_latency_ms,
                max_p95_latency_ms=max_p95_latency_ms,
                max_p99_latency_ms=max_p99_latency_ms,
                max_batch_latency_ms=max_batch_latency_ms,
                min_single_throughput_sps=min_single_throughput_sps,
                min_batch_throughput_sps=min_batch_throughput_sps,
                max_model_size_mb=max_model_size_mb,
                max_memory_mb=max_memory_mb,
                max_cpu_utilization_pct=max_cpu_utilization_pct,
                max_error_rate=max_error_rate,
            )
            soft_prefs = SoftDeploymentPreferences(
                prefer_p95_under_ms=prefer_p95_under_ms,
                prefer_batch_throughput_over_sps=prefer_batch_throughput_over_sps,
                prefer_concurrency_ready=prefer_concurrency_ready,
            )
            conc_cfg = ConcurrencyConfig(
                enabled=concurrency,
                num_workers=workers,
                num_requests=requests,
                allow_unsafe_concurrency=allow_unsafe_concurrency,
            )
            dep_cfg = DeploymentConfig(
                batch_sizes=parsed_sizes or [1, 8, 16, 32, 64, 128, 256],
                warmup_iterations=warmup_iterations,
                measured_iterations=measured_iterations,
                profile_gpu=profile_gpu,
                random_seed=effective_seed,
                concurrency=conc_cfg,
                constraints=constraints,
                soft_preferences=soft_prefs,
            )
        except ValueError as exc:
            raise ValidationError(
                f"Invalid deployment assessment configuration: {exc}",
                cause=exc,
            ) from exc

        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.assess_deployment(
                adapter,
                loaded.X,
                config=dep_cfg,
                artifact_path=model,
            )
        if loaded.warnings:
            result = result.model_copy(update={"warnings": [*result.warnings, *loaded.warnings]})

        blocked = result.readiness_status in (
            ReadinessStatus.NOT_READY,
            ReadinessStatus.INCONCLUSIVE,
        )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title=f"MetrivaAI Deployment Readiness — {result.model_name}",
            has_actionable_findings=blocked,
            fail_on_findings=fail_on_not_ready,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["deployment_app"]
