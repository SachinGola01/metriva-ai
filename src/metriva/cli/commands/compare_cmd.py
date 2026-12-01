"""Multi-model comparison CLI command (`metriva compare models`)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated, Any

import typer

from metriva.benchmarking import BenchmarkConfig
from metriva.cli.loaders import load_model_for_cli, load_tabular_dataset
from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.comparison import (
    BusinessConstraints,
    ComparisonConfig,
    ModelExecutionStatus,
    RankingWeights,
    SoftPreferences,
)
from metriva.core.exceptions import DatasetError, ValidationError
from metriva.sdk import MetrivaClient

compare_app = typer.Typer(
    help="Compare multiple ML models side-by-side and rank deployment candidates."
)


def _client_seed_overrides(state: CLIState, seed: int | None) -> tuple[int, dict[str, Any]]:
    effective = seed if seed is not None else (state.seed if state.seed is not None else 42)
    return effective, {"evaluation": {"random_seed": effective}}


def _parse_model_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    used_names: set[str] = set()
    for raw in specs:
        text = raw.strip()
        if not text:
            raise ValidationError("Empty `--model` entry is not allowed.")
        if "=" in text:
            name_part, path_part = text.split("=", 1)
            name = name_part.strip()
            path_str = path_part.strip()
            if not name or not path_str:
                raise ValidationError(
                    f"Malformed `--model` specification {raw!r}; expected NAME=PATH."
                )
        else:
            path_str = text
            base_name = Path(path_str).stem or f"model_{len(parsed) + 1}"
            name = base_name
            suffix_idx = 2
            while name in used_names:
                name = f"{base_name}_{suffix_idx}"
                suffix_idx += 1

        if name in used_names:
            raise ValidationError(
                f"Duplicate model identifier '{name}' in `--model` options."
            )
        used_names.add(name)
        parsed.append((name, Path(path_str)))

    if len(parsed) < 2:
        raise ValidationError(
            f"`metriva compare models` requires at least 2 `--model` options (got {len(parsed)})."
        )
    return parsed


@compare_app.command("models")
def compare_models_cmd(
    ctx: typer.Context,
    model: Annotated[
        list[str],
        typer.Option(
            "--model",
            "-m",
            help="Candidate model specification as NAME=PATH or PATH (repeat >= 2 times).",
        ),
    ],
    test_data: Annotated[
        Path,
        typer.Option("--test-data", help="Path to shared evaluation/test dataset."),
    ],
    train_data: Annotated[
        Path | None,
        typer.Option("--train-data", help="Optional training dataset for generalization checks."),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Target column name."),
    ] = None,
    task_type: Annotated[
        str | None,
        typer.Option("--task-type", help="Task type override (classification/regression/etc.)."),
    ] = None,
    metric: Annotated[
        str | None,
        typer.Option("--metric", help="Primary metric ID override."),
    ] = None,
    generalization: Annotated[
        bool,
        typer.Option(
            "--generalization/--no-generalization",
            help="Include Phase 9 generalization comparison when training data is supplied.",
        ),
    ] = True,
    robustness: Annotated[
        bool,
        typer.Option(
            "--robustness/--no-robustness",
            help="Include Phase 6 robustness comparison under shared perturbation seeds.",
        ),
    ] = True,
    benchmark: Annotated[
        bool,
        typer.Option(
            "--benchmark/--no-benchmark",
            help="Measure prediction latency, throughput, memory, and artifact sizes.",
        ),
    ] = True,
    warmup_iterations: Annotated[
        int,
        typer.Option("--warmup-iterations", help="Benchmark warm-up iterations."),
    ] = 3,
    benchmark_iterations: Annotated[
        int,
        typer.Option("--benchmark-iterations", help="Measured batch benchmark repetitions."),
    ] = 10,
    quality_weight: Annotated[
        float,
        typer.Option("--quality-weight", help="Ranking weight for predictive quality."),
    ] = 0.40,
    generalization_weight: Annotated[
        float,
        typer.Option("--generalization-weight", help="Ranking weight for generalization."),
    ] = 0.20,
    robustness_weight: Annotated[
        float,
        typer.Option("--robustness-weight", help="Ranking weight for robustness."),
    ] = 0.15,
    latency_weight: Annotated[
        float,
        typer.Option("--latency-weight", help="Ranking weight for latency."),
    ] = 0.15,
    resource_weight: Annotated[
        float,
        typer.Option("--resource-weight", help="Ranking weight for resource footprint."),
    ] = 0.10,
    min_accuracy: Annotated[
        float | None,
        typer.Option("--min-accuracy", help="Hard constraint: minimum accuracy in [0, 1]."),
    ] = None,
    min_precision: Annotated[
        float | None,
        typer.Option("--min-precision", help="Hard constraint: minimum precision in [0, 1]."),
    ] = None,
    min_recall: Annotated[
        float | None,
        typer.Option("--min-recall", help="Hard constraint: minimum recall in [0, 1]."),
    ] = None,
    max_mae: Annotated[
        float | None,
        typer.Option("--max-mae", help="Hard constraint: maximum MAE."),
    ] = None,
    max_rmse: Annotated[
        float | None,
        typer.Option("--max-rmse", help="Hard constraint: maximum RMSE."),
    ] = None,
    max_latency_ms: Annotated[
        float | None,
        typer.Option("--max-latency-ms", help="Hard constraint: maximum mean latency (ms)."),
    ] = None,
    max_model_size_mb: Annotated[
        float | None,
        typer.Option("--max-model-size-mb", help="Hard constraint: maximum artifact size (MB)."),
    ] = None,
    min_robustness_score: Annotated[
        float | None,
        typer.Option("--min-robustness-score", help="Hard constraint: minimum robustness score."),
    ] = None,
    prefer_lower_latency: Annotated[
        bool,
        typer.Option("--prefer-lower-latency", help="Soft preference toward lower latency."),
    ] = False,
    prefer_smaller_model_size: Annotated[
        bool,
        typer.Option(
            "--prefer-smaller-model",
            help="Soft preference toward smaller artifact size.",
        ),
    ] = False,
    sample_size: Annotated[
        int | None,
        typer.Option("--sample-size", help="Optional deterministic sample size limit."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Random seed override."),
    ] = None,
    trust_model: Annotated[
        bool,
        typer.Option("--trust-model", help="Allow trusted deserialization (pickle/joblib)."),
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
            help=(
                "Exit with code 5 if no eligible winner exists, "
                "result is inconclusive, or models failed."
            ),
        ),
    ] = False,
) -> None:
    """Compare two or more trained models on identical evaluation conditions and rank them."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        model_specs = _parse_model_specs(model)

        test_loaded = load_tabular_dataset(
            test_data,
            target_column=target,
            sample_size=sample_size,
            seed=effective_seed,
        )
        train_loaded = (
            load_tabular_dataset(
                train_data,
                target_column=target,
                sample_size=sample_size,
                seed=effective_seed,
            )
            if train_data is not None
            else None
        )
        if train_loaded is not None and train_loaded.feature_names != test_loaded.feature_names:
            raise DatasetError(
                "Training and test datasets have mismatched feature columns.",
                context={
                    "train": list(train_loaded.feature_names),
                    "test": list(test_loaded.feature_names),
                },
            )

        adapters: dict[str, Any] = {}
        artifact_paths: dict[str, Path] = {}
        load_times_ms: dict[str, float] = {}
        for name, model_path in model_specs:
            t0 = time.perf_counter()
            adapter = load_model_for_cli(model_path, trust_model=trust_model)
            load_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            adapters[name] = adapter
            artifact_paths[name] = model_path
            load_times_ms[name] = load_ms

        weights = RankingWeights(
            quality=quality_weight,
            generalization=generalization_weight,
            robustness=robustness_weight,
            latency=latency_weight,
            resource=resource_weight,
        )
        constraints = BusinessConstraints(
            min_accuracy=min_accuracy,
            min_precision=min_precision,
            min_recall=min_recall,
            max_mae=max_mae,
            max_rmse=max_rmse,
            max_latency_ms=max_latency_ms,
            max_model_size_mb=max_model_size_mb,
            min_robustness_score=min_robustness_score,
        )
        soft_prefs = SoftPreferences(
            prefer_lower_latency=prefer_lower_latency,
            prefer_smaller_model_size=prefer_smaller_model_size,
        )
        bench_cfg = BenchmarkConfig(
            enabled=benchmark,
            warmup_iterations=warmup_iterations,
            measured_iterations=benchmark_iterations,
            random_seed=effective_seed,
        )

        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.compare_models(
                adapters,
                test_loaded.X,
                y_test=test_loaded.y,
                X_train=train_loaded.X if train_loaded is not None else None,
                y_train=train_loaded.y if train_loaded is not None else None,
                task_type=task_type,
                primary_metric=metric,
                config=ComparisonConfig(
                    run_generalization=generalization,
                    run_robustness=robustness,
                    run_benchmark=benchmark,
                    ranking_weights=weights,
                    constraints=constraints,
                    soft_preferences=soft_prefs,
                    benchmark=bench_cfg,
                    random_seed=effective_seed,
                ),
                artifact_paths=artifact_paths,
                model_load_times_ms=load_times_ms,
            )

        merged_warnings = [
            *result.warnings,
            *test_loaded.warnings,
            *(train_loaded.warnings if train_loaded is not None else ()),
        ]
        if merged_warnings:
            result = result.model_copy(update={"warnings": list(dict.fromkeys(merged_warnings))})

        any_failed = any(
            rec.status != ModelExecutionStatus.SUCCEEDED for rec in result.models.values()
        )
        has_findings = (
            result.recommendation.status in {"no_eligible_winner", "inconclusive"} or any_failed
        )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Automatic Model Comparison Report",
            has_actionable_findings=has_findings,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["compare_app"]
