"""Data quality & leakage auditing CLI commands (`metriva data audit`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from metriva.cli.loaders import load_tabular_dataset
from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.core.enums import SeverityLevel
from metriva.data_quality import DataQualityConfig, OutlierMethod
from metriva.sdk import MetrivaClient

data_app = typer.Typer(help="Dataset profiling, quality auditing, and leakage detection commands.")


@data_app.command("audit")
def data_audit(
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Argument(help="Path to CSV, JSON, or Parquet dataset.")],
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Optional target column name.")
    ] = None,
    test_data: Annotated[
        Path | None,
        typer.Option(
            "--test-data",
            help="Optional separate test dataset path for train/test overlap & temporal checks.",
        ),
    ] = None,
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Optional ML task type.")
    ] = None,
    timestamp_col: Annotated[
        str | None,
        typer.Option(
            "--timestamp-col", help="Optional timestamp column for temporal leakage detection."
        ),
    ] = None,
    split_col: Annotated[
        str | None,
        typer.Option("--split-col", help="Optional split column indicating train/test rows."),
    ] = None,
    outlier_method: Annotated[
        OutlierMethod,
        typer.Option(
            "--outlier-method",
            help="Outlier detection method: iqr|z_score|modified_z_score.",
        ),
    ] = OutlierMethod.IQR,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional deterministic sample size.")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed override.")] = None,
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json|html.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Optional output file path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
    fail_on_findings: Annotated[
        bool,
        typer.Option(
            "--fail-on-findings",
            help="Exit with code 5 if HIGH/CRITICAL data quality or leakage findings exist.",
        ),
    ] = False,
) -> None:
    """Audit a dataset for quality defects and data leakage without mutating input files."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        state_seed = state.seed if state.seed is not None else 42
        effective_seed = seed if seed is not None else state_seed
        loaded = load_tabular_dataset(
            dataset,
            target_column=target,
            sample_size=sample_size,
            seed=effective_seed,
            allow_empty=True,
        )
        test_loaded = (
            load_tabular_dataset(
                test_data,
                target_column=target,
                sample_size=sample_size,
                seed=effective_seed,
                allow_empty=True,
            )
            if test_data is not None
            else None
        )

        dq_cfg = DataQualityConfig(
            target_column=None,
            timestamp_column=timestamp_col,
            split_column=split_col,
            outlier_method=outlier_method,
        )

        with MetrivaClient(config_path=state.config_path) as client:
            result = client.audit_data_quality(
                loaded.X,
                target=loaded.y,
                test_data=test_loaded.X if test_loaded is not None else None,
                test_target=test_loaded.y if test_loaded is not None else None,
                feature_names=loaded.feature_names if loaded.feature_names else None,
                config=dq_cfg,
                task_type=task_type,
            )

        if loaded.warnings:
            result = result.model_copy(
                update={"warnings": [*result.warnings, *loaded.warnings]}
            )

        severe = any(
            f.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL} for f in result.findings
        ) or any(
            f.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}
            for f in result.leakage.findings
        )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Data Quality & Leakage Report",
            has_actionable_findings=severe,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["data_app"]
