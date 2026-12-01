"""Data quality & leakage auditing CLI commands (`metriva data audit`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from metriva.cli.loaders import load_domain_dataset, load_tabular_dataset, resolve_cli_domain
from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.core.enums import ModelDomain, SeverityLevel
from metriva.data_quality import DataQualityConfig, OutlierMethod
from metriva.sdk import MetrivaClient

data_app = typer.Typer(help="Dataset profiling, quality auditing, and leakage detection commands.")


@data_app.command("audit")
def data_audit(
    ctx: typer.Context,
    dataset: Annotated[
        Path, typer.Argument(help="Path to CSV, JSON, Parquet, NPZ/NPY, or image directory.")
    ],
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
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Dataset domain: tabular|vision|nlp|time_series."),
    ] = None,
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Optional ML task type.")
    ] = None,
    input_format: Annotated[
        str | None,
        typer.Option("--input-format", help="Dataset format: auto|csv|json|npz|npy|image_dir."),
    ] = None,
    text_col: Annotated[
        str | None, typer.Option("--text-col", help="Text column name for NLP datasets.")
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
        resolved_dom = resolve_cli_domain(domain, task_type)

        if resolved_dom != ModelDomain.TABULAR or dataset.is_dir() or (
            input_format is not None and input_format != "auto"
        ):
            dom_loaded = load_domain_dataset(
                dataset,
                domain=resolved_dom,
                task_type=task_type,
                target_column=target,
                text_column=text_col,
                timestamp_column=timestamp_col,
                input_format=input_format,
                sample_size=sample_size,
                seed=effective_seed,
                allow_empty=True,
            )
            test_dom = (
                load_domain_dataset(
                    test_data,
                    domain=resolved_dom,
                    task_type=task_type,
                    target_column=target,
                    text_column=text_col,
                    timestamp_column=timestamp_col,
                    input_format=input_format,
                    sample_size=sample_size,
                    seed=effective_seed,
                    allow_empty=True,
                )
                if test_data is not None
                else None
            )
            with MetrivaClient(config_path=state.config_path) as client:
                u_result = client.audit_universal_domain(
                    None,
                    dom_loaded.X,
                    dom_loaded.y,
                    domain=resolved_dom,
                    task_type=task_type,
                    test_X=test_dom.X if test_dom is not None else None,
                    test_y=test_dom.y if test_dom is not None else None,
                    timestamp_column=dom_loaded.timestamp_column,
                    timestamps=dom_loaded.timestamps,
                    test_timestamps=test_dom.timestamps if test_dom is not None else None,
                    annotations=dom_loaded.annotations,
                )
            if dom_loaded.warnings:
                u_result = u_result.model_copy(
                    update={"warnings": [*u_result.warnings, *dom_loaded.warnings]}
                )
            severe_dom = any(
                sev in {"high", "critical"}
                for sev in [
                    *[str(w) for w in u_result.warnings],
                ]
            )
            if (
                u_result.image_quality
                and (
                    u_result.image_quality.corrupted_image_count > 0
                    or u_result.image_quality.missing_file_count > 0
                )
            ) or (
                u_result.time_series_quality
                and u_result.time_series_quality.future_leakage_suspected
            ) or (
                u_result.text_quality
                and u_result.text_quality.train_test_overlap_count > 0
            ):
                severe_dom = True
            emit_rendered_output(
                u_result,
                fmt=fmt,
                output_path=output,
                overwrite=overwrite,
                state=state,
                title="MetrivaAI Domain Data Quality Report",
                has_actionable_findings=severe_dom,
                fail_on_findings=fail_on_findings,
            )
            return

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
