"""Model inspection, evaluation, testing, drift, explainability, and audit CLI commands."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Annotated, Any

import typer

from metriva.adapters import ArtifactFormat
from metriva.cli.loaders import (
    load_domain_dataset,
    load_model_for_cli,
    load_tabular_dataset,
    resolve_cli_domain,
)
from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.core.enums import ModelDomain, SeverityLevel
from metriva.core.exceptions import DatasetError, ModelLoadError
from metriva.drift import DriftConfig
from metriva.explainability import ExplainabilityConfig
from metriva.generalization import (
    GeneralizationConfig,
    GeneralizationDiagnosis,
    LearningCurveConfig,
)
from metriva.robustness import (
    PerturbationConfig,
    PerturbationStrategy,
    RobustnessConfig,
)
from metriva.sdk import (
    AdversarialTestConfig,
    MetrivaClient,
    TestRegime,
    UniversalAuditConfig,
    inspect_model_artifact,
    load_model,
)

model_app = typer.Typer(
    help="Inspect, evaluate, stress-test, explain, and audit ML models locally."
)


def _client_seed_overrides(state: CLIState, seed: int | None) -> tuple[int, dict[str, Any] | None]:
    effective = seed if seed is not None else (state.seed if state.seed is not None else 42)
    overrides = {"evaluation": {"random_seed": effective}}
    return effective, overrides


@model_app.command("inspect")
def model_inspect(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(help="Path to a model artifact file.")],
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json|html.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Optional output file path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
) -> None:
    """Safely inspect a model artifact without executing unsafe deserialization."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        inspection = inspect_model_artifact(path)
        if not inspection.exists:
            raise ModelLoadError(
                f"Model artifact does not exist: '{inspection.path}'.",
                context={"path": str(inspection.path)},
            )

        payload: dict[str, Any] = inspection.to_dict()
        # Only inspect live capabilities for safe declarative ONNX models when runtime exists
        if (
            inspection.detected_format == ArtifactFormat.ONNX
            and not inspection.missing_dependencies
        ):
            try:
                ort = importlib.import_module("onnxruntime")
                session = ort.InferenceSession(str(inspection.path))
                adapter = load_model(session, model_ref=inspection.path)
                payload["capabilities"] = adapter.get_capabilities().summary()
                payload["model_metadata"] = adapter.inspect_metadata().to_dict()
            except Exception as exc:
                payload.setdefault("warnings", []).append(
                    f"Safe ONNX runtime metadata inspection skipped: {exc}"
                )
        else:
            payload["capabilities"] = {
                "note": (
                    "Runtime capabilities are not executed during safe non-deserializing "
                    "artifact inspection."
                )
            }

        emit_rendered_output(
            payload,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title=f"MetrivaAI Model Artifact Inspection ({inspection.path.name})",
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@model_app.command("evaluate")
def model_evaluate(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to saved model artifact.")],
    data: Annotated[Path, typer.Option("--data", "-d", help="Path to CSV/JSON/Parquet dataset.")],
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Target column name.")
    ] = None,
    feature: Annotated[
        list[str] | None,
        typer.Option("--feature", help="Optional explicit feature column name (repeatable)."),
    ] = None,
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Task type override.")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="Primary metric ID.")] = None,
    additional_metric: Annotated[
        list[str] | None,
        typer.Option("--additional-metric", help="Additional metric ID (repeatable)."),
    ] = None,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional sample limit.")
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
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json|html.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Optional output file path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
) -> None:
    """Evaluate a saved ML model against a labeled or clustering dataset."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        loaded = load_tabular_dataset(
            data,
            target_column=target,
            feature_columns=feature or None,
            sample_size=sample_size,
            seed=effective_seed,
        )
        adapter = load_model_for_cli(model, trust_model=trust_model, framework=framework)
        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.evaluate_model(
                adapter,
                loaded.X,
                y_test=loaded.y,
                task_type=task_type,
                primary_metric=metric,
                additional_metrics=additional_metric or None,
                random_seed=effective_seed,
            )
        if loaded.warnings:
            result = result.model_copy(update={"warnings": [*result.warnings, *loaded.warnings]})
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Model Evaluation Report",
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@model_app.command("robustness")
def model_robustness(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to saved model artifact.")],
    data: Annotated[Path, typer.Option("--data", "-d", help="Path to evaluation dataset.")],
    target: Annotated[str, typer.Option("--target", "-t", help="Target column name.")],
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Task type override.")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="Primary metric ID.")] = None,
    strategy: Annotated[
        list[PerturbationStrategy] | None,
        typer.Option("--strategy", help="Perturbation strategy (repeatable)."),
    ] = None,
    intensity: Annotated[
        list[float] | None,
        typer.Option("--intensity", help="Perturbation intensity in (0, 5] (repeatable)."),
    ] = None,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional sample limit.")
    ] = None,
    seed: Annotated[
        int | None, typer.Option("--seed", help="Deterministic random seed.")
    ] = None,
    trust_model: Annotated[
        bool, typer.Option("--trust-model", help="Allow trusted artifact load.")
    ] = False,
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
            "--fail-on-findings", help="Exit with code 5 on HIGH/CRITICAL findings."
        ),
    ] = False,
) -> None:
    """Run controlled robustness tests comparing baseline vs. perturbed model scores."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        loaded = load_tabular_dataset(
            data, target_column=target, sample_size=sample_size, seed=effective_seed
        )
        adapter = load_model_for_cli(model, trust_model=trust_model)
        rob_cfg = RobustnessConfig(
            scenarios=strategy
            or [
                PerturbationStrategy.GAUSSIAN_NOISE,
                PerturbationStrategy.SMALL_VARIATION,
                PerturbationStrategy.SCALING_VARIATION,
            ],
            intensities=intensity or [0.05, 0.15],
            sample_size=sample_size,
            random_seed=effective_seed,
        )
        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.run_robustness_test(
                adapter,
                loaded.X,
                loaded.y,
                task_type=task_type,
                primary_metric=metric,
                config=rob_cfg,
                feature_names=loaded.feature_names,
            )
        severe = any(
            f.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL} for f in result.findings
        )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Model Robustness Report",
            has_actionable_findings=severe,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@model_app.command("perturbation")
def model_perturbation(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to saved model artifact.")],
    data: Annotated[Path, typer.Option("--data", "-d", help="Path to input dataset.")],
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Optional target column to drop.")
    ] = None,
    strategy: Annotated[
        list[PerturbationStrategy] | None,
        typer.Option("--strategy", help="Perturbation strategy (repeatable)."),
    ] = None,
    intensity: Annotated[
        float, typer.Option("--intensity", help="Perturbation intensity.")
    ] = 0.10,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional sample limit.")
    ] = None,
    seed: Annotated[
        int | None, typer.Option("--seed", help="Deterministic random seed.")
    ] = None,
    trust_model: Annotated[
        bool, typer.Option("--trust-model", help="Allow trusted artifact load.")
    ] = False,
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json|html.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Optional output file path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
) -> None:
    """Measure prediction consistency, label flips, and feature sensitivity under perturbations."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        loaded = load_tabular_dataset(
            data, target_column=target, sample_size=sample_size, seed=effective_seed
        )
        adapter = load_model_for_cli(model, trust_model=trust_model)
        pert_cfg = PerturbationConfig(
            strategies=strategy
            or [PerturbationStrategy.GAUSSIAN_NOISE, PerturbationStrategy.FEATURE_MASKING],
            intensity=intensity,
            sample_size=sample_size,
            random_seed=effective_seed,
        )
        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.run_perturbation_analysis(
                adapter,
                loaded.X,
                feature_names=loaded.feature_names,
                config=pert_cfg,
            )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Perturbation Analysis Report",
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@model_app.command("drift")
def model_drift(
    ctx: typer.Context,
    reference: Annotated[
        Path, typer.Option("--reference", "-r", help="Reference dataset path.")
    ],
    current: Annotated[Path, typer.Option("--current", "-c", help="Current dataset path.")],
    model: Annotated[
        Path | None, typer.Option("--model", "-m", help="Optional model artifact path.")
    ] = None,
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Optional target column for concept drift."),
    ] = None,
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Task type override.")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="Primary metric ID.")] = None,
    min_sample_size: Annotated[
        int, typer.Option("--min-sample-size", help="Small-sample warning threshold.")
    ] = 30,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional sample limit.")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed override.")] = None,
    trust_model: Annotated[
        bool, typer.Option("--trust-model", help="Allow trusted artifact load.")
    ] = False,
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
            "--fail-on-findings", help="Exit with code 5 on HIGH/CRITICAL drift findings."
        ),
    ] = False,
) -> None:
    """Detect covariate, prediction, and labeled concept drift between datasets."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        ref_loaded = load_tabular_dataset(
            reference,
            target_column=target,
            sample_size=sample_size,
            seed=effective_seed,
            allow_empty=True,
        )
        cur_loaded = load_tabular_dataset(
            current,
            target_column=target,
            sample_size=sample_size,
            seed=effective_seed,
            allow_empty=True,
        )
        if ref_loaded.feature_names and cur_loaded.feature_names and (
            ref_loaded.feature_names != cur_loaded.feature_names
        ):
            raise DatasetError(
                "Reference and current datasets have mismatched columns.",
                context={
                    "reference": list(ref_loaded.feature_names),
                    "current": list(cur_loaded.feature_names),
                },
            )
        adapter = (
            load_model_for_cli(model, trust_model=trust_model)
            if model is not None
            else None
        )
        drift_cfg = DriftConfig(min_sample_size=min_sample_size, random_seed=effective_seed)
        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.detect_model_drift(
                ref_loaded.X,
                cur_loaded.X,
                model=adapter,
                y_reference=ref_loaded.y,
                y_current=cur_loaded.y,
                task_type=task_type,
                primary_metric=metric,
                feature_names=ref_loaded.feature_names or None,
                config=drift_cfg,
            )
        severe = any(
            f.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL} for f in result.findings
        )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Drift Detection Report",
            has_actionable_findings=severe,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@model_app.command("explain")
def model_explain(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to saved model artifact.")],
    data: Annotated[Path, typer.Option("--data", "-d", help="Path to feature dataset.")],
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Optional target column.")
    ] = None,
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Task type override.")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="Primary metric ID.")] = None,
    n_repeats: Annotated[int, typer.Option("--n-repeats", help="Permutation repeats.")] = 5,
    sample_size: Annotated[
        int, typer.Option("--sample-size", help="Max samples to explain.")
    ] = 200,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed override.")] = None,
    use_shap: Annotated[
        bool, typer.Option("--shap", help="Use optional SHAP when installed.")
    ] = False,
    trust_model: Annotated[
        bool, typer.Option("--trust-model", help="Allow trusted artifact load.")
    ] = False,
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json|html.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Optional output file path.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
) -> None:
    """Compute global feature importance and local prediction explanations."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        loaded = load_tabular_dataset(
            data, target_column=target, sample_size=sample_size, seed=effective_seed
        )
        adapter = load_model_for_cli(model, trust_model=trust_model)
        exp_cfg = ExplainabilityConfig(
            sample_size=sample_size,
            n_repeats=n_repeats,
            random_seed=effective_seed,
            use_shap_if_available=use_shap,
        )
        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.explain_model(
                adapter,
                loaded.X,
                y=loaded.y,
                task_type=task_type,
                primary_metric=metric,
                feature_names=loaded.feature_names,
                config=exp_cfg,
            )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Explainability Report",
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@model_app.command("test")
def model_test(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to saved model artifact.")],
    data: Annotated[Path, typer.Option("--data", "-d", help="Baseline/evaluation dataset path.")],
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Target column name.")
    ] = None,
    current: Annotated[
        Path | None,
        typer.Option("--current", help="Optional current dataset path for drift testing."),
    ] = None,
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Task type override.")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="Primary metric ID.")] = None,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional sample limit.")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed override.")] = None,
    trust_model: Annotated[
        bool, typer.Option("--trust-model", help="Allow trusted artifact load.")
    ] = False,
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
            "--fail-on-findings", help="Exit with code 5 on HIGH/CRITICAL findings."
        ),
    ] = False,
) -> None:
    """Execute unified AdvancedTestingEngine (quality, robustness, drift, explainability)."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        loaded = load_tabular_dataset(
            data, target_column=target, sample_size=sample_size, seed=effective_seed
        )
        cur_loaded = (
            load_tabular_dataset(
                current, target_column=target, sample_size=sample_size, seed=effective_seed
            )
            if current is not None
            else None
        )
        adapter = load_model_for_cli(model, trust_model=trust_model)
        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.run_advanced_testing(
                adapter,
                X=loaded.X,
                y=loaded.y,
                X_reference=loaded.X if cur_loaded is not None else None,
                y_reference=loaded.y if cur_loaded is not None else None,
                X_current=cur_loaded.X if cur_loaded is not None else None,
                y_current=cur_loaded.y if cur_loaded is not None else None,
                task_type=task_type,
                primary_metric=metric,
                feature_names=loaded.feature_names,
            )
        severe = any(
            f.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL} for f in result.findings
        )
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Unified Advanced Testing Report",
            has_actionable_findings=severe,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@model_app.command("audit")
def model_audit(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to saved model artifact.")],
    data: Annotated[Path, typer.Option("--data", "-d", help="Dataset path or image directory.")],
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Target column name.")
    ] = None,
    current: Annotated[
        Path | None, typer.Option("--current", help="Optional current drift dataset.")
    ] = None,
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Model domain: tabular|vision|nlp|time_series."),
    ] = None,
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Task type override.")
    ] = None,
    input_format: Annotated[
        str | None,
        typer.Option("--input-format", help="Dataset format: auto|csv|json|npz|npy|image_dir."),
    ] = None,
    text_col: Annotated[
        str | None, typer.Option("--text-col", help="Text column name for NLP CSV/JSON datasets.")
    ] = None,
    timestamp_col: Annotated[
        str | None,
        typer.Option("--timestamp-col", help="Timestamp column for time series datasets."),
    ] = None,
    forecast_horizon: Annotated[
        int | None,
        typer.Option("--forecast-horizon", help="Forecast horizon for time series tasks."),
    ] = None,
    annotation_format: Annotated[
        str | None,
        typer.Option("--annotation-format", help="Annotation format for vision object detection."),
    ] = None,
    adversarial: Annotated[
        bool,
        typer.Option(
            "--adversarial/--no-adversarial",
            help="Run bounded empirical defensive perturbation tests.",
        ),
    ] = False,
    epsilon: Annotated[
        float,
        typer.Option("--epsilon", help="Bounded perturbation budget for adversarial testing."),
    ] = 0.05,
    metric: Annotated[str | None, typer.Option("--metric", help="Primary metric ID.")] = None,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional sample limit.")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed override.")] = None,
    trust_model: Annotated[
        bool, typer.Option("--trust-model", help="Allow trusted artifact load.")
    ] = False,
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
            "--fail-on-findings", help="Exit with code 5 on HIGH/CRITICAL findings."
        ),
    ] = False,
) -> None:
    """Execute a complete end-to-end local model audit via `MetrivaClient.audit_model()`."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        resolved_dom = resolve_cli_domain(domain, task_type)
        adapter = load_model_for_cli(model, trust_model=trust_model)
        if resolved_dom == ModelDomain.TABULAR and not (
            data.is_dir() or (input_format is not None and input_format != "auto")
        ):
            loaded = load_tabular_dataset(
                data, target_column=target, sample_size=sample_size, seed=effective_seed
            )
            cur_loaded = (
                load_tabular_dataset(
                    current, target_column=target, sample_size=sample_size, seed=effective_seed
                )
                if current is not None
                else None
            )
            with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
                adv_cfg = (
                    AdversarialTestConfig(
                        enabled=True,
                        regime=TestRegime.ADVERSARIAL_ROBUSTNESS,
                        domain=ModelDomain.TABULAR,
                        epsilon=epsilon,
                        random_seed=effective_seed,
                    )
                    if adversarial
                    else None
                )
                report = client.audit_model(
                    adapter,
                    loaded.X,
                    y=loaded.y,
                    X_reference=loaded.X if cur_loaded is not None else None,
                    y_reference=loaded.y if cur_loaded is not None else None,
                    X_current=cur_loaded.X if cur_loaded is not None else None,
                    y_current=cur_loaded.y if cur_loaded is not None else None,
                    domain=ModelDomain.TABULAR,
                    task_type=task_type,
                    primary_metric=metric,
                    feature_names=loaded.feature_names,
                    include_adversarial=adversarial,
                    adversarial_config=adv_cfg,
                )
        else:
            dom_loaded = load_domain_dataset(
                data,
                domain=resolved_dom,
                task_type=task_type,
                target_column=target,
                text_column=text_col,
                timestamp_column=timestamp_col,
                input_format=input_format,
                sample_size=sample_size,
                seed=effective_seed,
            )
            cur_dom = (
                load_domain_dataset(
                    current,
                    domain=resolved_dom,
                    task_type=task_type,
                    target_column=target,
                    text_column=text_col,
                    timestamp_column=timestamp_col,
                    input_format=input_format,
                    sample_size=sample_size,
                    seed=effective_seed,
                )
                if current is not None
                else None
            )
            u_cfg = UniversalAuditConfig()
            if resolved_dom == ModelDomain.TIME_SERIES and forecast_horizon is not None:
                u_cfg = u_cfg.model_copy(
                    update={
                        "time_series": u_cfg.time_series.model_copy(
                            update={"forecast_horizon": forecast_horizon}
                        )
                    }
                )
            elif resolved_dom == ModelDomain.VISION and annotation_format is not None:
                u_cfg = u_cfg.model_copy(
                    update={
                        "vision": u_cfg.vision.model_copy(
                            update={"annotation_format": annotation_format}
                        )
                    }
                )
            adv_cfg_dom = (
                AdversarialTestConfig(
                    enabled=True,
                    regime=TestRegime.ADVERSARIAL_ROBUSTNESS,
                    domain=resolved_dom,
                    epsilon=epsilon,
                    random_seed=effective_seed,
                )
                if adversarial
                else None
            )
            with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
                report = client.audit_model(
                    adapter,
                    dom_loaded.X,
                    y=dom_loaded.y,
                    X_current=cur_dom.X if cur_dom is not None else None,
                    y_current=cur_dom.y if cur_dom is not None else None,
                    domain=resolved_dom,
                    task_type=task_type,
                    primary_metric=metric,
                    feature_names=dom_loaded.feature_names or None,
                    timestamp_column=dom_loaded.timestamp_column,
                    timestamps=dom_loaded.timestamps,
                    test_timestamps=cur_dom.timestamps if cur_dom is not None else None,
                    annotations=dom_loaded.annotations,
                    include_adversarial=adversarial,
                    universal_config=u_cfg,
                    adversarial_config=adv_cfg_dom,
                )
        severe = any(
            f.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL} for f in report.findings
        )
        emit_rendered_output(
            report,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Complete Model Audit Report",
            has_actionable_findings=severe,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@model_app.command("generalization")
def model_generalization(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to saved model artifact.")],
    train_data: Annotated[
        Path | None, typer.Option("--train-data", help="Path to training dataset.")
    ] = None,
    test_data: Annotated[
        Path | None, typer.Option("--test-data", help="Path to validation/test dataset.")
    ] = None,
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Target column name.")
    ] = None,
    task_type: Annotated[
        str | None, typer.Option("--task-type", help="Task type override.")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="Primary metric ID.")] = None,
    learning_curve: Annotated[
        bool,
        typer.Option(
            "--learning-curve/--no-learning-curve",
            help="Generate learning curves when estimator cloning/retraining is supported.",
        ),
    ] = True,
    train_size: Annotated[
        list[float] | None,
        typer.Option(
            "--train-size",
            help="Fractional training subset size in (0, 1] (repeatable).",
        ),
    ] = None,
    n_splits: Annotated[
        int, typer.Option("--n-splits", help="Cross-validation/repeat splits for learning curves.")
    ] = 3,
    gap_threshold: Annotated[
        float | None,
        typer.Option("--gap-threshold", help="Override significant generalization gap threshold."),
    ] = None,
    sample_size: Annotated[
        int | None, typer.Option("--sample-size", help="Optional deterministic sample limit.")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed override.")] = None,
    trust_model: Annotated[
        bool, typer.Option("--trust-model", help="Allow trusted artifact load.")
    ] = False,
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
            help="Exit with code 5 when overfitting, underfitting, or high variance is detected.",
        ),
    ] = False,
) -> None:
    """Detect overfitting, underfitting, generalization gaps, and learning curves."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        effective_seed, overrides = _client_seed_overrides(state, seed)
        tr_loaded = (
            load_tabular_dataset(
                train_data, target_column=target, sample_size=sample_size, seed=effective_seed
            )
            if train_data is not None
            else None
        )
        te_loaded = (
            load_tabular_dataset(
                test_data, target_column=target, sample_size=sample_size, seed=effective_seed
            )
            if test_data is not None
            else None
        )
        if tr_loaded is not None and te_loaded is not None and (
            tr_loaded.feature_names != te_loaded.feature_names
        ):
            raise DatasetError(
                "Training and validation/test datasets have mismatched feature columns.",
                context={
                    "train": list(tr_loaded.feature_names),
                    "test": list(te_loaded.feature_names),
                },
            )

        adapter = load_model_for_cli(model, trust_model=trust_model)
        lc_cfg = LearningCurveConfig(
            enabled=learning_curve,
            train_sizes=train_size or [0.2, 0.4, 0.6, 0.8, 1.0],
            n_splits=n_splits,
            random_seed=effective_seed,
        )
        gen_cfg = GeneralizationConfig(
            primary_metric=metric,
            learning_curve=lc_cfg,
            random_seed=effective_seed,
            gap_threshold=gap_threshold,
        )

        with MetrivaClient(config_path=state.config_path, overrides=overrides) as client:
            result = client.analyze_generalization(
                adapter,
                X_train=tr_loaded.X if tr_loaded is not None else None,
                y_train=tr_loaded.y if tr_loaded is not None else None,
                X_test=te_loaded.X if te_loaded is not None else None,
                y_test=te_loaded.y if te_loaded is not None else None,
                task_type=task_type,
                primary_metric=metric,
                config=gen_cfg,
                learning_curve=learning_curve,
                random_seed=effective_seed,
            )

        merged_warnings = [
            *result.warnings,
            *(tr_loaded.warnings if tr_loaded is not None else ()),
            *(te_loaded.warnings if te_loaded is not None else ()),
        ]
        if merged_warnings != result.warnings:
            result = result.model_copy(
                update={"warnings": list(dict.fromkeys(merged_warnings))}
            )

        actionable = result.diagnosis in {
            GeneralizationDiagnosis.OVERFITTING,
            GeneralizationDiagnosis.UNDERFITTING,
            GeneralizationDiagnosis.HIGH_VARIANCE,
        }
        emit_rendered_output(
            result,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Overfitting & Underfitting Detection Report",
            has_actionable_findings=actionable,
            fail_on_findings=fail_on_findings,
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["model_app"]
