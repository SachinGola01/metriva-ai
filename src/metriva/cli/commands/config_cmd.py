"""Configuration management CLI commands (`metriva config show|validate|init`)."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.core.config import MetrivaConfig
from metriva.core.config_loader import load_config_file
from metriva.core.exceptions import ConfigurationError
from metriva.core.validation import validate_path
from metriva.reporting import ReportExportFormat
from metriva.sdk import load_sdk_config

config_app = typer.Typer(help="Inspect, validate, and initialize MetrivaAI configuration files.")


@config_app.command("show")
def config_show(
    ctx: typer.Context,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Configuration file path.")
    ] = None,
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json|html.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Optional output file.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing output file.")
    ] = False,
) -> None:
    """Display effective MetrivaAI configuration with secret redaction."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        cfg_path = config or state.config_path
        overrides = (
            {"evaluation": {"random_seed": state.seed}} if state.seed is not None else None
        )
        sdk_cfg = load_sdk_config(config_path=cfg_path, overrides=overrides)
        redacted = sdk_cfg.to_redacted_dict()
        emit_rendered_output(
            redacted,
            fmt=fmt,
            output_path=output,
            overwrite=overwrite,
            state=state,
            title="MetrivaAI Effective Configuration (Redacted)",
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@config_app.command("validate")
def config_validate(
    ctx: typer.Context,
    path: Annotated[
        Path, typer.Argument(help="Path to a YAML or JSON configuration file.")
    ],
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json|html.")
    ] = None,
) -> None:
    """Validate a MetrivaAI YAML or JSON configuration file."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        validated_path = validate_path(path, field_name="path")
        if not validated_path.is_file():
            raise ConfigurationError(
                f"Configuration file does not exist: '{validated_path}'.",
                context={"path": str(validated_path)},
            )
        raw_data = load_config_file(validated_path)
        try:
            cfg = MetrivaConfig.model_validate(raw_data)
        except Exception as exc:
            raise ConfigurationError(
                f"Invalid configuration in '{validated_path}': {exc}",
                context={"path": str(validated_path)},
                cause=exc,
            ) from exc
        payload: dict[str, Any] = {
            "status": "valid",
            "path": str(validated_path),
            "config": cfg.to_redacted_dict(),
        }
        emit_rendered_output(
            payload,
            fmt=fmt,
            state=state,
            title="MetrivaAI Configuration Validation",
        )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


@config_app.command("init")
def config_init(
    ctx: typer.Context,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Destination config file path (.json or .yaml/.yml).",
        ),
    ] = Path("metriva.json"),
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Overwrite existing config file.")
    ] = False,
    format: Annotated[
        str | None, typer.Option("--format", help="Output format: human|json.")
    ] = None,
) -> None:
    """Initialize a default local MetrivaAI configuration file safely."""
    state: CLIState = ctx.obj
    fmt = resolve_format(format, state)
    try:
        target = validate_path(output, field_name="output")
        if target.exists() and not overwrite:
            raise ConfigurationError(
                f"Configuration file '{target}' already exists. Pass `--overwrite` to replace it.",
                context={"path": str(target)},
            )

        default_cfg = MetrivaConfig().to_redacted_dict()
        suffix = target.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            if importlib.util.find_spec("yaml") is None:
                raise ConfigurationError(
                    "PyYAML is required to initialize `.yaml` files. "
                    "Use `.json` or install `metriva-ai[yaml]`."
                )
            yaml_mod = importlib.import_module("yaml")
            rendered_file = yaml_mod.safe_dump(default_cfg, sort_keys=False)
        elif suffix == ".json":
            rendered_file = json.dumps(default_cfg, indent=2, allow_nan=False) + "\n"
        else:
            raise ConfigurationError(
                f"Unsupported configuration file extension '{suffix or 'none'}'. "
                "Use `.json` or `.yaml`."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered_file, encoding="utf-8")

        result_payload = {
            "status": "initialized",
            "path": str(target),
            "format": suffix.lstrip("."),
        }
        if fmt == ReportExportFormat.JSON:
            emit_rendered_output(result_payload, fmt=fmt, state=state)
        else:
            emit_rendered_output(
                result_payload,
                fmt=fmt,
                state=state,
                title="MetrivaAI Configuration Initialized",
            )
    except Exception as exc:
        handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["config_app"]
