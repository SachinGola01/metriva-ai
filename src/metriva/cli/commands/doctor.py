"""Environment diagnostic command (`metriva doctor`) with zero secrets or network calls."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import importlib.util
import platform
import shutil
from pathlib import Path
from typing import Annotated, Any

import typer

from metriva import __version__
from metriva.cli.output import CLIState, emit_rendered_output, handle_cli_exception, resolve_format
from metriva.core.enums import FrameworkType
from metriva.sdk import get_environment_info, load_sdk_config


def collect_doctor_diagnostics(state: CLIState) -> dict[str, Any]:
    """Gather safe local environment, dependency, framework, CLI, and config status."""
    env_info = get_environment_info()
    core_packages: dict[str, str | None] = {}
    for pkg in ("pydantic", "numpy", "scikit-learn", "typer", "rich"):
        try:
            core_packages[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            core_packages[pkg] = None

    config_status = "ok"
    config_error: str | None = None
    execution_mode = "local"
    try:
        sdk_cfg = load_sdk_config(config_path=state.config_path)
        execution_mode = sdk_cfg.core.project.execution_mode.value
    except Exception as exc:
        config_status = "error"
        config_error = str(exc)

    frameworks = {
        fw.value: (
            True
            if fw == FrameworkType.SCIKIT_LEARN
            else (
                fw == FrameworkType.CUSTOM
                or importlib.util.find_spec(
                    {
                        FrameworkType.PYTORCH: "torch",
                        FrameworkType.TENSORFLOW: "tensorflow",
                        FrameworkType.XGBOOST: "xgboost",
                        FrameworkType.LIGHTGBM: "lightgbm",
                        FrameworkType.ONNX: "onnxruntime",
                    }.get(fw, "sklearn")
                )
                is not None
            )
        )
        for fw in FrameworkType
    }

    cli_exe = shutil.which("metriva")
    return {
        "metriva_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "execution_mode": execution_mode,
        "local_first": True,
        "cli_entry_point_found": cli_exe is not None,
        "cli_entry_point_path": cli_exe,
        "core_dependencies": core_packages,
        "optional_dependencies": env_info["optional_dependencies"],
        "supported_frameworks": frameworks,
        "configuration_status": config_status,
        "configuration_error": config_error,
        "config_path": str(state.config_path) if state.config_path is not None else None,
    }


def register(app: typer.Typer) -> None:
    """Register `metriva doctor` on the root CLI application."""

    @app.command("doctor")
    def doctor_cmd(
        ctx: typer.Context,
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
        """Inspect MetrivaAI installation, core/optional dependencies, and config status."""
        state: CLIState = ctx.obj
        fmt = resolve_format(format, state)
        try:
            diag = collect_doctor_diagnostics(state)
            emit_rendered_output(
                diag,
                fmt=fmt,
                output_path=output,
                overwrite=overwrite,
                state=state,
                title="MetrivaAI Environment Diagnostics",
            )
        except Exception as exc:
            handle_cli_exception(exc, fmt=fmt, state=state)


__all__ = ["collect_doctor_diagnostics", "register"]
