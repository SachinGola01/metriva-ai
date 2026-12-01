"""Documented CLI exit codes and deterministic exception mapping for MetrivaAI."""

from __future__ import annotations

from enum import IntEnum

from metriva.core.exceptions import (
    ConfigurationError,
    DatasetError,
    ModelLoadError,
)
from metriva.sdk import (
    MissingDependencyError,
    PerturbationError,
    ReportingError,
    SecurityError,
    SerializationError,
    UnsupportedModelError,
    ValidationError,
)


class ExitCode(IntEnum):
    """Stable exit codes for MetrivaAI CLI commands."""

    SUCCESS = 0
    GENERAL_ERROR = 1
    INVALID_ARGUMENTS = 2
    CONFIGURATION_ERROR = 3
    UNSUPPORTED_OR_SECURITY = 4
    FINDINGS_ATTENTION = 5


def exit_code_for_exception(exc: BaseException) -> ExitCode:
    """Map an exception deterministically to a documented CLI exit code."""
    if isinstance(exc, ConfigurationError):
        return ExitCode.CONFIGURATION_ERROR
    if isinstance(
        exc,
        (
            SecurityError,
            UnsupportedModelError,
            MissingDependencyError,
            ModelLoadError,
            DatasetError,
        ),
    ):
        return ExitCode.UNSUPPORTED_OR_SECURITY
    if isinstance(exc, (ValidationError, PerturbationError)):
        return ExitCode.INVALID_ARGUMENTS
    if isinstance(exc, (SerializationError, ReportingError)):
        return ExitCode.GENERAL_ERROR
    return ExitCode.GENERAL_ERROR


EXIT_CODE_DESCRIPTIONS: dict[int, str] = {
    int(ExitCode.SUCCESS): "Operation completed successfully (warnings allowed by default).",
    int(ExitCode.GENERAL_ERROR): "General runtime, evaluation, or reporting error.",
    int(ExitCode.INVALID_ARGUMENTS): "Invalid CLI arguments, flags, or input parameters.",
    int(ExitCode.CONFIGURATION_ERROR): "Invalid, unreadable, or missing configuration.",
    int(ExitCode.UNSUPPORTED_OR_SECURITY): (
        "Unsupported model/format, missing dependency, missing file, or blocked unsafe artifact."
    ),
    int(ExitCode.FINDINGS_ATTENTION): (
        "Audit or validation findings detected when `--fail-on-findings` is enabled."
    ),
}


__all__ = [
    "EXIT_CODE_DESCRIPTIONS",
    "ExitCode",
    "exit_code_for_exception",
]
