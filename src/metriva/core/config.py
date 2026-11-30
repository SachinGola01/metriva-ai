"""Centralized configuration schemas for MetrivaAI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from metriva.core.constants import (
    DEFAULT_LOGGER_NAME,
    DEFAULT_MAX_MODEL_SIZE_MB,
    DEFAULT_PROJECT_NAME,
    DEFAULT_RANDOM_SEED,
    DEFAULT_REPORT_DIR,
)
from metriva.core.enums import ExecutionMode, LogFormat, LogLevel, ReportFormat, TaskType
from metriva.core.logging import normalize_logger_name, redact_sensitive_data
from metriva.core.validation import (
    normalize_task_type,
    validate_non_empty_string,
    validate_path,
)


class _StrictConfigModel(BaseModel):
    """Base configuration section forbidding unknown keys and validating assignments."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )


class ProjectSettings(_StrictConfigModel):
    """Project-level execution settings."""

    name: str = DEFAULT_PROJECT_NAME
    execution_mode: ExecutionMode = ExecutionMode.LOCAL
    workspace_dir: Path | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return validate_non_empty_string(value, "project.name")

    @field_validator("workspace_dir", mode="after")
    @classmethod
    def _validate_workspace_dir(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return validate_path(value, field_name="project.workspace_dir")


class EvaluationSettings(_StrictConfigModel):
    """Default evaluation settings."""

    default_task: TaskType = TaskType.BINARY_CLASSIFICATION
    random_seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)

    @field_validator("default_task", mode="before")
    @classmethod
    def _validate_default_task(cls, value: TaskType | str) -> TaskType:
        return normalize_task_type(value)


class LoggingSettings(_StrictConfigModel):
    """Centralized logging settings."""

    level: LogLevel = LogLevel.INFO
    format: LogFormat = LogFormat.STRUCTURED
    logger_name: str = DEFAULT_LOGGER_NAME

    @field_validator("level", mode="before")
    @classmethod
    def _validate_level(cls, value: LogLevel | str) -> LogLevel:
        if isinstance(value, LogLevel):
            return value
        return LogLevel(str(value).strip().upper())

    @field_validator("format", mode="before")
    @classmethod
    def _validate_format(cls, value: LogFormat | str) -> LogFormat:
        if isinstance(value, LogFormat):
            return value
        return LogFormat(str(value).strip().lower())

    @field_validator("logger_name")
    @classmethod
    def _validate_logger_name(cls, value: str) -> str:
        return normalize_logger_name(value)


class SecuritySettings(_StrictConfigModel):
    """Local-first security settings."""

    local_execution: bool = True
    allow_unsafe_model_formats: bool = False
    max_model_size_mb: int = Field(default=DEFAULT_MAX_MODEL_SIZE_MB, gt=0)
    redact_sensitive_logs: bool = True


class ReportingSettings(_StrictConfigModel):
    """Default report generation settings."""

    default_format: ReportFormat = ReportFormat.HTML
    output_dir: Path = Field(default_factory=lambda: Path(DEFAULT_REPORT_DIR))

    @field_validator("default_format", mode="before")
    @classmethod
    def _validate_default_format(cls, value: ReportFormat | str) -> ReportFormat:
        if isinstance(value, ReportFormat):
            return value
        return ReportFormat(str(value).strip().lower())

    @field_validator("output_dir", mode="after")
    @classmethod
    def _validate_output_dir(cls, value: Path) -> Path:
        return validate_path(value, field_name="reporting.output_dir")


class MetrivaConfig(_StrictConfigModel):
    """Root configuration object shared across CLI, Python SDK, and Web/Local Agent."""

    project: ProjectSettings = Field(default_factory=ProjectSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    reporting: ReportingSettings = Field(default_factory=ReportingSettings)

    def to_redacted_dict(self) -> dict[str, Any]:
        """Return a JSON-safe, redacted representation of the configuration."""
        dumped = self.model_dump(mode="json")
        return dict(redact_sensitive_data(dumped))


def extract_explicit_config_overrides(config: MetrivaConfig) -> dict[str, Any]:
    """Extract only fields explicitly provided on a MetrivaConfig instance."""
    overrides: dict[str, Any] = {}
    for section_name in config.model_fields_set:
        section_value = getattr(config, section_name)
        if isinstance(section_value, BaseModel):
            nested = section_value.model_dump(exclude_unset=True)
            if nested:
                overrides[section_name] = nested
        else:
            overrides[section_name] = section_value
    return overrides


__all__ = [
    "EvaluationSettings",
    "LoggingSettings",
    "MetrivaConfig",
    "ProjectSettings",
    "ReportingSettings",
    "SecuritySettings",
    "extract_explicit_config_overrides",
]
