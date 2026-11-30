"""Configuration file loading, environment overrides, and precedence resolution.

Precedence order (highest to lowest):
1. Explicit programmatic configuration
2. Environment variables (`METRIVA_*`)
3. Configuration file (YAML or JSON)
4. Built-in defaults
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from metriva.core.config import MetrivaConfig, extract_explicit_config_overrides
from metriva.core.constants import ENV_PREFIX
from metriva.core.exceptions import ConfigurationError
from metriva.core.exceptions import ValidationError as MetrivaValidationError
from metriva.core.validation import validate_path

_BOOLEAN_TRUE = frozenset({"1", "true", "yes", "on"})
_BOOLEAN_FALSE = frozenset({"0", "false", "no", "off"})

_KNOWN_CONFIG_SECTIONS: frozenset[str] = frozenset(
    {"project", "evaluation", "logging", "security", "reporting"}
)

# Canonical mapping of `METRIVA_<SECTION>__<FIELD>` -> (section, field, parser_kind)
_ENV_FIELD_SPECS: dict[str, tuple[str, str, str]] = {
    "PROJECT__NAME": ("project", "name", "str"),
    "PROJECT__EXECUTION_MODE": ("project", "execution_mode", "str"),
    "PROJECT__WORKSPACE_DIR": ("project", "workspace_dir", "str_or_none"),
    "EVALUATION__DEFAULT_TASK": ("evaluation", "default_task", "str"),
    "EVALUATION__RANDOM_SEED": ("evaluation", "random_seed", "int"),
    "LOGGING__LEVEL": ("logging", "level", "str"),
    "LOGGING__FORMAT": ("logging", "format", "str"),
    "LOGGING__LOGGER_NAME": ("logging", "logger_name", "str"),
    "SECURITY__LOCAL_EXECUTION": ("security", "local_execution", "bool"),
    "SECURITY__ALLOW_UNSAFE_MODEL_FORMATS": ("security", "allow_unsafe_model_formats", "bool"),
    "SECURITY__MAX_MODEL_SIZE_MB": ("security", "max_model_size_mb", "int"),
    "SECURITY__REDACT_SENSITIVE_LOGS": ("security", "redact_sensitive_logs", "bool"),
    "REPORTING__DEFAULT_FORMAT": ("reporting", "default_format", "str"),
    "REPORTING__OUTPUT_DIR": ("reporting", "output_dir", "str"),
}

# Ergonomic single-underscore aliases for common top-level environment overrides
_ENV_ALIASES: dict[str, str] = {
    "PROJECT_NAME": "PROJECT__NAME",
    "EXECUTION_MODE": "PROJECT__EXECUTION_MODE",
    "WORKSPACE_DIR": "PROJECT__WORKSPACE_DIR",
    "DEFAULT_TASK": "EVALUATION__DEFAULT_TASK",
    "RANDOM_SEED": "EVALUATION__RANDOM_SEED",
    "LOG_LEVEL": "LOGGING__LEVEL",
    "LOG_FORMAT": "LOGGING__FORMAT",
    "LOCAL_EXECUTION": "SECURITY__LOCAL_EXECUTION",
    "REPORT_FORMAT": "REPORTING__DEFAULT_FORMAT",
}


def _parse_env_value(raw: str, kind: str, env_name: str) -> Any:
    """Parse a raw environment variable string according to its expected type."""
    cleaned = raw.strip()
    if kind == "str":
        return cleaned
    if kind == "str_or_none":
        if cleaned.lower() in {"", "none", "null"}:
            return None
        return cleaned
    if kind == "bool":
        lowered = cleaned.lower()
        if lowered in _BOOLEAN_TRUE:
            return True
        if lowered in _BOOLEAN_FALSE:
            return False
        raise ConfigurationError(
            f"Invalid boolean value for environment variable '{env_name}': {raw!r}.",
            context={"env_var": env_name},
        )
    if kind == "int":
        try:
            return int(cleaned)
        except ValueError as exc:
            raise ConfigurationError(
                f"Invalid integer value for environment variable '{env_name}': {raw!r}.",
                context={"env_var": env_name},
                cause=exc,
            ) from exc
    raise ConfigurationError(f"Unsupported environment parser kind '{kind}'.")


def _deep_merge(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating the input dictionaries."""
    merged: dict[str, Any] = dict(base)
    for key, value in updates.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = dict(value) if isinstance(value, Mapping) else value
    return merged


def load_config_file(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML (optional PyYAML) or JSON configuration file into a mapping."""
    try:
        path = validate_path(config_path, must_exist=True, field_name="config_path")
    except Exception as exc:
        raise ConfigurationError(
            f"Configuration file error: {exc}",
            context={"config_path": str(config_path)},
            cause=exc,
        ) from exc

    suffix = path.suffix.lower()
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(
            f"Unable to read configuration file '{path}'.",
            context={"config_path": str(path)},
            cause=exc,
        ) from exc

    parsed: Any
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise ConfigurationError(
                "PyYAML is required to load YAML configuration files. "
                "Install optional support with `pip install 'metriva-ai[yaml]'`.",
                context={"config_path": str(path)},
                cause=exc,
            ) from exc
        try:
            parsed = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Invalid YAML syntax in configuration file '{path}'.",
                context={"config_path": str(path)},
                cause=exc,
            ) from exc
    elif suffix == ".json":
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"Invalid JSON syntax in configuration file '{path}'.",
                context={"config_path": str(path)},
                cause=exc,
            ) from exc
    else:
        raise ConfigurationError(
            f"Unsupported configuration file extension '{path.suffix}'. "
            "Expected '.yaml', '.yml', or '.json'.",
            context={"config_path": str(path)},
        )

    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ConfigurationError(
            f"Configuration file '{path}' must contain a top-level mapping/object.",
            context={"config_path": str(path), "parsed_type": type(parsed).__name__},
        )
    return parsed


def load_env_overrides(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Extract and validate MetrivaAI configuration overrides from environment variables."""
    env_source = os.environ if environ is None else environ
    overrides: dict[str, Any] = {}

    for raw_key, raw_value in env_source.items():
        if not raw_key.startswith(ENV_PREFIX):
            continue
        suffix = raw_key[len(ENV_PREFIX) :].upper()
        canonical_key = _ENV_ALIASES.get(suffix, suffix)

        if canonical_key in _ENV_FIELD_SPECS:
            section, field_name, kind = _ENV_FIELD_SPECS[canonical_key]
            parsed_value = _parse_env_value(raw_value, kind, raw_key)
            section_dict = overrides.setdefault(section, {})
            section_dict[field_name] = parsed_value
            continue

        if "__" in canonical_key:
            section_candidate = canonical_key.split("__", 1)[0].lower()
            if section_candidate in _KNOWN_CONFIG_SECTIONS:
                raise ConfigurationError(
                    f"Unknown MetrivaAI configuration environment variable '{raw_key}'.",
                    context={"env_var": raw_key},
                )

    return overrides


def load_config(
    *,
    config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | MetrivaConfig | None = None,
    environ: Mapping[str, str] | None = None,
) -> MetrivaConfig:
    """Resolve MetrivaConfig using strict 4-tier precedence.

    1. Explicit programmatic configuration (`overrides`)
    2. Environment variables (`METRIVA_*`)
    3. Configuration file (`config_path`)
    4. Built-in defaults
    """
    merged: dict[str, Any] = {}

    if config_path is not None:
        file_data = load_config_file(config_path)
        merged = _deep_merge(merged, file_data)

    env_data = load_env_overrides(environ=environ)
    if env_data:
        merged = _deep_merge(merged, env_data)

    if overrides is not None:
        if isinstance(overrides, MetrivaConfig):
            prog_data = extract_explicit_config_overrides(overrides)
        elif isinstance(overrides, Mapping):
            prog_data = dict(overrides)
        else:
            raise ConfigurationError(
                "Programmatic configuration overrides must be a mapping or MetrivaConfig.",
                context={"type": type(overrides).__name__},
            )
        merged = _deep_merge(merged, prog_data)

    try:
        return MetrivaConfig.model_validate(merged)
    except (PydanticValidationError, MetrivaValidationError) as exc:
        raise ConfigurationError(
            f"Invalid MetrivaAI configuration: {exc}",
            cause=exc,
        ) from exc


__all__ = [
    "load_config",
    "load_config_file",
    "load_env_overrides",
]
