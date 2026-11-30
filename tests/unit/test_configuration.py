"""Unit tests for configuration precedence, YAML/JSON loading, and env overrides."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from metriva.core import (
    ConfigurationError,
    ExecutionMode,
    LogFormat,
    LogLevel,
    MetrivaConfig,
    ReportFormat,
    TaskType,
    load_config,
    load_config_file,
    load_env_overrides,
)
from metriva.core.config import EvaluationSettings, ProjectSettings


@pytest.mark.unit
def test_configuration_built_in_defaults() -> None:
    """Verify built-in local-first defaults when no file, env, or overrides exist."""
    cfg = load_config(environ={})
    assert cfg.project.name == "MetrivaAI"
    assert cfg.project.execution_mode == ExecutionMode.LOCAL
    assert cfg.evaluation.default_task == TaskType.BINARY_CLASSIFICATION
    assert cfg.evaluation.random_seed == 42
    assert cfg.logging.level == LogLevel.INFO
    assert cfg.logging.format == LogFormat.STRUCTURED
    assert cfg.security.local_execution is True
    assert cfg.reporting.default_format == ReportFormat.HTML


@pytest.mark.unit
def test_configuration_precedence_order(tmp_path: Path) -> None:
    """Verify precedence: programmatic > env > file > built-in defaults."""
    yaml_file = tmp_path / "metriva.yaml"
    yaml_file.write_text(
        """
project:
  name: FileProject
  execution_mode: local
evaluation:
  default_task: classification
  random_seed: 100
logging:
  level: WARNING
  format: human
security:
  local_execution: true
reporting:
  default_format: markdown
""".strip(),
        encoding="utf-8",
    )

    env = {
        "METRIVA_EVALUATION__RANDOM_SEED": "200",
        "METRIVA_LOGGING__LEVEL": "DEBUG",
    }

    # Layer 1-3 without programmatic overrides: env beats file, file beats defaults.
    cfg_from_file_and_env = load_config(config_path=yaml_file, environ=env)
    assert cfg_from_file_and_env.project.name == "FileProject"
    assert cfg_from_file_and_env.evaluation.default_task == TaskType.BINARY_CLASSIFICATION
    assert cfg_from_file_and_env.evaluation.random_seed == 200
    assert cfg_from_file_and_env.logging.level == LogLevel.DEBUG
    assert cfg_from_file_and_env.logging.format == LogFormat.HUMAN
    assert cfg_from_file_and_env.reporting.default_format == ReportFormat.MARKDOWN

    # Layer 4: explicit programmatic dict beats env and file.
    cfg_with_dict_override = load_config(
        config_path=yaml_file,
        environ=env,
        overrides={"logging": {"level": "ERROR"}, "reporting": {"default_format": "json"}},
    )
    assert cfg_with_dict_override.logging.level == LogLevel.ERROR
    assert cfg_with_dict_override.reporting.default_format == ReportFormat.JSON
    assert cfg_with_dict_override.evaluation.random_seed == 200
    assert cfg_with_dict_override.project.name == "FileProject"

    # Explicit MetrivaConfig overrides only fields explicitly set by caller.
    programmatic = MetrivaConfig(
        project=ProjectSettings(name="ProgrammaticProject"),
        evaluation=EvaluationSettings(random_seed=777),
    )
    cfg_with_model_override = load_config(
        config_path=yaml_file,
        environ=env,
        overrides=programmatic,
    )
    assert cfg_with_model_override.project.name == "ProgrammaticProject"
    assert cfg_with_model_override.evaluation.random_seed == 777
    assert cfg_with_model_override.logging.level == LogLevel.DEBUG
    assert cfg_with_model_override.reporting.default_format == ReportFormat.MARKDOWN


@pytest.mark.unit
def test_json_config_file_loading(tmp_path: Path) -> None:
    """Verify JSON configuration files load cleanly without YAML."""
    json_file = tmp_path / "metriva.json"
    json_file.write_text(
        json.dumps(
            {
                "project": {"name": "JsonProject"},
                "evaluation": {"default_task": "regression", "random_seed": 7},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(config_path=json_file, environ={})
    assert cfg.project.name == "JsonProject"
    assert cfg.evaluation.default_task == TaskType.REGRESSION
    assert cfg.evaluation.random_seed == 7


@pytest.mark.unit
@pytest.mark.parametrize(
    ("env_vars", "expected_seed", "expected_local"),
    [
        (
            {
                "METRIVA_EVALUATION__RANDOM_SEED": "99",
                "METRIVA_SECURITY__LOCAL_EXECUTION": "false",
            },
            99,
            False,
        ),
        ({"METRIVA_RANDOM_SEED": "17", "METRIVA_LOCAL_EXECUTION": "yes"}, 17, True),
    ],
)
def test_environment_variable_overrides(
    env_vars: dict[str, str],
    expected_seed: int,
    expected_local: bool,
) -> None:
    """Verify canonical and alias METRIVA_* environment overrides parse accurately."""
    cfg = load_config(environ=env_vars)
    assert cfg.evaluation.random_seed == expected_seed
    assert cfg.security.local_execution is expected_local


@pytest.mark.unit
def test_invalid_configurations_raise_configuration_error(tmp_path: Path) -> None:
    """Verify invalid files, unknown keys, and bad env overrides fail loudly."""
    with pytest.raises(ConfigurationError):
        load_config(config_path=tmp_path / "missing.yaml", environ={})

    bad_ext = tmp_path / "config.toml"
    bad_ext.write_text("[project]\nname='x'\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config_file(bad_ext)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config_file(bad_yaml)

    unknown_key_yaml = tmp_path / "unknown.yaml"
    unknown_key_yaml.write_text("project:\n  unknown_setting: true\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(config_path=unknown_key_yaml, environ={})

    with pytest.raises(ConfigurationError):
        load_env_overrides({"METRIVA_EVALUATION__RANDOM_SEED": "not-an-int"})

    with pytest.raises(ConfigurationError):
        load_env_overrides({"METRIVA_SECURITY__LOCAL_EXECUTION": "maybe"})

    with pytest.raises(ConfigurationError):
        load_env_overrides({"METRIVA_PROJECT__UNKNOWN_KEY": "value"})
