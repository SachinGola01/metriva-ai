"""Tests for CLI root entrypoint, help/version, doctor, config, report export, and exit codes."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from metriva import __version__
from metriva.cli.exit_codes import ExitCode
from metriva.cli.main import app

RUNNER = CliRunner()


@pytest.mark.cli
def test_cli_help_version_and_subcommand_registration() -> None:
    """Verify root help, --version, subcommand help, and console-script entry point."""
    res_help = RUNNER.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    for cmd_name in ("model", "data", "report", "config", "doctor"):
        assert cmd_name in res_help.output

    res_ver = RUNNER.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert __version__ in res_ver.output

    for group in ("model", "data", "report", "config"):
        sub = RUNNER.invoke(app, [group, "--help"])
        assert sub.exit_code == 0

    cli_bin = shutil.which("metriva")
    if cli_bin is not None:
        proc = subprocess.run([cli_bin, "--version"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0
        assert __version__ in proc.stdout


@pytest.mark.cli
def test_cli_doctor_diagnostics_and_no_secret_exposure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `metriva doctor` reports environment safely with zero network calls or secrets."""

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("CLI must not initiate unexpected network connections.")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setenv("MY_SUPER_SECRET_TOKEN", "top-secret-value-12345")

    res = RUNNER.invoke(app, ["doctor", "--format", "json"])
    assert res.exit_code == int(ExitCode.SUCCESS), res.output
    assert "top-secret-value-12345" not in res.output

    payload = json.loads(res.output)
    assert payload["metriva_version"] == __version__
    assert payload["local_first"] is True
    assert payload["configuration_status"] == "ok"
    assert payload["core_dependencies"]["typer"] is not None
    assert payload["supported_frameworks"]["scikit_learn"] is True


@pytest.mark.cli
def test_cli_config_show_validate_init_and_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `config show`, `config validate`, `config init`, and overwrite/env precedence."""
    cfg_path = tmp_path / "metriva.json"
    init_res = RUNNER.invoke(app, ["config", "init", "--output", str(cfg_path), "--format", "json"])
    assert init_res.exit_code == 0, init_res.output
    assert cfg_path.is_file()

    # Refuses silent overwrite when --overwrite is omitted
    dup_res = RUNNER.invoke(app, ["config", "init", "--output", str(cfg_path), "--format", "json"])
    assert dup_res.exit_code == int(ExitCode.CONFIGURATION_ERROR)

    val_res = RUNNER.invoke(app, ["config", "validate", str(cfg_path), "--format", "json"])
    assert val_res.exit_code == 0, val_res.output
    assert json.loads(val_res.output)["status"] == "valid"

    # Precedence: METRIVA_EVALUATION__RANDOM_SEED overrides file defaults; --seed overrides env
    monkeypatch.setenv("METRIVA_EVALUATION__RANDOM_SEED", "77")
    show_env = RUNNER.invoke(
        app, ["--config", str(cfg_path), "config", "show", "--format", "json"]
    )
    assert show_env.exit_code == 0, show_env.output
    assert json.loads(show_env.output)["core"]["evaluation"]["random_seed"] == 77

    show_flag = RUNNER.invoke(
        app, ["--seed", "123", "--config", str(cfg_path), "config", "show", "--format", "json"]
    )
    assert show_flag.exit_code == 0, show_flag.output
    assert json.loads(show_flag.output)["core"]["evaluation"]["random_seed"] == 123

    # Invalid configuration file exits with code 3
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text('{"unknown_section": true}', encoding="utf-8")
    bad_res = RUNNER.invoke(app, ["config", "validate", str(bad_cfg), "--format", "json"])
    assert bad_res.exit_code == int(ExitCode.CONFIGURATION_ERROR)


@pytest.mark.cli
def test_cli_report_export_formats_overwrite_and_errors(tmp_path: Path) -> None:
    """Verify human, JSON, HTML export, overwrite guard, and invalid JSON/NaN rejection."""
    src_json = tmp_path / "eval_report.json"
    src_json.write_text(
        json.dumps(
            {
                "task_type": "binary_classification",
                "sample_count": 20,
                "metrics": {"accuracy": 0.95},
                "findings": [{"severity": "low", "title": "Test finding"}],
                "warnings": ["Minor calibration warning"],
            }
        ),
        encoding="utf-8",
    )

    human_res = RUNNER.invoke(app, ["report", "export", str(src_json), "--format", "human"])
    assert human_res.exit_code == 0, human_res.output
    assert "0.9500" in human_res.output
    assert "Test finding" in human_res.output

    html_out = tmp_path / "reports" / "out.html"
    html_res = RUNNER.invoke(
        app,
        ["report", "export", str(src_json), "--format", "html", "--output", str(html_out)],
    )
    assert html_res.exit_code == 0, html_res.output
    assert html_out.is_file()
    html_text = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "0.95" in html_text

    # Overwrite protection blocks second write unless --overwrite is passed
    no_ow = RUNNER.invoke(
        app,
        ["report", "export", str(src_json), "--format", "html", "--output", str(html_out)],
    )
    assert no_ow.exit_code == int(ExitCode.GENERAL_ERROR)

    with_ow = RUNNER.invoke(
        app,
        [
            "report",
            "export",
            str(src_json),
            "--format",
            "json",
            "--output",
            str(html_out),
            "--overwrite",
        ],
    )
    assert with_ow.exit_code == 0

    # NaN in input JSON fails strict serialization
    nan_json = tmp_path / "nan.json"
    nan_json.write_text('{"metrics": {"accuracy": NaN}}', encoding="utf-8")
    nan_res = RUNNER.invoke(app, ["report", "export", str(nan_json), "--format", "json"])
    assert nan_res.exit_code == int(ExitCode.GENERAL_ERROR)

    # Invalid CLI arguments exit cleanly with code 2
    bad_args = RUNNER.invoke(app, ["data", "audit"])
    assert bad_args.exit_code == int(ExitCode.INVALID_ARGUMENTS)
