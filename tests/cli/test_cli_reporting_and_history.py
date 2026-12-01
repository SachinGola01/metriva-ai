"""CLI tests for `metriva report show`, `metriva report export`, and `metriva report history`."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

import metriva
from metriva.cli.exit_codes import ExitCode
from metriva.cli.main import app
from metriva.reporting import is_pdf_exporter_available

RUNNER = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _create_saved_audit_json(target_dir: Path) -> Path:
    X, y = make_classification(n_samples=90, n_features=4, random_state=21)
    model = LogisticRegression(max_iter=300, random_state=21).fit(X, y)
    with metriva.MetrivaClient() as client:
        rep = client.audit_model(model=model, X_test=X, y_test=y)
        return client.save_result(rep, target_dir / "audit.json")


@pytest.mark.cli
def test_cli_report_help_show_export_and_security_guards(tmp_path: Path) -> None:
    """Verify help text, `report show`, HTML/PDF/JSON/CSV exports, and traversal rejection."""
    for args in (
        ["report", "--help"],
        ["report", "show", "--help"],
        ["report", "export", "--help"],
        ["report", "history", "--help"],
    ):
        res = RUNNER.invoke(app, args)
        assert res.exit_code == 0, res.output

    show_help = _strip_ansi(RUNNER.invoke(app, ["report", "show", "--help"]).output)
    assert "--input" in show_help
    assert "--theme" in show_help

    audit_json = _create_saved_audit_json(tmp_path)

    # `metriva report show --input audit.json`
    dash_html = tmp_path / "dashboard.html"
    show_res = RUNNER.invoke(
        app,
        [
            "report",
            "show",
            "--input",
            str(audit_json),
            "--theme",
            "dark",
            "--output",
            str(dash_html),
        ],
    )
    assert show_res.exit_code == 0, show_res.output
    assert dash_html.is_file()
    assert 'data-theme="dark"' in dash_html.read_text(encoding="utf-8")

    # `metriva report export --input audit.json --format html|csv|json|pdf`
    html_out = tmp_path / "audit_report.html"
    res_html = RUNNER.invoke(
        app,
        [
            "report",
            "export",
            "--input",
            str(audit_json),
            "--format",
            "html",
            "--output",
            str(html_out),
        ],
    )
    assert res_html.exit_code == 0, res_html.output
    assert "A. Executive Summary" in html_out.read_text(encoding="utf-8")

    csv_out = tmp_path / "audit_metrics.csv"
    res_csv = RUNNER.invoke(
        app,
        [
            "report",
            "export",
            "--input",
            str(audit_json),
            "--format",
            "csv",
            "--table",
            "evaluation_metrics",
            "--output",
            str(csv_out),
        ],
    )
    assert res_csv.exit_code == 0, res_csv.output
    rows = list(csv.DictReader(io.StringIO(csv_out.read_text(encoding="utf-8"))))
    assert any(r["metric_id"] == "accuracy" for r in rows)

    json_out = tmp_path / "structured.json"
    res_json = RUNNER.invoke(
        app,
        [
            "report",
            "export",
            "--input",
            str(audit_json),
            "--format",
            "json",
            "--structured-json",
            "--output",
            str(json_out),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    assert "executive_summary" in json.loads(json_out.read_text(encoding="utf-8"))

    if is_pdf_exporter_available():
        pdf_out = tmp_path / "audit_report.pdf"
        res_pdf = RUNNER.invoke(
            app,
            [
                "report",
                "export",
                "--input",
                str(audit_json),
                "--format",
                "pdf",
                "--output",
                str(pdf_out),
            ],
        )
        assert res_pdf.exit_code == 0, res_pdf.output
        assert pdf_out.read_bytes().startswith(b"%PDF-1.")

    # PDF without --output fails cleanly with ValidationError exit code 2
    no_out_pdf = RUNNER.invoke(
        app,
        ["report", "export", "--input", str(audit_json), "--format", "pdf"],
    )
    assert no_out_pdf.exit_code == int(ExitCode.INVALID_ARGUMENTS)

    # Path traversal rejected with SecurityError exit code 4
    trav_res = RUNNER.invoke(
        app,
        [
            "report",
            "export",
            "--input",
            str(audit_json),
            "--format",
            "html",
            "--output",
            str(tmp_path / ".." / "escape.html"),
        ],
    )
    assert trav_res.exit_code == int(ExitCode.UNSUPPORTED_OR_SECURITY)


@pytest.mark.cli
def test_cli_report_history_save_filter_load_and_compare(tmp_path: Path) -> None:
    """Verify `metriva report history` save, filter, load, and comparison flows."""
    audit_json = _create_saved_audit_json(tmp_path)
    hist_dir = tmp_path / "hist"

    s1 = RUNNER.invoke(
        app,
        [
            "report",
            "history",
            "--history-dir",
            str(hist_dir),
            "--save-from",
            str(audit_json),
            "--format",
            "json",
        ],
    )
    assert s1.exit_code == 0, s1.output
    id1 = json.loads(s1.output)["history_id"]

    s2 = RUNNER.invoke(
        app,
        [
            "report",
            "history",
            "--history-dir",
            str(hist_dir),
            "--save-from",
            str(audit_json),
            "--format",
            "json",
        ],
    )
    assert s2.exit_code == 0, s2.output
    id2 = json.loads(s2.output)["history_id"]

    listed = RUNNER.invoke(
        app,
        [
            "report",
            "history",
            "--history-dir",
            str(hist_dir),
            "--model",
            "LogisticRegression",
            "--format",
            "json",
        ],
    )
    assert listed.exit_code == 0, listed.output
    assert json.loads(listed.output)["count"] == 2

    loaded = RUNNER.invoke(
        app,
        ["report", "history", "--history-dir", str(hist_dir), "--load", id1, "--format", "json"],
    )
    assert loaded.exit_code == 0, loaded.output
    assert json.loads(loaded.output)["entry"]["history_id"] == id1

    compared = RUNNER.invoke(
        app,
        [
            "report",
            "history",
            "--history-dir",
            str(hist_dir),
            "--compare",
            id1,
            "--with",
            id2,
            "--format",
            "json",
        ],
    )
    assert compared.exit_code == 0, compared.output
    cmp_doc = json.loads(compared.output)
    assert cmp_doc["compatible"] is True
