"""Comprehensive Phase 12 tests for ReportingEngine, visualizations, exports, history, and SDK."""

from __future__ import annotations

import builtins
import csv
import importlib.util
import io
import json
import socket
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split

import metriva
from metriva.benchmarking import BenchmarkConfig
from metriva.core.exceptions import ReportingError, SecurityError
from metriva.reporting import (
    CSV_TABLE_COLUMNS,
    REPORT_SCHEMA_VERSION,
    LocalAuditHistoryStore,
    ReportBuilder,
    ReportConfig,
    ReportTheme,
    StructuredAuditReport,
    StructuredComparisonReport,
    VisualizationStatus,
    export_csv_tables,
    export_report,
    is_pdf_exporter_available,
    load_structured_report,
    render_csv_report,
    render_html_report,
    render_json_report,
)


def _build_full_audit_inputs() -> dict[str, Any]:
    """Deterministically generate all upstream MetrivaAI engine results cleanly."""
    X_raw, y_raw = make_classification(
        n_samples=160,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=42,
    )
    cols = [f"f_{i}" for i in range(6)]
    X_df = pd.DataFrame(X_raw, columns=cols)
    X_tr, X_te, y_tr, y_te = train_test_split(X_df, y_raw, test_size=0.35, random_state=42)
    # Deterministic missing cells on test split for missing-value visualization
    X_dq = X_te.copy()
    X_dq.iloc[0, 0] = np.nan
    X_dq.iloc[1, 1] = np.nan

    clf = LogisticRegression(max_iter=400, random_state=42)
    clf.fit(X_tr, y_tr)

    X_cur = X_te.copy()
    X_cur["f_0"] = X_cur["f_0"] + 2.5

    with metriva.MetrivaClient() as client:
        ev = client.evaluate_model(
            clf,
            X_te,
            y_te,
            task_type="binary_classification",
            additional_metrics=[
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "specificity",
                "mcc",
            ],
        )
        dq = client.audit_data_quality(X_dq, target=y_te)
        gen = client.analyze_generalization(
            clf, X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te, learning_curve=True
        )
        rob = client.run_robustness_test(clf, X_te, y_te, task_type="binary_classification")
        pert = client.run_perturbation_analysis(clf, X_te, task_type="binary_classification")
        dr = client.detect_model_drift(
            X_tr,
            X_cur,
            model=clf,
            y_reference=y_tr,
            y_current=y_te,
            task_type="binary_classification",
        )
        xai = client.explain_model(clf, X_te, y=y_te)
        bench = client.benchmark_engine.benchmark(
            client.load_model(clf),
            X_te,
            config=BenchmarkConfig(
                warmup_iterations=1,
                measured_iterations=5,
                single_sample_iterations=5,
            ),
        )
        audit = client.audit_model(
            clf,
            X_test=X_te,
            y_test=y_te,
            X_reference=X_tr,
            y_reference=y_tr,
            X_current=X_cur,
            y_current=y_te,
            generalization=gen,
            benchmark=bench,
            task_type="binary_classification",
        )

    return {
        "clf": clf,
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_te": X_te,
        "y_te": y_te,
        "X_cur": X_cur,
        "ev": ev,
        "dq": dq,
        "gen": gen,
        "rob": rob,
        "pert": pert,
        "dr": dr,
        "xai": xai,
        "bench": bench,
        "audit": audit,
    }


@pytest.mark.unit
def test_build_full_audit_report_sections_charts_and_honest_explainability() -> None:
    """Verify full A-K sections, ROC/PR/CM/learning charts, and strict non-SHAP provenance."""
    bundle = _build_full_audit_inputs()
    builder = ReportBuilder()
    structured = builder.build_audit_report(
        bundle["audit"],
        data_quality=bundle["dq"],
        drift=bundle["dr"],
        explainability=bundle["xai"],
        robustness=bundle["rob"],
        perturbation=bundle["pert"],
        benchmark=bundle["bench"],
        generalization=bundle["gen"],
    )
    assert isinstance(structured, StructuredAuditReport)
    ex = structured.executive_summary
    assert ex.audit_id == bundle["audit"].audit_id
    assert ex.overall_health_score is not None
    assert ex.score_coverage > 0.9
    assert ex.deployment_readiness

    # Section B health dims all evaluated cleanly
    dims = structured.health["dimensions"]
    assert len(dims) == 6
    assert all(d["available"] is True for d in dims.values())

    # Section C classification metrics + confusion matrix + ROC & PR curves
    assert "accuracy" in structured.performance["metrics"]
    assert structured.performance["confusion_matrix"] is not None
    assert structured.performance["probability_summary"]["has_roc_curve"] is True
    assert structured.performance["probability_summary"]["has_pr_curve"] is True

    # Sections D-K populated accurately
    assert structured.data_quality["available"] is True
    assert structured.generalization["available"] is True
    assert structured.generalization["learning_curve"]["executed"] is True
    assert structured.robustness["available"] is True
    assert structured.drift["available"] is True
    assert structured.explainability["available"] is True
    # Explainability must never mislabel permutation/native importances as SHAP
    assert structured.explainability["shap_requested"] is False
    assert "shap" not in structured.explainability["methods_executed"]
    assert structured.deployment["available"] is True
    assert isinstance(structured.limitations, dict)

    chart_map = {c.chart_id: c for c in structured.visualizations}
    for cid in (
        "health_gauge",
        "health_dimensions",
        "confusion_matrix",
        "roc_curve",
        "pr_curve",
        "train_vs_validation",
        "learning_curves",
        "data_quality_issues",
        "missing_values",
        "feature_importance",
        "drift_distribution",
        "robustness_perturbation",
        "prediction_latency",
        "recommendation_priority",
    ):
        assert cid in chart_map
        assert chart_map[cid].status == VisualizationStatus.AVAILABLE


@pytest.mark.unit
def test_regression_metrics_and_missing_chart_data_handling() -> None:
    """Verify regression metric rendering and honest UNAVAILABLE markers when data is absent."""
    X, y = make_regression(n_samples=80, n_features=4, noise=1.5, random_state=7)
    X_df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    reg = LinearRegression().fit(X_df, y)

    with metriva.MetrivaClient() as client:
        ev = client.evaluate_model(
            reg,
            X_df,
            y,
            task_type="regression",
            additional_metrics=["mae", "mse", "r2", "mape", "explained_variance"],
        )

    rep = ReportBuilder().build_audit_report(ev)
    assert rep.performance["task_type"] == "regression"
    for mid in ("mae", "mse", "rmse", "r2", "explained_variance"):
        assert mid in rep.performance["metrics"]

    # Missing dimensions must NEVER become zero and missing charts must be explicit
    assert rep.health["overall_score"] is None
    assert rep.health["status"] == "inconclusive"
    assert rep.health["dimensions"]["generalization"]["score"] is None
    assert rep.health["dimensions"]["generalization"]["available"] is False

    chart_map = {c.chart_id: c for c in rep.visualizations}
    for missing_cid in (
        "confusion_matrix",
        "roc_curve",
        "pr_curve",
        "learning_curves",
        "drift_distribution",
    ):
        assert chart_map[missing_cid].status == VisualizationStatus.UNAVAILABLE
        assert chart_map[missing_cid].unavailable_reason


@pytest.mark.unit
def test_comparison_report_constraints_winner_and_exports(tmp_path: Path) -> None:
    """Verify Phase 10 ModelComparisonResult structured report, HTML dashboard, PDF, JSON, CSV."""
    X_raw, y_raw = make_classification(n_samples=100, n_features=5, random_state=19)
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.3, random_state=19)
    m1 = LogisticRegression(C=0.5, max_iter=300, random_state=19).fit(X_tr, y_tr)
    m2 = LogisticRegression(C=5.0, max_iter=300, random_state=19).fit(X_tr, y_tr)

    with metriva.MetrivaClient() as client:
        comp = client.compare_models(
            {"logreg_reg": m1, "logreg_flex": m2},
            X_te,
            y_te,
            X_train=X_tr,
            y_train=y_tr,
            run_generalization=True,
            run_robustness=True,
            run_benchmark=True,
        )

    assert isinstance(comp.to_structured_report(), StructuredComparisonReport)
    dash = comp.show()
    html_out = comp.export(tmp_path / "cmp.html", format="html")
    assert html_out.is_file()
    html_txt = dash.to_html()
    assert "logreg_reg" in html_txt
    assert "logreg_flex" in html_txt
    assert "comparison_ranking" in html_txt

    csv_text = render_csv_report(comp, table="comparison_metrics")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert set(rows[0].keys()) == set(CSV_TABLE_COLUMNS["comparison_metrics"])


@pytest.mark.unit
def test_html_xss_escaping_offline_assets_and_secret_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify standalone offline HTML, XSS escaping, secret redaction, and zero network calls."""

    def _forbid_net(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Reporting must NEVER make external network connections.")

    monkeypatch.setattr(socket, "create_connection", _forbid_net)

    adversarial_payload = {
        "model_name": '</script><img src=x onerror="alert(1)">',
        "task_type": "binary_classification",
        "sample_count": 25,
        "metrics": {"accuracy": 0.91},
        "api_key": "super-secret-api-key-999999",
        "raw_records": [[1, 2, 3], [4, 5, 6]],
        "findings": [{"severity": "high", "title": "<script>evil()</script>"}],
        "warnings": ["bearer sk-abc1234567890xyz secret warning"],
    }
    html_text = render_html_report(
        adversarial_payload,
        config=ReportConfig(theme=ReportTheme.DARK),
    )
    assert "<!DOCTYPE html>" in html_text
    assert 'data-theme="dark"' in html_text
    # Zero unescaped injected tags or external CDNs
    assert "<script>evil()</script>" not in html_text
    assert '<img src=x onerror="alert(1)">' not in html_text
    assert "https://cdn" not in html_text
    assert "super-secret-api-key-999999" not in html_text
    assert "[REDACTED]" in html_text
    assert "[OMITTED_RAW_DATA]" in html_text
    assert "\\u003c/script\\u003e" in html_text

    out_file = tmp_path / "safe.html"
    _, saved = export_report(adversarial_payload, output_format="html", output_path=out_file)
    assert saved == out_file
    assert saved.is_file()


@pytest.mark.unit
def test_pdf_export_json_roundtrip_and_csv_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PDF bytes & optional-dependency fallback, JSON schema round-trip, and CSV tables."""
    bundle = _build_full_audit_inputs()
    audit = bundle["audit"]

    # JSON structured round-trip
    json_path = tmp_path / "structured.json"
    export_report(audit, output_format="json", output_path=json_path, structured_json=True)
    raw_doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert raw_doc["metadata"]["schema_version"] == REPORT_SCHEMA_VERSION
    reloaded = load_structured_report(str(json_path))
    assert isinstance(reloaded, StructuredAuditReport)
    assert reloaded.executive_summary.audit_id == audit.audit_id

    # CSV exports + column verification
    csv_summary_path = tmp_path / "audit_summary.csv"
    export_report(audit, output_format="csv", output_path=csv_summary_path)
    reader = csv.DictReader(io.StringIO(csv_summary_path.read_text(encoding="utf-8")))
    assert tuple(reader.fieldnames or ()) == CSV_TABLE_COLUMNS["summary"]
    assert any(r["section"] == "health_dimensions" for r in reader)

    written_tables = export_csv_tables(audit, tmp_path / "csv_suite")
    assert "health_dimensions" in written_tables
    assert "evaluation_metrics" in written_tables
    assert "recommendations" in written_tables

    # Real PDF export if reportlab installed (always installed in .[dev])
    if is_pdf_exporter_available():
        pdf_path = tmp_path / "report.pdf"
        _msg, saved_pdf = export_report(audit, output_format="pdf", output_path=pdf_path)
        assert saved_pdf == pdf_path
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-1.")
        assert len(pdf_bytes) > 1500

    # Verify clean optional dependency error when reportlab missing WITHOUT breaking HTML/JSON
    orig_find_spec = importlib.util.find_spec
    orig_import = builtins.__import__

    def _hide_reportlab_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("reportlab"):
            return None
        return orig_find_spec(name, *args, **kwargs)

    def _hide_reportlab_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("reportlab"):
            raise ImportError("No module named 'reportlab'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _hide_reportlab_spec)
    monkeypatch.setattr(builtins, "__import__", _hide_reportlab_import)

    with pytest.raises(ReportingError) as exc_info:
        export_report(audit, output_format="pdf", output_path=tmp_path / "missing.pdf")
    assert "reportlab" in exc_info.value.message.lower()

    # Other formats still work cleanly even when PDF dependency is unavailable
    still_json = render_json_report(audit)
    assert json.loads(still_json)["audit_id"] == audit.audit_id


@pytest.mark.unit
def test_local_audit_history_save_load_filter_corruption_and_comparison(tmp_path: Path) -> None:
    """Verify history lifecycle, filtering, corrupt index recovery, and run comparison."""
    hist_dir = tmp_path / "history"
    store = LocalAuditHistoryStore(hist_dir)

    X_raw, y_raw = make_classification(n_samples=120, n_features=4, random_state=3)
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.3, random_state=3)
    m_v1 = LogisticRegression(C=0.05, max_iter=200, random_state=3).fit(X_tr, y_tr)
    m_v2 = LogisticRegression(C=5.0, max_iter=200, random_state=3).fit(X_tr, y_tr)

    with metriva.MetrivaClient() as client:
        rep_v1 = client.audit_model(
            m_v1, X_test=X_te, y_test=y_te, save_history=True, history_dir=hist_dir
        )
        rep_v2 = client.audit_model(m_v2, X_test=X_te, y_test=y_te, save_history=False)

    e1_list, w1 = store.list_entries()
    assert len(e1_list) == 1
    assert not w1

    e2 = store.save(rep_v2, history_id="run_v2_custom")
    assert e2.history_id == "run_v2_custom"

    # Load by history ID
    loaded_meta, loaded_report = store.load("run_v2_custom")
    assert loaded_meta.audit_id == rep_v2.audit_id
    assert isinstance(loaded_report, StructuredAuditReport)

    # Filter by model & future date window
    all_entries, _ = store.list_entries(model_name="LogisticRegression")
    assert len(all_entries) == 2
    future_entries, _ = store.list_entries(
        since=(datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    )
    assert len(future_entries) == 0

    # Compare two historical runs cleanly
    cmp = store.compare(e1_list[0].history_id, "run_v2_custom")
    assert cmp.compatible is True
    assert cmp.health_score_delta is not None
    assert any(d.metric_name == "accuracy" for d in cmp.metric_deltas)

    # Corrupt index.json gracefully without discarding valid payloads
    (hist_dir / "index.json").write_text("{broken json!!!", encoding="utf-8")
    recovered, rec_warnings = store.list_entries()
    assert len(recovered) == 2
    assert rec_warnings

    # SecurityError on path traversal
    with pytest.raises(SecurityError):
        store.load("../escape")
    with pytest.raises(SecurityError):
        export_report(rep_v1, output_format="html", output_path=tmp_path / ".." / "escape.html")


@pytest.mark.unit
def test_sdk_no_duplicate_execution_no_mutation_and_report_methods(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify report.show()/export() reuse structured results cleanly without re-auditing."""
    X_raw, y_raw = make_classification(n_samples=90, n_features=4, random_state=11)
    X_df = pd.DataFrame(X_raw, columns=["c0", "c1", "c2", "c3"])
    X_snap = X_df.copy(deep=True)
    y_snap = y_raw.copy()
    model = LogisticRegression(max_iter=300, random_state=11).fit(X_df, y_raw)

    with metriva.MetrivaClient() as client:
        report = client.audit_model(model=model, X_test=X_df, y_test=y_raw)

        # Sabotage evaluation engine to prove show()/export() NEVER rerun underlying audit engines
        def _must_not_rerun(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Reporting must never rerun underlying audit engines.")

        monkeypatch.setattr(client.evaluation_engine, "evaluate", _must_not_rerun)
        monkeypatch.setattr(client.advanced_testing_engine, "run", _must_not_rerun)

        dash = report.show()
        assert "<!DOCTYPE html>" in dash.to_html()
        html_file = report.export(tmp_path / "audit.html", format="html")
        json_file = report.export(tmp_path / "audit.json", format="json")
        csv_file = report.export(tmp_path / "audit.csv", format="csv")
        assert html_file.is_file()
        assert json_file.is_file()
        assert csv_file.is_file()
        if is_pdf_exporter_available():
            pdf_file = report.export(tmp_path / "audit.pdf", format="pdf")
            assert pdf_file.read_bytes().startswith(b"%PDF-1.")

    pd.testing.assert_frame_equal(X_df, X_snap)
    np.testing.assert_array_equal(y_raw, y_snap)
    assert sys.version_info >= (3, 10)
