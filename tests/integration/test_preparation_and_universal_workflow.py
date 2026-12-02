"""Integration tests covering SDK end-to-end messy dataset preparation, audits, and reporting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from metriva.reporting import ReportBuilder, export_report, render_human_report
from metriva.sdk import (
    MetrivaClient,
    ModelCompatibilityStatus,
    PreparationConfig,
    PreparationMode,
    SDKError,
)


@pytest.mark.integration
def test_sdk_end_to_end_messy_classification_audit_and_reports(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 60
    x_clean = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": rng.normal(1.0, 1.5, size=n),
            "f3": rng.uniform(0.0, 10.0, size=n),
        }
    )
    y = ((x_clean["f1"] + 0.4 * x_clean["f2"]) > 0.3).astype(int).to_numpy()
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(n_estimators=15, random_state=42)),
        ]
    )
    clf.fit(x_clean.to_numpy(), y)

    # Dirty evaluation DataFrame (NaN, inf, numeric strings) matching the 3 features
    dirty = x_clean.copy()
    dirty.loc[0, "f1"] = np.nan
    dirty.loc[1, "f2"] = np.inf
    dirty["f3"] = dirty["f3"].astype(object)
    dirty.loc[2, "f3"] = "bad_value"
    dirty["target"] = y

    with MetrivaClient() as client:
        # 1. Inspect before modifying anything
        insp = client.inspect_dataset_preparation(
            dirty, model=clf, config=PreparationConfig(target_column="target")
        )
        assert insp.compatibility is not None
        assert insp.compatibility.has_internal_scaler is True
        assert insp.compatibility.status == ModelCompatibilityStatus.REQUIRES_PREPROCESSING

        # 2. Run audit with auto_prepare=True (non-mutating, skips double scaling)
        report = client.audit_model(
            clf,
            dirty,
            preparation_config=PreparationConfig(
                mode=PreparationMode.AUTOMATIC, target_column="target"
            ),
            auto_prepare=True,
            include_drift=False,
            additional_metrics=["precision", "recall", "f1", "roc_auc"],
        )

    assert report.preparation_outcome is not None
    assert report.preparation_outcome.prepared_summary.missing_cell_count == 0
    assert report.execution_metadata.get("preparation_applied") is True
    assert report.evaluation is not None
    assert "f1" in report.evaluation.metrics

    # 3. Verify StructuredAuditReport, HTML, Human Text, and JSON exports include provenance
    structured = ReportBuilder().build_audit_report(report)
    assert structured.data_preparation["available"] is True
    assert structured.data_preparation["random_seed"] == 42

    html_path = tmp_path / "prepared_audit.html"
    export_report(structured, output_format="html", output_path=html_path, overwrite=True)
    html_text = html_path.read_text(encoding="utf-8")
    assert "Data Preparation" in html_text
    assert "clean_string_tokens" in html_text or "impute_numeric_missing" in html_text

    human_text = render_human_report(structured)
    assert "Data Preparation (seed=42)" in human_text


@pytest.mark.integration
def test_sdk_blocks_incompatible_3v4_dataset_with_actionable_error() -> None:
    X4 = np.random.default_rng(0).normal(size=(24, 4))
    y4 = np.array([0, 1] * 12)
    pipe = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(random_state=0))]).fit(
        X4, y4
    )

    X3_df = pd.DataFrame(
        {"c1": [1.0, 2.0, 3.0, 4.0], "c2": [2.0, 3.0, 4.0, 5.0], "c3": [3.0, 4.0, 5.0, 6.0]}
    )
    y_eval = np.array([0, 1, 0, 1])

    with MetrivaClient() as client, pytest.raises(SDKError) as exc_info:
        client.audit_model(pipe, X3_df, y_eval, auto_prepare=True)

    err = exc_info.value
    assert "expects 4" in str(err) or "4" in str(err)
    assert "actionable_error" in err.context
    assert err.context["actionable_error"]["problem_category"] == "model_compatibility"


@pytest.mark.integration
def test_sdk_regression_and_nlp_messy_preparation_workflows() -> None:
    # Regression workflow
    reg_df = pd.DataFrame(
        {
            "size": [100.0, 150.0, np.nan, 250.0, 300.0, 350.0, 400.0, 450.0],
            "rooms": [2.0, 3.0, 3.0, np.inf, 5.0, 6.0, 7.0, 8.0],
            "target": [200.0, 300.0, 350.0, 450.0, 600.0, 700.0, 800.0, 900.0],
        }
    )
    reg_model = Ridge().fit(
        [[100.0, 2.0], [200.0, 3.0], [300.0, 5.0], [400.0, 7.0]], [200.0, 400.0, 600.0, 800.0]
    )
    with MetrivaClient() as client:
        rep = client.audit_model(
            reg_model,
            reg_df,
            task_type="regression",
            auto_prepare=True,
            preparation_config=PreparationConfig(
                mode=PreparationMode.AUTOMATIC, target_column="target"
            ),
            include_drift=False,
        )
    assert rep.evaluation is not None
    assert "rmse" in rep.evaluation.metrics

    # NLP domain warning preserves free-text semantics
    nlp_df = pd.DataFrame(
        {
            "text": [
                "  Loved this product highly recommend to everyone  ",
                "Broken on arrival terrible experience never buying again",
                "Works as advertised solid build quality overall ",
                "Awful customer service slow shipping damaged box ",
            ],
            "label": [1, 0, 1, 0],
        }
    )
    with MetrivaClient() as client:
        insp = client.inspect_dataset_preparation(
            nlp_df,
            config=PreparationConfig(
                mode=PreparationMode.ASSISTED, domain="nlp", target_column="label"
            ),
        )
    assert any("NLP" in w for w in insp.plan.warnings)
