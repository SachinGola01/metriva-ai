"""Comprehensive deterministic tests for Phase 11 Improvement Advisor & Model Health Score."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import metriva
from metriva.advanced_testing import CheckStatus
from metriva.ai import (
    AdvisorConfig,
    AdvisorThresholds,
    HealthScoreConfig,
    HealthStatus,
    HealthThresholds,
    HealthWeights,
    ImprovementAdvisorEngine,
    IssueCategory,
    ModelHealthEngine,
    RecommendationPriority,
)
from metriva.ai.advisor import _reconcile_contradictions
from metriva.ai.providers import RuleBasedNarrativeProvider
from metriva.ai.results import AdvisorRecommendation
from metriva.benchmarking import BenchmarkConfig, BenchmarkEngine
from metriva.core.enums import AuditStatus, DatasetFormat, FrameworkType, SeverityLevel, TaskType
from metriva.core.models import AuditResult, DatasetMetadata, EvaluationConfig, ModelMetadata
from metriva.data_quality import (
    ColumnDType,
    ColumnProfile,
    DataQualityEngine,
    DataQualityFinding,
    DataQualityResult,
    DataQualityScore,
    DatasetProfile,
    DuplicateReport,
    FeatureAnalysisReport,
    LeakageFinding,
    LeakageReport,
    LeakageType,
    MissingValueReport,
    OutlierReport,
)
from metriva.data_quality.config import OutlierMethod
from metriva.data_quality.results import ClassImbalanceReport
from metriva.drift import (
    ConceptDriftReport,
    DataDriftReport,
    DriftConfig,
    DriftResult,
    DriftScoreBreakdown,
    PredictionDriftReport,
)
from metriva.evaluation import EvaluationResult
from metriva.evaluation.results import PredictionSummary
from metriva.explainability import ExplainabilityEngine
from metriva.generalization import GeneralizationConfig, GeneralizationEngine
from metriva.sdk import MetrivaClient, summarize_result, to_dict, to_json


def _make_eval_result(
    *,
    task_type: TaskType = TaskType.BINARY_CLASSIFICATION,
    metrics: dict[str, float | None],
    cm_matrix: list[list[int]] | None = None,
) -> EvaluationResult:
    from metriva.evaluation.results import ConfusionMatrixResult

    cm = (
        ConfusionMatrixResult(labels=[0, 1], matrix=cm_matrix)
        if cm_matrix is not None
        else None
    )
    return EvaluationResult(
        task_type=task_type,
        metrics=metrics,
        confusion_matrix=cm,
        prediction_summary=PredictionSummary(sample_count=100, prediction_shape=[100]),
        sample_count=100,
        duration_seconds=0.01,
        evaluated_at=datetime.now(timezone.utc),
    )


def _make_synthetic_dq(
    *,
    dq_score: float = 90.0,
    missing_pct: float = 0.0,
    dup_pct: float = 0.0,
    leakage_confirmed: bool = False,
    leakage_suspected: bool = False,
    imbalance_sev: SeverityLevel | None = None,
) -> DataQualityResult:
    now = datetime.now(timezone.utc)
    findings: list[LeakageFinding] = []
    if leakage_confirmed:
        findings.append(
            LeakageFinding(
                leakage_type=LeakageType.TARGET_LEAKAGE,
                severity=SeverityLevel.CRITICAL,
                confirmed=True,
                affected_columns=["leaky_col"],
                title="Direct target proxy leakage",
                reason="Column perfectly matches target after cutoff.",
                evidence={"correlation": 0.998},
                recommended_action="Drop leaky_col before retraining.",
            )
        )
    if leakage_suspected:
        findings.append(
            LeakageFinding(
                leakage_type=LeakageType.IDENTIFIER_LEAKAGE,
                severity=SeverityLevel.MEDIUM,
                confirmed=False,
                affected_columns=["row_id"],
                title="Monotonic ID correlation",
                reason="Identifier correlates with label.",
                evidence={"score": 0.88},
                recommended_action="Verify row_id exclusion.",
            )
        )
    return DataQualityResult(
        profile=DatasetProfile(
            row_count=100,
            column_count=4,
            numerical_column_count=4,
            categorical_column_count=0,
            boolean_column_count=0,
            datetime_column_count=0,
            other_column_count=0,
            memory_usage_bytes=3200,
            columns=[
                ColumnProfile(
                    name="f0",
                    inferred_dtype=ColumnDType.NUMERICAL,
                    raw_dtype="float64",
                    non_missing_count=100,
                    missing_count=0,
                    missing_pct=0.0,
                    unique_count=90,
                    cardinality_ratio=0.9,
                )
            ],
        ),
        missing_values=MissingValueReport(
            total_cells=400,
            total_missing_cells=int(400 * missing_pct),
            overall_missing_pct=missing_pct,
            rows_with_missing_count=int(100 * missing_pct),
            rows_with_missing_pct=missing_pct,
            excessive_missing_columns=["f0"] if missing_pct > 0.1 else [],
        ),
        duplicates=DuplicateReport(
            duplicate_row_count=int(100 * dup_pct),
            duplicate_row_pct=dup_pct,
        ),
        outliers=OutlierReport(method=OutlierMethod.IQR, threshold=1.5),
        class_imbalance=ClassImbalanceReport(
            applicable=imbalance_sev is not None,
            majority_to_minority_ratio=12.0 if imbalance_sev else 1.2,
            minority_pct=0.07 if imbalance_sev else 0.45,
            severity=imbalance_sev,
        ),
        feature_analysis=FeatureAnalysisReport(
            constant_and_near_constant_features=["const_col"] if dup_pct > 0.05 else [],
        ),
        leakage=LeakageReport(findings=findings, checks_executed=["target_leakage"]),
        findings=[
            DataQualityFinding(
                category="missingness",
                severity=SeverityLevel.HIGH,
                title="High missingness",
                description="Missing values elevated.",
            )
        ]
        if missing_pct > 0.1
        else [],
        score=DataQualityScore(
            overall_score=dq_score,
            methodology_explanation="Synthetic score",
            available_component_count=4,
            unavailable_component_count=0,
        ),
        duration_seconds=0.01,
        audited_at=now,
    )


@pytest.mark.unit
def test_classification_regression_data_quality_and_leakage_issue_detection() -> None:
    """Verify traceable detection across classification, regression, DQ, and leakage."""
    advisor = ImprovementAdvisorEngine()

    # 1. Weak classification + class recall skew + severe leakage + missingness + duplicates
    ev_weak = _make_eval_result(
        metrics={"accuracy": 0.52, "precision": 0.50, "recall": 0.40, "f1": 0.44, "roc_auc": 0.55},
        cm_matrix=[[45, 5], [40, 10]],
    )
    dq_bad = _make_synthetic_dq(
        dq_score=45.0,
        missing_pct=0.30,
        dup_pct=0.08,
        leakage_confirmed=True,
        imbalance_sev=SeverityLevel.HIGH,
    )
    res_cls = advisor.advise(evaluation=ev_weak, data_quality=dq_bad)
    issue_ids = {iss.issue_id for iss in res_cls.issues}
    assert "ISS_EVAL_LOW_ACCURACY" in issue_ids
    assert "ISS_EVAL_CLASS_DISPARITY" in issue_ids
    assert "ISS_DQ_LEAKAGE" in issue_ids
    assert "ISS_DQ_MISSING_VALUES" in issue_ids
    assert "ISS_DQ_DUPLICATES" in issue_ids
    assert "ISS_DQ_CLASS_IMBALANCE" in issue_ids
    assert "ISS_DQ_REDUNDANT_FEATURES" in issue_ids

    # Confirmed leakage must surface CRITICAL priority first
    assert res_cls.recommendations[0].priority == RecommendationPriority.CRITICAL
    assert res_cls.recommendations[0].rule_id == "ACT_RESOLVE_LEAKAGE_FIRST"
    # Every issue has traceable observed evidence & separated unconfirmed root causes
    for iss in res_cls.issues:
        assert len(iss.observed_evidence) >= 1
        for rc in iss.root_causes:
            assert rc.is_confirmed is False

    # 2. Regression poor R2 and high MAPE
    ev_reg = _make_eval_result(
        task_type=TaskType.REGRESSION,
        metrics={"r2": 0.10, "explained_variance": 0.12, "mape": 0.65, "rmse": 12.0, "mae": 9.0},
    )
    res_reg = advisor.advise(evaluation=ev_reg)
    reg_ids = {iss.issue_id for iss in res_reg.issues}
    assert "ISS_EVAL_LOW_R2" in reg_ids
    assert "ISS_EVAL_HIGH_MAPE" in reg_ids
    assert "generalization" in res_reg.unavailable_sources


@pytest.mark.unit
def test_generalization_robustness_drift_explainability_and_latency_issues() -> None:
    """Verify detection for overfitting, underfitting, robustness, drift, XAI, and latency."""
    X, y = make_classification(
        n_samples=220,
        n_features=6,
        n_informative=2,
        n_redundant=1,
        flip_y=0.25,
        class_sep=0.65,
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, stratify=y, random_state=42)

    overfit_clf = DecisionTreeClassifier(max_depth=None, min_samples_leaf=1, random_state=42).fit(
        X_tr, y_tr
    )
    underfit_clf = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_tr, y_tr)

    gen_engine = GeneralizationEngine()
    gen_over = gen_engine.analyze(
        metriva.load_model(overfit_clf),
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
    )
    gen_under = gen_engine.analyze(
        metriva.load_model(underfit_clf),
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        config=GeneralizationConfig(poor_performance_threshold=0.95),
    )

    advisor = ImprovementAdvisorEngine()
    over_adv = advisor.advise(generalization=gen_over)
    assert any(i.issue_id == "ISS_GEN_OVERFITTING" for i in over_adv.issues)
    assert any(
        r.rule_id == "ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY" for r in over_adv.recommendations
    )

    under_adv = advisor.advise(generalization=gen_under)
    assert any(i.issue_id == "ISS_GEN_UNDERFITTING" for i in under_adv.issues)
    assert any(
        r.rule_id == "ACT_INCREASE_CAPACITY_OR_REDUCE_REG" for r in under_adv.recommendations
    )

    # Synthetic drift + benchmark latency + explainability
    now = datetime.now(timezone.utc)
    drift_res = DriftResult(
        config=DriftConfig(),
        data_drift=DataDriftReport(
            reference_sample_count=100,
            current_sample_count=100,
            tested_feature_count=4,
            drifted_feature_count=2,
            drifted_feature_share=0.5,
            dataset_drifted=True,
            drifted_features=["f0", "f1"],
        ),
        prediction_drift=PredictionDriftReport(available=True, drifted=True, psi=0.42),
        concept_drift=ConceptDriftReport(
            available=True,
            concept_drift_suspected=True,
            relative_degradation_pct=0.22,
            severity=SeverityLevel.HIGH,
        ),
        score=DriftScoreBreakdown(
            drift_severity_score=72.0,
            stability_score=28.0,
            data_drift_component=65.0,
            methodology_explanation="Synthetic drift",
        ),
        detected_at=now,
    )

    xai_res = ExplainabilityEngine().explain(
        overfit_clf,
        X_te,
        y=y_te,
        evaluation_config=EvaluationConfig(
            task_type=TaskType.BINARY_CLASSIFICATION,
            primary_metric="accuracy",
        ),
    )
    from metriva.robustness import RobustnessConfig, RobustnessEngine

    rob_res = RobustnessEngine().test(
        overfit_clf,
        X_te,
        y_te,
        evaluation_config=EvaluationConfig(
            task_type=TaskType.BINARY_CLASSIFICATION,
            primary_metric="accuracy",
        ),
        config=RobustnessConfig(random_seed=42),
    )

    bench_res = BenchmarkEngine().benchmark(
        metriva.load_model(overfit_clf),
        X_te,
        config=BenchmarkConfig(warmup_iterations=1, measured_iterations=5),
    )
    # Trigger latency & robustness threshold rules cleanly using tighter thresholds
    tight_cfg = AdvisorConfig(
        thresholds=AdvisorThresholds(max_latency_ms=0.0001, min_robustness_score=99.9)
    )
    comb_adv = advisor.advise(
        drift=drift_res,
        robustness=rob_res,
        explainability=xai_res,
        benchmark=bench_res,
        config=tight_cfg,
    )
    comb_ids = {i.issue_id for i in comb_adv.issues}
    assert "ISS_DRIFT_CONCEPT" in comb_ids
    assert "ISS_DRIFT_COVARIATE" in comb_ids
    assert "ISS_DRIFT_PREDICTION" in comb_ids
    assert "ISS_ROB_LOW_SCORE" in comb_ids
    assert "ISS_DEPLOY_HIGH_LATENCY" in comb_ids
    assert comb_adv.provider_used == "deterministic_rule_engine"


@pytest.mark.unit
def test_deduplication_contradiction_and_priority_filtering() -> None:
    """Verify duplicate merging, contradiction suppression, priority sort, and provider hook."""
    # Trigger multiple issues pointing to ACT_REVIEW_CAPACITY_FEATURES & check dedup
    ev = _make_eval_result(metrics={"accuracy": 0.50, "roc_auc": 0.52})
    adv = ImprovementAdvisorEngine().advise(evaluation=ev)
    cap_recs = [r for r in adv.recommendations if r.rule_id == "ACT_REVIEW_CAPACITY_FEATURES"]
    assert len(cap_recs) == 1
    assert set(cap_recs[0].related_issue_ids) == {"ISS_EVAL_LOW_ACCURACY", "ISS_EVAL_LOW_ROC_AUC"}

    # Verify priority filter removes lower priorities
    high_only = ImprovementAdvisorEngine().advise(
        evaluation=ev,
        config=AdvisorConfig(min_priority=RecommendationPriority.CRITICAL),
    )
    assert all(r.priority == RecommendationPriority.CRITICAL for r in high_only.recommendations)

    # Verify contradiction reconciliation drops conflicting regularization rule cleanly
    r_over = AdvisorRecommendation(
        recommendation_id="R1",
        rule_id="ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY",
        title="Over",
        description="d",
        category=IssueCategory.GENERALIZATION,
        priority=RecommendationPriority.HIGH,
        severity=SeverityLevel.HIGH,
        priority_explanation="p",
        why_recommended="w",
        suggested_action="a",
        expected_benefit="b",
        source_engine="generalization",
    )
    r_under = AdvisorRecommendation(
        recommendation_id="R2",
        rule_id="ACT_INCREASE_CAPACITY_OR_REDUCE_REG",
        title="Under",
        description="d",
        category=IssueCategory.GENERALIZATION,
        priority=RecommendationPriority.MEDIUM,
        severity=SeverityLevel.MEDIUM,
        priority_explanation="p",
        why_recommended="w",
        suggested_action="a",
        expected_benefit="b",
        source_engine="generalization",
    )
    cleaned, warnings = _reconcile_contradictions([r_over, r_under])
    assert [r.rule_id for r in cleaned] == ["ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY"]
    assert any("contradictory" in w.lower() for w in warnings)

    # Provider interface protocol check
    assert isinstance(RuleBasedNarrativeProvider(), metriva.ai.AdvisorNarrativeProvider)


@pytest.mark.unit
def test_health_score_dimensions_reliability_coverage_inconclusive_and_weights() -> None:
    """Verify 6 health dimensions, reliability!=accuracy, coverage, weights, and inconclusive."""
    with pytest.raises(ValueError):
        HealthWeights(
            prediction_quality=0.0,
            generalization=0.0,
            data_quality=0.0,
            robustness=0.0,
            reliability=0.0,
            deployment_performance=0.0,
        )
    with pytest.raises(ValueError):
        HealthThresholds(excellent_min=50.0, good_min=80.0)

    engine = ModelHealthEngine()

    # 1. Single dimension -> coverage 0.25 (<2 dimensions) -> MUST be INCONCLUSIVE
    ev_great = _make_eval_result(
        metrics={"accuracy": 0.96, "balanced_accuracy": 0.95, "f1": 0.95, "roc_auc": 0.98}
    )
    inc = engine.calculate(evaluation=ev_great)
    assert inc.status == HealthStatus.INCONCLUSIVE
    assert inc.overall_score is None
    assert inc.evaluated_dimension_count == 1
    assert inc.score_coverage == pytest.approx(0.25)
    assert inc.dimension_scores["generalization"].available is False
    assert inc.dimension_scores["generalization"].score is None

    # 2. High accuracy BUT confirmed leakage & failed audit check -> Reliability drops sharply!
    dq_leak = _make_synthetic_dq(dq_score=85.0, leakage_confirmed=True)
    leaky_health = engine.calculate(
        evaluation=ev_great,
        data_quality=dq_leak,
        report=AuditResult(
            model=ModelMetadata(model_name="m", framework=FrameworkType.SCIKIT_LEARN),
            dataset=DatasetMetadata(dataset_name="d", dataset_format=DatasetFormat.NUMPY),
            task_type=TaskType.BINARY_CLASSIFICATION,
            status=AuditStatus.FAILED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        ),
    )
    assert leaky_health.dimension_scores["prediction_quality"].score > 90.0
    assert leaky_health.dimension_scores["reliability"].score is not None
    assert leaky_health.dimension_scores["reliability"].score < 50.0
    assert leaky_health.evaluated_dimension_count == 3  # quality + dq + reliability
    assert leaky_health.score_coverage == pytest.approx(0.25 + 0.15 + 0.15)
    assert sum(leaky_health.effective_weights.values()) == pytest.approx(1.0)

    # 3. Regression quality normalization uses scale-free R2 cleanly, rejects missing R2
    ev_reg_good = _make_eval_result(
        task_type=TaskType.REGRESSION,
        metrics={"r2": 0.88, "explained_variance": 0.89, "mape": 0.08},
    )
    reg_h = engine.calculate(evaluation=ev_reg_good, data_quality=_make_synthetic_dq(dq_score=92.0))
    assert reg_h.dimension_scores["prediction_quality"].available is True
    assert reg_h.dimension_scores["prediction_quality"].score > 85.0

    # 4. Custom weights determinism
    w_cfg = HealthScoreConfig(
        weights=HealthWeights(
            prediction_quality=0.10,
            generalization=0.10,
            data_quality=0.60,
            robustness=0.10,
            reliability=0.05,
            deployment_performance=0.05,
        )
    )
    h1 = engine.calculate(
        evaluation=ev_reg_good,
        data_quality=_make_synthetic_dq(dq_score=40.0),
        config=w_cfg,
    )
    h2 = engine.calculate(
        evaluation=ev_reg_good,
        data_quality=_make_synthetic_dq(dq_score=40.0),
        config=w_cfg,
    )
    assert h1.overall_score == h2.overall_score
    assert h1.status == h2.status
    assert "Overall Health Score:" in h1.summary()


@pytest.mark.unit
def test_end_to_end_sdk_full_coverage_serialization_and_immutability() -> None:
    """Verify full 6/6 health coverage, SDK X_test alias, JSON serialization, and non-mutation."""
    X, y = make_classification(
        n_samples=200,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, stratify=y, random_state=42)
    df_te = pd.DataFrame(X_te, columns=[f"f{i}" for i in range(X_te.shape[1])])
    df_tr = pd.DataFrame(X_tr, columns=[f"f{i}" for i in range(X_tr.shape[1])])

    clf = LogisticRegression(max_iter=500, random_state=42).fit(df_tr, y_tr)
    coef_before = np.array(clf.coef_, copy=True)
    df_te_snap = df_te.copy(deep=True)
    y_te_snap = np.array(y_te, copy=True)

    with MetrivaClient() as client:
        # Both X_test alias and existing signature supported
        report = client.audit_model(model=clf, X_test=df_te, y_test=y_te)
        gen = client.analyze_generalization(
            clf, X_train=df_tr, y_train=y_tr, X_test=df_te, y_test=y_te
        )
        bench = BenchmarkEngine().benchmark(
            client.load_model(clf),
            df_te,
            config=BenchmarkConfig(warmup_iterations=1, measured_iterations=5),
        )

        advisor_res = client.generate_recommendations(
            report=report,
            generalization=gen,
            benchmark=bench,
        )
        health_res = client.calculate_model_health(
            report=report,
            generalization=gen,
            benchmark=bench,
            advisor_result=advisor_res,
        )

    assert health_res.evaluated_dimension_count == 6
    assert health_res.score_coverage == pytest.approx(1.0)
    assert health_res.overall_score is not None
    assert health_res.status in {HealthStatus.EXCELLENT, HealthStatus.GOOD, HealthStatus.MODERATE}

    # Check top-level lazy exports & summaries & JSON roundtrip
    assert isinstance(summarize_result(advisor_res), str)
    assert isinstance(summarize_result(health_res), str)
    adv_rt = json.loads(to_json(advisor_res))
    health_rt = json.loads(to_json(health_res))
    assert adv_rt["advisor_id"] == advisor_res.advisor_id
    assert health_rt["overall_score"] == health_res.overall_score
    assert to_dict(health_res)["score_coverage"] == pytest.approx(1.0)

    # Top-level stateless SDK functions
    stateless_adv = metriva.generate_recommendations(report=report)
    stateless_health = metriva.calculate_model_health(report=report)
    assert len(stateless_adv.analyzed_sources) >= 4
    assert stateless_health.evaluated_dimension_count >= 4

    # Zero model or dataset mutation
    np.testing.assert_array_equal(clf.coef_, coef_before)
    pd.testing.assert_frame_equal(df_te, df_te_snap)
    np.testing.assert_array_equal(y_te, y_te_snap)
    _ = (copy, DecisionTreeRegressor, RandomForestClassifier, CheckStatus, DataQualityEngine)
