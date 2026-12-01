"""Deterministic, evidence-traceable issue & root-cause detector across MetrivaAI engines."""

from __future__ import annotations

from dataclasses import dataclass, field

from metriva.ai.config import AdvisorConfig
from metriva.ai.inputs import AuditBundle
from metriva.ai.results import (
    DetectedIssue,
    EvidenceItem,
    IssueCategory,
    RootCauseCandidate,
)
from metriva.core.constants import CLASSIFICATION_TASKS
from metriva.core.enums import SeverityLevel, TaskType
from metriva.generalization.config import EvidenceStrength, GeneralizationDiagnosis
from metriva.robustness.config import PerturbationStrategy


@dataclass
class IssueBlueprint:
    """Internal pairing of a traceable DetectedIssue and its rule-based action templates."""

    issue: DetectedIssue
    action_rule_ids: list[str] = field(default_factory=list)


def _strength_for_severity(sev: SeverityLevel) -> EvidenceStrength:
    if sev in (SeverityLevel.CRITICAL, SeverityLevel.HIGH):
        return EvidenceStrength.HIGH
    if sev == SeverityLevel.MEDIUM:
        return EvidenceStrength.MODERATE
    return EvidenceStrength.LOW


def _make_cause(
    cause_id: str,
    title: str,
    description: str,
    strength: EvidenceStrength,
    evidence_summary: list[str],
) -> RootCauseCandidate:
    return RootCauseCandidate(
        cause_id=cause_id,
        title=title,
        description=description,
        is_confirmed=False,
        evidence_strength=strength,
        supporting_evidence=evidence_summary,
    )


def _detect_evaluation_issues(bundle: AuditBundle, cfg: AdvisorConfig) -> list[IssueBlueprint]:
    out: list[IssueBlueprint] = []
    ev = bundle.evaluation
    if ev is None:
        return out

    th = cfg.thresholds
    metrics = ev.metrics

    if ev.task_type in CLASSIFICATION_TASKS:
        acc = metrics.get("accuracy")
        if acc is not None and acc < th.min_classification_accuracy:
            sev = (
                SeverityLevel.CRITICAL
                if acc < th.critical_classification_accuracy
                else SeverityLevel.HIGH
            )
            ev_text = f"accuracy={acc:.4f} (< {th.min_classification_accuracy:.2f})"
            causes = [
                _make_cause(
                    "RC_LOW_CLASS_CAPACITY",
                    "Insufficient model capacity or underfitting features",
                    (
                        "The model may lack expressive capacity or predictive features "
                        "for class separation."
                    ),
                    EvidenceStrength.MODERATE,
                    [ev_text],
                ),
                _make_cause(
                    "RC_CLASS_NOISE_OR_SHIFT",
                    "Label noise or misaligned decision boundary",
                    (
                        "Noisy labels, overlapping classes, or suboptimal threshold tuning "
                        "could depress accuracy."
                    ),
                    EvidenceStrength.LOW,
                    [ev_text],
                ),
            ]
            out.append(
                IssueBlueprint(
                    issue=DetectedIssue(
                        issue_id="ISS_EVAL_LOW_ACCURACY",
                        category=IssueCategory.PREDICTION_QUALITY,
                        title="Low classification accuracy",
                        description=(
                            f"Evaluation accuracy is {acc:.4f}, below threshold "
                            f"{th.min_classification_accuracy:.2f}."
                        ),
                        severity=sev,
                        observed_evidence=[
                            EvidenceItem(
                                source_engine="evaluation",
                                metric_or_field="metrics.accuracy",
                                observed_value=round(acc, 6),
                                summary=ev_text,
                            )
                        ],
                        possible_explanations=[c.description for c in causes],
                        root_causes=causes,
                        evidence_strength=EvidenceStrength.HIGH,
                        source_engine="evaluation",
                        related_metric_or_finding="accuracy",
                    ),
                    action_rule_ids=[
                        "ACT_REVIEW_CAPACITY_FEATURES",
                        "ACT_CHECK_CLASS_BALANCE_THRESHOLD",
                    ],
                )
            )

        for m_name, thresh, rule_id in (
            ("precision", th.min_precision, "ACT_TUNE_DECISION_THRESHOLD"),
            ("recall", th.min_recall, "ACT_IMPROVE_MINORITY_RECALL"),
            ("f1", th.min_f1, "ACT_CHECK_CLASS_BALANCE_THRESHOLD"),
            ("roc_auc", th.min_roc_auc, "ACT_REVIEW_CAPACITY_FEATURES"),
        ):
            val = metrics.get(m_name)
            if val is not None and val < thresh:
                sev = SeverityLevel.HIGH if val < (thresh - 0.15) else SeverityLevel.MEDIUM
                ev_str = f"{m_name}={val:.4f} (< {thresh:.2f})"
                causes = [
                    _make_cause(
                        f"RC_LOW_{m_name.upper()}",
                        f"Weak {m_name} performance",
                        (
                            f"Suboptimal decision threshold, class imbalance, or weak "
                            f"discriminative signals could cause low {m_name}."
                        ),
                        EvidenceStrength.MODERATE,
                        [ev_str],
                    )
                ]
                out.append(
                    IssueBlueprint(
                        issue=DetectedIssue(
                            issue_id=f"ISS_EVAL_LOW_{m_name.upper()}",
                            category=IssueCategory.PREDICTION_QUALITY,
                            title=f"Low classification {m_name}",
                            description=f"Evaluation {m_name} is {val:.4f}, below {thresh:.2f}.",
                            severity=sev,
                            observed_evidence=[
                                EvidenceItem(
                                    source_engine="evaluation",
                                    metric_or_field=f"metrics.{m_name}",
                                    observed_value=round(val, 6),
                                    summary=ev_str,
                                )
                            ],
                            possible_explanations=[c.description for c in causes],
                            root_causes=causes,
                            evidence_strength=_strength_for_severity(sev),
                            source_engine="evaluation",
                            related_metric_or_finding=m_name,
                        ),
                        action_rule_ids=[rule_id],
                    )
                )

        # Per-class recall disparity from confusion matrix
        cm = ev.confusion_matrix
        if cm is not None and len(cm.matrix) >= 2:
            per_class_recalls: dict[str, float] = {}
            for idx, row in enumerate(cm.matrix):
                row_sum = sum(int(x) for x in row)
                if row_sum > 0 and idx < len(cm.labels):
                    per_class_recalls[str(cm.labels[idx])] = float(row[idx] / row_sum)
            if len(per_class_recalls) >= 2:
                min_cls = min(per_class_recalls, key=lambda k: per_class_recalls[k])
                max_cls = max(per_class_recalls, key=lambda k: per_class_recalls[k])
                gap = per_class_recalls[max_cls] - per_class_recalls[min_cls]
                if gap >= th.per_class_recall_gap:
                    ev_str = (
                        f"Class '{min_cls}' recall={per_class_recalls[min_cls]:.3f} vs "
                        f"'{max_cls}' recall={per_class_recalls[max_cls]:.3f} (gap={gap:.3f})"
                    )
                    causes = [
                        _make_cause(
                            "RC_PER_CLASS_SKEW",
                            "Class-specific performance disparity",
                            (
                                "Class imbalance, distinct minority class variance, or "
                                "uncalibrated thresholds could skew per-class recall."
                            ),
                            EvidenceStrength.MODERATE,
                            [ev_str],
                        )
                    ]
                    out.append(
                        IssueBlueprint(
                            issue=DetectedIssue(
                                issue_id="ISS_EVAL_CLASS_DISPARITY",
                                category=IssueCategory.PREDICTION_QUALITY,
                                title=f"Weak recall on class '{min_cls}'",
                                description=ev_str,
                                severity=(
                                    SeverityLevel.HIGH
                                    if gap >= 0.50
                                    else SeverityLevel.MEDIUM
                                ),
                                observed_evidence=[
                                    EvidenceItem(
                                        source_engine="evaluation",
                                        metric_or_field="confusion_matrix.per_class_recall",
                                        observed_value=round(gap, 4),
                                        summary=ev_str,
                                    )
                                ],
                                possible_explanations=[c.description for c in causes],
                                root_causes=causes,
                                evidence_strength=EvidenceStrength.HIGH,
                                source_engine="evaluation",
                                related_metric_or_finding="confusion_matrix",
                            ),
                            action_rule_ids=["ACT_IMPROVE_MINORITY_RECALL"],
                        )
                    )

    elif ev.task_type == TaskType.REGRESSION:
        r2 = metrics.get("r2")
        if r2 is not None and r2 < th.min_r2:
            sev = SeverityLevel.CRITICAL if r2 < th.critical_r2 else SeverityLevel.HIGH
            ev_str = f"r2={r2:.4f} (< {th.min_r2:.2f})"
            causes = [
                _make_cause(
                    "RC_LOW_R2_FIT",
                    "Poor explained variance in regression predictions",
                    (
                        "The model may miss nonlinear feature interactions, lack capacity, "
                        "or face unmodeled noise."
                    ),
                    EvidenceStrength.MODERATE,
                    [ev_str],
                )
            ]
            out.append(
                IssueBlueprint(
                    issue=DetectedIssue(
                        issue_id="ISS_EVAL_LOW_R2",
                        category=IssueCategory.PREDICTION_QUALITY,
                        title="Low regression R²",
                        description=f"Explained R² is {r2:.4f}, below threshold {th.min_r2:.2f}.",
                        severity=sev,
                        observed_evidence=[
                            EvidenceItem(
                                source_engine="evaluation",
                                metric_or_field="metrics.r2",
                                observed_value=round(r2, 6),
                                summary=ev_str,
                            )
                        ],
                        possible_explanations=[c.description for c in causes],
                        root_causes=causes,
                        evidence_strength=EvidenceStrength.HIGH,
                        source_engine="evaluation",
                        related_metric_or_finding="r2",
                    ),
                    action_rule_ids=["ACT_REVIEW_CAPACITY_FEATURES", "ACT_CHECK_TARGET_SCALING"],
                )
            )
        mape = metrics.get("mape")
        if mape is not None and mape > th.max_mape:
            sev = SeverityLevel.HIGH if mape > (th.max_mape * 2.0) else SeverityLevel.MEDIUM
            ev_str = f"mape={mape:.4f} (> {th.max_mape:.2f})"
            causes = [
                _make_cause(
                    "RC_HIGH_REGRESSION_ERROR",
                    "Elevated relative prediction error (MAPE)",
                    (
                        "Extreme target values, heteroscedastic targets, or missing "
                        "feature transformations could inflate error."
                    ),
                    EvidenceStrength.MODERATE,
                    [ev_str],
                )
            ]
            out.append(
                IssueBlueprint(
                    issue=DetectedIssue(
                        issue_id="ISS_EVAL_HIGH_MAPE",
                        category=IssueCategory.PREDICTION_QUALITY,
                        title="Elevated regression relative error (MAPE)",
                        description=f"Observed MAPE is {mape:.4f}, exceeding {th.max_mape:.2f}.",
                        severity=sev,
                        observed_evidence=[
                            EvidenceItem(
                                source_engine="evaluation",
                                metric_or_field="metrics.mape",
                                observed_value=round(mape, 6),
                                summary=ev_str,
                            )
                        ],
                        possible_explanations=[c.description for c in causes],
                        root_causes=causes,
                        evidence_strength=_strength_for_severity(sev),
                        source_engine="evaluation",
                        related_metric_or_finding="mape",
                    ),
                    action_rule_ids=["ACT_CHECK_TARGET_SCALING"],
                )
            )

    return out


def _detect_data_quality_and_leakage_issues(
    bundle: AuditBundle,
    cfg: AdvisorConfig,
) -> list[IssueBlueprint]:
    out: list[IssueBlueprint] = []
    dq = bundle.data_quality
    if dq is None:
        return out

    th = cfg.thresholds

    # 1. Leakage findings (highest urgency)
    if dq.leakage.findings:
        confirmed = [f for f in dq.leakage.findings if f.confirmed]
        sev = (
            SeverityLevel.CRITICAL
            if confirmed
            or any(f.severity == SeverityLevel.CRITICAL for f in dq.leakage.findings)
            else SeverityLevel.HIGH
        )
        titles = ", ".join(f.title for f in dq.leakage.findings[:3])
        cols = sorted({c for f in dq.leakage.findings for c in f.affected_columns})
        ev_str = (
            f"{len(dq.leakage.findings)} leakage finding(s) "
            f"({len(confirmed)} confirmed): {titles}"
        )
        causes = [
            _make_cause(
                "RC_LEAKAGE_CONTAMINATION",
                "Feature/split contamination or post-outcome predictors",
                (
                    "Target-derived features, identifier correlations, temporal leakage, "
                    "or duplicate train/test rows may invalidate evaluation scores."
                ),
                EvidenceStrength.HIGH if confirmed else EvidenceStrength.MODERATE,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_DQ_LEAKAGE",
                    category=IssueCategory.DATA_LEAKAGE,
                    title="Data leakage risk detected",
                    description=ev_str,
                    severity=sev,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="data_quality",
                            metric_or_field="leakage.findings",
                            observed_value=len(dq.leakage.findings),
                            summary=f"{ev_str} (columns={cols[:6]})",
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=(
                        EvidenceStrength.HIGH if confirmed else EvidenceStrength.MODERATE
                    ),
                    source_engine="data_quality",
                    related_metric_or_finding="leakage",
                ),
                action_rule_ids=["ACT_RESOLVE_LEAKAGE_FIRST"],
            )
        )

    # 2. Missingness
    miss_pct = dq.missing_values.overall_missing_pct
    if miss_pct > th.max_missing_pct or dq.missing_values.excessive_missing_columns:
        sev = SeverityLevel.CRITICAL if miss_pct >= th.critical_missing_pct else SeverityLevel.HIGH
        ev_str = (
            f"overall_missing_pct={miss_pct:.4f}, "
            f"excessive_cols={dq.missing_values.excessive_missing_columns[:6]}"
        )
        causes = [
            _make_cause(
                "RC_DQ_MISSINGNESS",
                "Incomplete data collection or missing-value imputation gaps",
                (
                    "High missingness can distort feature distributions "
                    "or degrade models sensitive to NaNs."
                ),
                EvidenceStrength.HIGH,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_DQ_MISSING_VALUES",
                    category=IssueCategory.DATA_QUALITY,
                    title="High missing-value percentage",
                    description=f"Dataset has {miss_pct * 100.0:.2f}% missing cells.",
                    severity=sev,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="data_quality",
                            metric_or_field="missing_values.overall_missing_pct",
                            observed_value=round(miss_pct, 6),
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="data_quality",
                    related_metric_or_finding="missing_values",
                ),
                action_rule_ids=["ACT_INVESTIGATE_MISSING_VALUES"],
            )
        )

    # 3. Duplicate rows / columns
    dup_pct = dq.duplicates.duplicate_row_pct
    if dup_pct > th.max_duplicate_pct or dq.duplicates.duplicate_column_groups:
        sev = SeverityLevel.HIGH if dup_pct > 0.10 else SeverityLevel.MEDIUM
        ev_str = (
            f"duplicate_row_pct={dup_pct:.4f}, "
            f"duplicate_row_count={dq.duplicates.duplicate_row_count}"
        )
        causes = [
            _make_cause(
                "RC_DQ_DUPLICATES",
                "Repeated records in dataset splits",
                (
                    "Duplicate rows inflate apparent confidence and can cause subtle "
                    "leakage across splits."
                ),
                EvidenceStrength.MODERATE,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_DQ_DUPLICATES",
                    category=IssueCategory.DATA_QUALITY,
                    title="Duplicate records or redundant columns detected",
                    description=ev_str,
                    severity=sev,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="data_quality",
                            metric_or_field="duplicates.duplicate_row_pct",
                            observed_value=round(dup_pct, 6),
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="data_quality",
                    related_metric_or_finding="duplicates",
                ),
                action_rule_ids=["ACT_DEDUPLICATE_DATASET"],
            )
        )

    # 4. Severe class imbalance
    imb = dq.class_imbalance
    if imb.applicable and imb.severity in (SeverityLevel.HIGH, SeverityLevel.CRITICAL):
        ratio_str = (
            f"{imb.majority_to_minority_ratio:.2f}:1"
            if imb.majority_to_minority_ratio is not None
            else "n/a"
        )
        ev_str = f"majority_to_minority_ratio={ratio_str}, minority_pct={imb.minority_pct}"
        causes = [
            _make_cause(
                "RC_DQ_IMBALANCE",
                "Skewed target class frequencies",
                "Strong class imbalance biases uncalibrated classifiers toward majority classes.",
                EvidenceStrength.HIGH,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_DQ_CLASS_IMBALANCE",
                    category=IssueCategory.DATA_QUALITY,
                    title="Severe target class imbalance",
                    description=ev_str,
                    severity=imb.severity,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="data_quality",
                            metric_or_field="class_imbalance.majority_to_minority_ratio",
                            observed_value=imb.majority_to_minority_ratio,
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="data_quality",
                    related_metric_or_finding="class_imbalance",
                ),
                action_rule_ids=["ACT_IMPROVE_MINORITY_RECALL"],
            )
        )

    # 5. Constant features or high collinearity
    fa = dq.feature_analysis
    if fa.constant_and_near_constant_features or fa.highly_correlated_pairs:
        ev_str = (
            f"constant_features={len(fa.constant_and_near_constant_features)}, "
            f"correlated_pairs={len(fa.highly_correlated_pairs)}"
        )
        causes = [
            _make_cause(
                "RC_DQ_REDUNDANT_FEATURES",
                "Uninformative or strongly collinear predictors",
                (
                    "Constant and heavily correlated columns add dimensionality "
                    "without orthogonal signal."
                ),
                EvidenceStrength.MODERATE,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_DQ_REDUNDANT_FEATURES",
                    category=IssueCategory.DATA_QUALITY,
                    title="Constant or highly correlated features detected",
                    description=ev_str,
                    severity=SeverityLevel.LOW,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="data_quality",
                            metric_or_field="feature_analysis",
                            observed_value=(
                                len(fa.constant_and_near_constant_features)
                                + len(fa.highly_correlated_pairs)
                            ),
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.MODERATE,
                    source_engine="data_quality",
                    related_metric_or_finding="feature_analysis",
                ),
                action_rule_ids=["ACT_PRUNE_REDUNDANT_FEATURES"],
            )
        )

    return out


def _detect_generalization_issues(bundle: AuditBundle) -> list[IssueBlueprint]:
    out: list[IssueBlueprint] = []
    gen = bundle.generalization
    if gen is None:
        return out

    diag = gen.diagnosis
    gap_obj = gen.generalization_gap
    gap_val = gap_obj.generalization_gap if gap_obj is not None else None

    if diag == GeneralizationDiagnosis.OVERFITTING:
        ev_str = (
            f"diagnosis=overfitting, train={gen.training_score}, val={gen.validation_score}, "
            f"gap={gap_val}"
        )
        causes = [
            _make_cause(
                "RC_GEN_EXCESS_COMPLEXITY",
                "Excessive model complexity",
                "Unconstrained tree depth or high parameter capacity may memorize training noise.",
                EvidenceStrength.MODERATE,
                [ev_str],
            ),
            _make_cause(
                "RC_GEN_WEAK_REG",
                "Insufficient regularization or training sample coverage",
                (
                    "Weak regularization or small training subsets relative to feature count "
                    "can widen variance."
                ),
                EvidenceStrength.MODERATE,
                [ev_str],
            ),
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_GEN_OVERFITTING",
                    category=IssueCategory.GENERALIZATION,
                    title="Model overfitting detected",
                    description=ev_str,
                    severity=gen.severity,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="generalization",
                            metric_or_field="generalization_gap",
                            observed_value=gap_val,
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="generalization",
                    related_metric_or_finding=gen.primary_metric,
                ),
                action_rule_ids=[
                    "ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY",
                    "ACT_EXPAND_TRAINING_OR_CV",
                ],
            )
        )
    elif diag == GeneralizationDiagnosis.UNDERFITTING:
        ev_str = (
            f"diagnosis=underfitting, train={gen.training_score}, val={gen.validation_score}, "
            f"gap={gap_val}"
        )
        causes = [
            _make_cause(
                "RC_GEN_LOW_CAPACITY",
                "Insufficient model capacity or excessive regularization",
                "Model constraints or linear assumptions may fail to capture key patterns.",
                EvidenceStrength.MODERATE,
                [ev_str],
            ),
            _make_cause(
                "RC_GEN_FEATURE_REP",
                "Limited feature representation",
                "Available input features may lack predictive signal or interaction terms.",
                EvidenceStrength.LOW,
                [ev_str],
            ),
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_GEN_UNDERFITTING",
                    category=IssueCategory.GENERALIZATION,
                    title="Model underfitting detected",
                    description=ev_str,
                    severity=gen.severity,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="generalization",
                            metric_or_field="diagnosis",
                            observed_value="underfitting",
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="generalization",
                    related_metric_or_finding=gen.primary_metric,
                ),
                action_rule_ids=["ACT_INCREASE_CAPACITY_OR_REDUCE_REG"],
            )
        )
    elif diag == GeneralizationDiagnosis.HIGH_VARIANCE:
        lc_std = gen.learning_curve.validation_score_std if gen.learning_curve else None
        ev_str = f"diagnosis=high_variance, lc_val_std={lc_std}, gap={gap_val}"
        causes = [
            _make_cause(
                "RC_GEN_HIGH_VARIANCE",
                "Unstable validation sensitivity across training subsets",
                (
                    "Small dataset partitions or unregularized splits create "
                    "noisy generalization behavior."
                ),
                EvidenceStrength.MODERATE,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_GEN_HIGH_VARIANCE",
                    category=IssueCategory.GENERALIZATION,
                    title="High validation variance across subsets",
                    description=ev_str,
                    severity=gen.severity,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="generalization",
                            metric_or_field="learning_curve.validation_score_std",
                            observed_value=lc_std,
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.MODERATE,
                    source_engine="generalization",
                    related_metric_or_finding="learning_curve",
                ),
                action_rule_ids=["ACT_EXPAND_TRAINING_OR_CV"],
            )
        )
    elif diag == GeneralizationDiagnosis.INCONCLUSIVE:
        ev_str = "diagnosis=inconclusive (missing training or validation split)"
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_GEN_INCONCLUSIVE",
                    category=IssueCategory.GENERALIZATION,
                    title="Generalization analysis inconclusive",
                    description=ev_str,
                    severity=SeverityLevel.LOW,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="generalization",
                            metric_or_field="diagnosis",
                            observed_value="inconclusive",
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[
                        (
                            "Supply both X_train/y_train and X_test/y_test "
                            "to compute train/validation gaps."
                        )
                    ],
                    root_causes=[],
                    evidence_strength=EvidenceStrength.LOW,
                    source_engine="generalization",
                    related_metric_or_finding="generalization_gap",
                ),
                action_rule_ids=["ACT_SUPPLY_TRAIN_VALIDATION_SPLITS"],
            )
        )
    return out


def _detect_robustness_issues(bundle: AuditBundle, cfg: AdvisorConfig) -> list[IssueBlueprint]:
    out: list[IssueBlueprint] = []
    rob = bundle.robustness
    pert = bundle.perturbation
    th = cfg.thresholds

    if rob is not None:
        score = float(rob.score.overall_score)
        if score < th.min_robustness_score:
            sev = (
                SeverityLevel.CRITICAL
                if score < th.critical_robustness_score
                else SeverityLevel.HIGH
            )
            weak_strats = sorted(
                {
                    sc.strategy.value
                    for sc in rob.scenarios
                    if sc.applied and sc.scenario_score is not None and sc.scenario_score < 70.0
                }
            )
            ev_str = (
                f"robustness_score={score:.1f}/100 (< {th.min_robustness_score:.0f}), "
                f"weak_scenarios={weak_strats}"
            )
            causes = [
                _make_cause(
                    "RC_ROB_FRAGILITY",
                    "Sensitivity to input noise, missingness, or distribution extremes",
                    (
                        "Sharp decision boundaries or heavy reliance on unscaled numeric "
                        "features can break predictions under perturbations."
                    ),
                    EvidenceStrength.HIGH,
                    [ev_str],
                )
            ]
            rule_ids = ["ACT_HARDEN_SENSITIVE_FEATURES"]
            if any(
                sc.applied and sc.strategy == PerturbationStrategy.MISSING_VALUE
                and (sc.scenario_score or 100.0) < 70.0
                for sc in rob.scenarios
            ):
                rule_ids.append("ACT_ADD_IMPUTATION_PIPELINE")
            out.append(
                IssueBlueprint(
                    issue=DetectedIssue(
                        issue_id="ISS_ROB_LOW_SCORE",
                        category=IssueCategory.ROBUSTNESS,
                        title="Low perturbation robustness score",
                        description=ev_str,
                        severity=sev,
                        observed_evidence=[
                            EvidenceItem(
                                source_engine="robustness",
                                metric_or_field="score.overall_score",
                                observed_value=round(score, 2),
                                summary=ev_str,
                            )
                        ],
                        possible_explanations=[c.description for c in causes],
                        root_causes=causes,
                        evidence_strength=EvidenceStrength.HIGH,
                        source_engine="robustness",
                        related_metric_or_finding="robustness_score",
                    ),
                    action_rule_ids=rule_ids,
                )
            )

    if pert is not None:
        flip = pert.mean_label_flip_rate
        if flip is not None and flip > th.max_label_flip_rate:
            sev = SeverityLevel.HIGH if flip > 0.30 else SeverityLevel.MEDIUM
            ev_str = (
                f"mean_label_flip_rate={flip:.4f} (> {th.max_label_flip_rate:.2f}), "
                f"sensitive_features={pert.most_sensitive_features[:5]}"
            )
            causes = [
                _make_cause(
                    "RC_PERT_LABEL_FLIPS",
                    "Frequent prediction flips under controlled perturbations",
                    "Predictions sit close to decision boundaries on sensitive features.",
                    EvidenceStrength.HIGH,
                    [ev_str],
                )
            ]
            out.append(
                IssueBlueprint(
                    issue=DetectedIssue(
                        issue_id="ISS_ROB_LABEL_FLIPS",
                        category=IssueCategory.ROBUSTNESS,
                        title="Excessive label-flip rate under perturbation",
                        description=ev_str,
                        severity=sev,
                        observed_evidence=[
                            EvidenceItem(
                                source_engine="robustness",
                                metric_or_field="perturbation.mean_label_flip_rate",
                                observed_value=round(flip, 4),
                                summary=ev_str,
                            )
                        ],
                        possible_explanations=[c.description for c in causes],
                        root_causes=causes,
                        evidence_strength=EvidenceStrength.HIGH,
                        source_engine="robustness",
                        related_metric_or_finding="mean_label_flip_rate",
                    ),
                    action_rule_ids=["ACT_HARDEN_SENSITIVE_FEATURES"],
                )
            )
    return out


def _detect_drift_issues(bundle: AuditBundle, cfg: AdvisorConfig) -> list[IssueBlueprint]:
    out: list[IssueBlueprint] = []
    drift = bundle.drift
    if drift is None:
        return out

    th = cfg.thresholds
    if drift.concept_drift.concept_drift_suspected:
        ev_str = (
            f"concept_drift_suspected=True, "
            f"deg_pct={drift.concept_drift.relative_degradation_pct}, "
            f"sev={drift.concept_drift.severity.value}"
        )
        causes = [
            _make_cause(
                "RC_DRIFT_CONCEPT",
                "Target relationship shift in current data",
                (
                    "Feature-to-target relationships may have changed relative to "
                    "training distribution."
                ),
                EvidenceStrength.HIGH,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_DRIFT_CONCEPT",
                    category=IssueCategory.DRIFT,
                    title="Concept drift and labeled performance degradation detected",
                    description=ev_str,
                    severity=SeverityLevel.CRITICAL
                    if drift.concept_drift.severity == SeverityLevel.CRITICAL
                    else SeverityLevel.HIGH,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="drift",
                            metric_or_field="concept_drift.concept_drift_suspected",
                            observed_value=True,
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="drift",
                    related_metric_or_finding="concept_drift",
                ),
                action_rule_ids=["ACT_RETRAIN_ON_RECENT_DATA"],
            )
        )

    if (
        drift.data_drift.drifted_feature_count > 0
        or drift.score.drift_severity_score > th.max_drift_severity_score
    ):
        sev = (
            SeverityLevel.HIGH
            if drift.score.drift_severity_score >= 60.0
            else SeverityLevel.MEDIUM
        )
        ev_str = (
            f"drifted_features={drift.data_drift.drifted_feature_count}/"
            f"{drift.data_drift.tested_feature_count}, "
            f"drift_severity_score={drift.score.drift_severity_score:.1f}"
        )
        causes = [
            _make_cause(
                "RC_DRIFT_COVARIATE",
                "Input feature distribution shift",
                (
                    "Upstream data pipelines or real-world input populations "
                    "may differ from reference data."
                ),
                EvidenceStrength.HIGH,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_DRIFT_COVARIATE",
                    category=IssueCategory.DRIFT,
                    title="Feature distribution drift detected",
                    description=ev_str,
                    severity=sev,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="drift",
                            metric_or_field="data_drift.drifted_feature_count",
                            observed_value=drift.data_drift.drifted_feature_count,
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="drift",
                    related_metric_or_finding="data_drift",
                ),
                action_rule_ids=["ACT_INVESTIGATE_FEATURE_DRIFT"],
            )
        )

    if drift.prediction_drift.drifted:
        ev_str = f"prediction_drift.drifted=True, psi={drift.prediction_drift.psi}"
        causes = [
            _make_cause(
                "RC_DRIFT_PREDICTION",
                "Shifted prediction output distribution",
                "Changes in model inputs or calibration drift can alter output rates.",
                EvidenceStrength.MODERATE,
                [ev_str],
            )
        ]
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_DRIFT_PREDICTION",
                    category=IssueCategory.DRIFT,
                    title="Prediction output drift detected",
                    description=ev_str,
                    severity=SeverityLevel.MEDIUM,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="drift",
                            metric_or_field="prediction_drift.drifted",
                            observed_value=True,
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[c.description for c in causes],
                    root_causes=causes,
                    evidence_strength=EvidenceStrength.MODERATE,
                    source_engine="drift",
                    related_metric_or_finding="prediction_drift",
                ),
                action_rule_ids=["ACT_INVESTIGATE_FEATURE_DRIFT"],
            )
        )

    return out


def _detect_explainability_and_deployment_issues(
    bundle: AuditBundle,
    cfg: AdvisorConfig,
) -> list[IssueBlueprint]:
    out: list[IssueBlueprint] = []
    th = cfg.thresholds

    xai = bundle.explainability
    if xai is not None and xai.global_importances:
        abs_vals = [abs(float(e.importance)) for e in xai.global_importances]
        total_imp = sum(abs_vals)
        if total_imp > 0.0 and len(abs_vals) >= 2:
            top_share = max(abs_vals) / total_imp
            if top_share >= th.dominant_feature_share:
                top_feat = xai.global_importances[0].feature
                ev_str = f"top_feature='{top_feat}', importance_share={top_share:.3f}"
                causes = [
                    _make_cause(
                        "RC_XAI_DOMINANT_FEATURE",
                        "Heavy concentration of model reliance on one feature",
                        (
                            "Over-reliance on one dominant signal increases fragility "
                            "if that feature drifts or degrades."
                        ),
                        EvidenceStrength.MODERATE,
                        [ev_str],
                    )
                ]
                out.append(
                    IssueBlueprint(
                        issue=DetectedIssue(
                            issue_id="ISS_XAI_DOMINANT_FEATURE",
                            category=IssueCategory.EXPLAINABILITY,
                            title="Dominant single-feature reliance",
                            description=ev_str,
                            severity=SeverityLevel.MEDIUM,
                            observed_evidence=[
                                EvidenceItem(
                                    source_engine="explainability",
                                    metric_or_field="global_importances[0]",
                                    observed_value=round(top_share, 4),
                                    summary=ev_str,
                                )
                            ],
                            possible_explanations=[c.description for c in causes],
                            root_causes=causes,
                            evidence_strength=EvidenceStrength.MODERATE,
                            source_engine="explainability",
                            related_metric_or_finding=top_feat,
                        ),
                        action_rule_ids=["ACT_AUDIT_DOMINANT_FEATURE"],
                    )
                )

    bench = bundle.benchmark
    if bench is not None and bench.executed:
        lat = bench.batch_latency.mean_ms if bench.batch_latency else (
            bench.single_sample_latency.mean_ms if bench.single_sample_latency else None
        )
        if lat is not None and lat > th.max_latency_ms:
            sev = SeverityLevel.HIGH if lat > th.critical_latency_ms else SeverityLevel.MEDIUM
            ev_str = f"mean_latency_ms={lat:.2f}ms (> {th.max_latency_ms:.1f}ms)"
            causes = [
                _make_cause(
                    "RC_BENCH_HIGH_LATENCY",
                    "Slow inference execution or heavy ensemble depth",
                    (
                        "Large estimator counts, unbatched overhead, or complex "
                        "preprocessing pipelines can increase inference time."
                    ),
                    EvidenceStrength.HIGH,
                    [ev_str],
                )
            ]
            out.append(
                IssueBlueprint(
                    issue=DetectedIssue(
                        issue_id="ISS_DEPLOY_HIGH_LATENCY",
                        category=IssueCategory.DEPLOYMENT,
                        title="Excessive inference latency",
                        description=ev_str,
                        severity=sev,
                        observed_evidence=[
                            EvidenceItem(
                                source_engine="benchmarking",
                                metric_or_field="latency.mean_ms",
                                observed_value=round(lat, 4),
                                summary=ev_str,
                            )
                        ],
                        possible_explanations=[c.description for c in causes],
                        root_causes=causes,
                        evidence_strength=EvidenceStrength.HIGH,
                        source_engine="benchmarking",
                        related_metric_or_finding="mean_ms",
                    ),
                    action_rule_ids=["ACT_OPTIMIZE_INFERENCE_LATENCY"],
                )
            )

        size_mb = bench.resources.artifact_size_mb
        if size_mb is not None and size_mb > th.max_artifact_size_mb:
            ev_str = f"artifact_size_mb={size_mb:.2f}MB (> {th.max_artifact_size_mb:.1f}MB)"
            out.append(
                IssueBlueprint(
                    issue=DetectedIssue(
                        issue_id="ISS_DEPLOY_LARGE_ARTIFACT",
                        category=IssueCategory.DEPLOYMENT,
                        title="Large model artifact footprint",
                        description=ev_str,
                        severity=SeverityLevel.MEDIUM,
                        observed_evidence=[
                            EvidenceItem(
                                source_engine="benchmarking",
                                metric_or_field="resources.artifact_size_mb",
                                observed_value=round(size_mb, 4),
                                summary=ev_str,
                            )
                        ],
                        possible_explanations=[
                            "Deep trees or large parameter count increase serialized model size."
                        ],
                        root_causes=[],
                        evidence_strength=EvidenceStrength.HIGH,
                        source_engine="benchmarking",
                        related_metric_or_finding="artifact_size_mb",
                    ),
                    action_rule_ids=["ACT_OPTIMIZE_INFERENCE_LATENCY"],
                )
            )

    if bundle.failed_checks:
        failed_names = ", ".join(sorted(bundle.failed_checks.keys()))
        ev_str = f"failed_checks={failed_names}"
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_REL_FAILED_CHECKS",
                    category=IssueCategory.RELIABILITY,
                    title="One or more audit sub-checks failed",
                    description=ev_str,
                    severity=SeverityLevel.HIGH,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="advanced_testing",
                            metric_or_field="failed_checks",
                            observed_value=len(bundle.failed_checks),
                            summary=ev_str,
                        )
                    ],
                    possible_explanations=[
                        (
                            "Runtime errors, missing dependencies, or unsupported model "
                            "operations disrupted complete verification."
                        )
                    ],
                    root_causes=[],
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="advanced_testing",
                    related_metric_or_finding="failed_checks",
                ),
                action_rule_ids=["ACT_FIX_FAILED_AUDIT_CHECKS"],
            )
        )

    return out


def _detect_universal_domain_issues(bundle: AuditBundle) -> list[IssueBlueprint]:
    out: list[IssueBlueprint] = []
    uv = bundle.universal
    if uv is None:
        return out

    if uv.image_quality is not None and uv.image_quality.issues:
        bad_cnt = (
            uv.image_quality.missing_file_count
            + uv.image_quality.corrupted_image_count
            + uv.image_quality.invalid_bbox_count
        )
        sev = SeverityLevel.HIGH if bad_cnt > 0 else SeverityLevel.MEDIUM
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_UV_IMAGE_QUALITY",
                    category=IssueCategory.DATA_QUALITY,
                    title="Computer vision dataset/annotation quality defects detected",
                    description=" ".join(uv.image_quality.issues[:3]),
                    severity=sev,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="universal_vision",
                            metric_or_field="image_quality.issues",
                            observed_value=len(uv.image_quality.issues),
                            summary=uv.image_quality.issues[0],
                        )
                    ],
                    possible_explanations=[
                        "Missing/corrupted images, mismatched channels, or invalid boxes."
                    ],
                    root_causes=[],
                    evidence_strength=_strength_for_severity(sev),
                    source_engine="universal",
                    related_metric_or_finding="image_quality",
                ),
                action_rule_ids=["ACT_FIX_DOMAIN_DATA_QUALITY"],
            )
        )

    if uv.text_quality is not None and uv.text_quality.issues:
        leak = uv.text_quality.train_test_overlap_count > 0
        sev = SeverityLevel.CRITICAL if leak else SeverityLevel.MEDIUM
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_UV_TEXT_QUALITY",
                    category=IssueCategory.DATA_LEAKAGE if leak else IssueCategory.DATA_QUALITY,
                    title=(
                        "NLP train/test text leakage detected"
                        if leak
                        else "NLP text quality defects detected"
                    ),
                    description=" ".join(uv.text_quality.issues[:3]),
                    severity=sev,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="universal_nlp",
                            metric_or_field="text_quality.train_test_overlap_count",
                            observed_value=uv.text_quality.train_test_overlap_count,
                            summary=uv.text_quality.issues[0],
                        )
                    ],
                    possible_explanations=[
                        "Duplicate/overlapping texts or empty/malformed text records."
                    ],
                    root_causes=[],
                    evidence_strength=_strength_for_severity(sev),
                    source_engine="universal",
                    related_metric_or_finding="text_quality",
                ),
                action_rule_ids=["ACT_FIX_DOMAIN_DATA_QUALITY"],
            )
        )

    if uv.time_series_quality is not None and uv.time_series_quality.issues:
        tsq = uv.time_series_quality
        leak_or_order = tsq.future_leakage_suspected or tsq.out_of_order_count > 0
        sev = SeverityLevel.CRITICAL if tsq.future_leakage_suspected else (
            SeverityLevel.HIGH if tsq.out_of_order_count > 0 else SeverityLevel.MEDIUM
        )
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_UV_TS_QUALITY",
                    category=(
                        IssueCategory.DATA_LEAKAGE
                        if leak_or_order
                        else IssueCategory.DATA_QUALITY
                    ),
                    title="Time-series ordering, timestamp, or leakage defects detected",
                    description=" ".join(tsq.issues[:3]),
                    severity=sev,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="universal_time_series",
                            metric_or_field="time_series_quality",
                            observed_value=tsq.out_of_order_count + tsq.gap_count,
                            summary=tsq.issues[0],
                        )
                    ],
                    possible_explanations=[
                        "Unsorted timestamps, missing intervals, or future-to-past split overlap."
                    ],
                    root_causes=[],
                    evidence_strength=_strength_for_severity(sev),
                    source_engine="universal",
                    related_metric_or_finding="time_series_quality",
                ),
                action_rule_ids=["ACT_FIX_TEMPORAL_ORDER_AND_LEAKAGE"],
            )
        )

    high_flip = [
        sc
        for sc in uv.robustness_scenarios
        if sc.executed and sc.prediction_flip_rate is not None and sc.prediction_flip_rate >= 0.25
    ]
    if high_flip or (
        uv.adversarial is not None
        and uv.adversarial.max_flip_rate is not None
        and uv.adversarial.max_flip_rate >= 0.25
    ):
        flip_val = (
            uv.adversarial.max_flip_rate
            if (uv.adversarial is not None and uv.adversarial.max_flip_rate is not None)
            else max(sc.prediction_flip_rate or 0.0 for sc in high_flip)
        )
        out.append(
            IssueBlueprint(
                issue=DetectedIssue(
                    issue_id="ISS_UV_DOMAIN_ROBUSTNESS",
                    category=IssueCategory.ROBUSTNESS,
                    title=f"Elevated prediction sensitivity under {uv.domain.value} perturbations",
                    description=(
                        f"Max prediction flip rate reached {flip_val:.3f} across domain "
                        "robustness/adversarial probes."
                    ),
                    severity=SeverityLevel.HIGH,
                    observed_evidence=[
                        EvidenceItem(
                            source_engine="universal",
                            metric_or_field="max_flip_rate",
                            observed_value=round(flip_val, 4),
                            summary=f"max_flip_rate={flip_val:.3f}",
                        )
                    ],
                    possible_explanations=[
                        "Model decision boundaries are sensitive to realistic domain perturbations."
                    ],
                    root_causes=[],
                    evidence_strength=EvidenceStrength.HIGH,
                    source_engine="universal",
                    related_metric_or_finding="domain_robustness",
                ),
                action_rule_ids=["ACT_IMPROVE_DOMAIN_ROBUSTNESS"],
            )
        )

    return out


def detect_issues(bundle: AuditBundle, cfg: AdvisorConfig) -> list[IssueBlueprint]:
    """Run all evidence-based issue detection rules against normalized audit results."""
    return [
        *_detect_data_quality_and_leakage_issues(bundle, cfg),
        *_detect_generalization_issues(bundle),
        *_detect_evaluation_issues(bundle, cfg),
        *_detect_robustness_issues(bundle, cfg),
        *_detect_drift_issues(bundle, cfg),
        *_detect_explainability_and_deployment_issues(bundle, cfg),
        *_detect_universal_domain_issues(bundle),
    ]


__all__ = ["IssueBlueprint", "detect_issues"]
