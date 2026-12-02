"""Rule-based ImprovementAdvisorEngine synthesizing prioritized, non-contradictory actions."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from metriva.ai.config import (
    AdvisorConfig,
    ImplementationDifficulty,
    RecommendationPriority,
)
from metriva.ai.detector import IssueBlueprint, detect_issues
from metriva.ai.inputs import AuditBundle, normalize_audit_bundle
from metriva.ai.providers import AdvisorNarrativeProvider, RuleBasedNarrativeProvider
from metriva.ai.results import (
    AdvisorRecommendation,
    AdvisorResult,
    DetectedIssue,
    IssueCategory,
    RootCauseCandidate,
)
from metriva.core.enums import SeverityLevel

_PRIORITY_ORDER: dict[RecommendationPriority, int] = {
    RecommendationPriority.CRITICAL: 0,
    RecommendationPriority.HIGH: 1,
    RecommendationPriority.MEDIUM: 2,
    RecommendationPriority.LOW: 3,
    RecommendationPriority.INFORMATIONAL: 4,
}


@dataclass(frozen=True)
class _ActionTemplate:
    rule_id: str
    title: str
    description: str
    suggested_action: str
    expected_benefit: str
    difficulty: ImplementationDifficulty


_ACTION_CATALOG: dict[str, _ActionTemplate] = {
    "ACT_RESOLVE_LEAKAGE_FIRST": _ActionTemplate(
        rule_id="ACT_RESOLVE_LEAKAGE_FIRST",
        title="Investigate and remove data leakage before trusting evaluation metrics",
        description="Leakage or train/test overlap contaminates metric reliability.",
        suggested_action=(
            "Remove post-outcome/identifier features, deduplicate across train/test splits, "
            "and re-verify metrics on clean holdout data."
        ),
        expected_benefit="Restores valid, uninflated offline performance estimates.",
        difficulty=ImplementationDifficulty.HIGH,
    ),
    "ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY": _ActionTemplate(
        rule_id="ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY",
        title="Increase regularization or constrain model complexity",
        description="Overfitting indicates the estimator fits training noise more than signal.",
        suggested_action=(
            "Tune regularization (L2/L1 penalty, tree max_depth/min_samples_leaf, dropout, "
            "or early stopping) and apply feature selection."
        ),
        expected_benefit="Narrows generalization gap and stabilizes unseen test performance.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_INCREASE_CAPACITY_OR_REDUCE_REG": _ActionTemplate(
        rule_id="ACT_INCREASE_CAPACITY_OR_REDUCE_REG",
        title="Increase model capacity or reduce excessive regularization",
        description="Underfitting indicates the model fails to learn training structure.",
        suggested_action=(
            "Relax regularization constraints, evaluate a higher-capacity model family, "
            "or add interaction/domain features."
        ),
        expected_benefit="Improves both training fit and downstream validation scores.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_EXPAND_TRAINING_OR_CV": _ActionTemplate(
        rule_id="ACT_EXPAND_TRAINING_OR_CV",
        title="Evaluate with k-fold cross-validation and collect representative training data",
        description="High validation variance shows sensitivity to specific data partitions.",
        suggested_action=(
            "Use stratified k-fold cross-validation during model selection and gather more "
            "representative training samples where feasible."
        ),
        expected_benefit="Reduces validation variance and yields tighter error bars.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_REVIEW_CAPACITY_FEATURES": _ActionTemplate(
        rule_id="ACT_REVIEW_CAPACITY_FEATURES",
        title="Audit feature quality and model architecture fit",
        description="Core predictive accuracy or explained variance falls below target thresholds.",
        suggested_action=(
            "Inspect misclassified/high-error cohorts, engineer stronger features, and compare "
            "alternative estimators via Metriva model comparison."
        ),
        expected_benefit="Addresses baseline predictive error across validation slices.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_IMPROVE_MINORITY_RECALL": _ActionTemplate(
        rule_id="ACT_IMPROVE_MINORITY_RECALL",
        title="Mitigate class imbalance and tune class-specific decision thresholds",
        description="Low recall or minority-class disparity reduces reliability on positive cases.",
        suggested_action=(
            "Evaluate class_weight='balanced', probability calibration/threshold tuning, "
            "or stratified resampling (applied only inside training folds)."
        ),
        expected_benefit="Improves minority-class recall and balanced accuracy.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_TUNE_DECISION_THRESHOLD": _ActionTemplate(
        rule_id="ACT_TUNE_DECISION_THRESHOLD",
        title="Calibrate probabilities and tune classification threshold",
        description="Precision/F1 trade-offs may reflect uncalibrated default 0.5 cutoffs.",
        suggested_action=(
            "Review calibration curves and select a validation-tuned classification threshold "
            "aligned with false-positive tolerance."
        ),
        expected_benefit="Balances precision and recall without retraining from scratch.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_CHECK_CLASS_BALANCE_THRESHOLD": _ActionTemplate(
        rule_id="ACT_CHECK_CLASS_BALANCE_THRESHOLD",
        title="Review decision boundary calibration and error modes",
        description="F1/accuracy indicate suboptimal class separation on current features.",
        suggested_action=(
            "Analyze confusion-matrix errors and verify feature scaling and encoding consistency."
        ),
        expected_benefit="Improves overall classification precision-recall harmony.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_CHECK_TARGET_SCALING": _ActionTemplate(
        rule_id="ACT_CHECK_TARGET_SCALING",
        title="Inspect regression residuals, outliers, and target transformations",
        description="Elevated relative or squared errors often stem from skewed targets.",
        suggested_action=(
            "Inspect residual plots for extreme targets and test monotonic target transforms "
            "(e.g., log1p for positive skewed targets) where appropriate."
        ),
        expected_benefit="Reduces outlier sensitivity and relative error (MAPE/RMSE).",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_INVESTIGATE_MISSING_VALUES": _ActionTemplate(
        rule_id="ACT_INVESTIGATE_MISSING_VALUES",
        title="Audit missing-value patterns and enforce pipeline imputation",
        description="High missingness degrades downstream stability and evaluation completeness.",
        suggested_action=(
            "Investigate root causes of missing columns and add deterministic imputer steps "
            "(fitted strictly on training splits) inside your model Pipeline."
        ),
        expected_benefit="Prevents inference errors and improves robustness under missing inputs.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_DEDUPLICATE_DATASET": _ActionTemplate(
        rule_id="ACT_DEDUPLICATE_DATASET",
        title="Deduplicate training and evaluation datasets",
        description="Exact duplicates bias metric confidence and risk split leakage.",
        suggested_action=(
            "Inspect duplicate keys/rows and deduplicate prior to train/test splitting."
        ),
        expected_benefit="Produces cleaner, unbiased validation metrics.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_PRUNE_REDUNDANT_FEATURES": _ActionTemplate(
        rule_id="ACT_PRUNE_REDUNDANT_FEATURES",
        title="Remove constant features and review collinear predictors",
        description="Zero-variance or redundant columns increase noise without adding signal.",
        suggested_action=(
            "Drop constant/near-constant features and consolidate redundant collinear columns."
        ),
        expected_benefit="Simplifies feature pipelines and stabilizes linear/importance behavior.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_SUPPLY_TRAIN_VALIDATION_SPLITS": _ActionTemplate(
        rule_id="ACT_SUPPLY_TRAIN_VALIDATION_SPLITS",
        title="Provide both training and validation splits for generalization analysis",
        description="Overfitting/underfitting cannot be measured from a single split alone.",
        suggested_action="Pass both X_train/y_train and X_test/y_test to generalization checks.",
        expected_benefit="Enables full train-vs-test gap and learning-curve diagnostics.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_HARDEN_SENSITIVE_FEATURES": _ActionTemplate(
        rule_id="ACT_HARDEN_SENSITIVE_FEATURES",
        title="Harden model stability on perturbation-sensitive features",
        description="Input noise or extreme perturbations disproportionately flip predictions.",
        suggested_action=(
            "Apply robust scaling/outlier clipping in preprocessing, augment edge-case training "
            "coverage, and smooth decision boundaries."
        ),
        expected_benefit="Reduces label-flip rates and raises perturbation stability.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_ADD_IMPUTATION_PIPELINE": _ActionTemplate(
        rule_id="ACT_ADD_IMPUTATION_PIPELINE",
        title="Add missing-value resilience in inference preprocessing",
        description="Perturbation checks show degradation when feature values become missing.",
        suggested_action=(
            "Wrap estimators in a Pipeline handling missing values cleanly "
            "with missingness indicators."
        ),
        expected_benefit="Maintains prediction continuity when upstream fields arrive null.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_RETRAIN_ON_RECENT_DATA": _ActionTemplate(
        rule_id="ACT_RETRAIN_ON_RECENT_DATA",
        title="Investigate concept drift and validate controlled retraining",
        description="Recent labeled performance degradation suggests relationship shift.",
        suggested_action=(
            "Audit recent labeled cohorts, verify feature/label semantics haven't changed, "
            "and benchmark a retrained candidate on fresh holdout data."
        ),
        expected_benefit="Addresses production accuracy decay caused by concept drift.",
        difficulty=ImplementationDifficulty.HIGH,
    ),
    "ACT_INVESTIGATE_FEATURE_DRIFT": _ActionTemplate(
        rule_id="ACT_INVESTIGATE_FEATURE_DRIFT",
        title="Investigate drifted feature distributions and upstream pipelines",
        description="Production feature or prediction distributions diverge from reference data.",
        suggested_action=(
            "Inspect drifted columns for schema/unit changes and gather recent labels to verify "
            "whether prediction accuracy has degraded."
        ),
        expected_benefit="Catches silent data pipeline regressions early.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_AUDIT_DOMINANT_FEATURE": _ActionTemplate(
        rule_id="ACT_AUDIT_DOMINANT_FEATURE",
        title="Verify stability and leakage safety of the dominant feature",
        description="Heavy reliance on a single feature creates single-point failure risk.",
        suggested_action=(
            "Verify the top predictor is available at inference time, not leaky, and monitored "
            "for drift."
        ),
        expected_benefit="Mitigates fragility from over-reliance on one predictor.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_OPTIMIZE_INFERENCE_LATENCY": _ActionTemplate(
        rule_id="ACT_OPTIMIZE_INFERENCE_LATENCY",
        title="Profile inference bottlenecks or evaluate a lighter candidate model",
        description="Latency or artifact size exceeds configured deployment budgets.",
        suggested_action=(
            "Profile preprocessing vs estimator predict() latency, test batch inference, or "
            "compare faster/smaller candidates using `metriva compare models`."
        ),
        expected_benefit="Lowers serving latency and memory/storage footprint.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_FIX_FAILED_AUDIT_CHECKS": _ActionTemplate(
        rule_id="ACT_FIX_FAILED_AUDIT_CHECKS",
        title="Resolve failed audit checks for complete model verification",
        description="Incomplete sub-checks leave blind spots in operational reliability.",
        suggested_action=(
            "Inspect `failed_checks` diagnostics and `metriva doctor` for missing dependencies "
            "or mismatched input schemas."
        ),
        expected_benefit="Achieves full audit coverage across all quality/risk checks.",
        difficulty=ImplementationDifficulty.LOW,
    ),
    "ACT_FIX_DOMAIN_DATA_QUALITY": _ActionTemplate(
        rule_id="ACT_FIX_DOMAIN_DATA_QUALITY",
        title="Clean corrupted, empty, duplicate, or invalid domain samples/annotations",
        description=(
            "Domain-specific dataset defects degrade model reliability and split integrity."
        ),
        suggested_action=(
            "Filter unreadable images/empty texts, repair invalid bounding boxes, remove exact "
            "duplicates across train/test splits, and re-run Metriva audit."
        ),
        expected_benefit="Eliminates corrupt-sample errors and text/image leakage risks.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
    "ACT_FIX_TEMPORAL_ORDER_AND_LEAKAGE": _ActionTemplate(
        rule_id="ACT_FIX_TEMPORAL_ORDER_AND_LEAKAGE",
        title="Enforce chronological time-series ordering and eliminate future leakage",
        description="Out-of-order observations or overlapping splits invalidate forecast accuracy.",
        suggested_action=(
            "Sort observations chronologically by timestamp, handle missing/irregular intervals "
            "explicitly, and verify strict train-before-test split cutoff."
        ),
        expected_benefit="Prevents lookahead leakage and restores trustworthy forecast estimates.",
        difficulty=ImplementationDifficulty.HIGH,
    ),
    "ACT_IMPROVE_DOMAIN_ROBUSTNESS": _ActionTemplate(
        rule_id="ACT_IMPROVE_DOMAIN_ROBUSTNESS",
        title="Improve model resilience under domain-specific perturbations",
        description=(
            "Domain robustness or bounded adversarial probes show elevated prediction flips."
        ),
        suggested_action=(
            "Augment training with realistic domain variations (photometric/blur, lexical casing, "
            "or temporal noise/spikes) while verifying label validity."
        ),
        expected_benefit="Lowers flip rates and stabilizes predictions under realistic shifts.",
        difficulty=ImplementationDifficulty.MEDIUM,
    ),
}


def _compute_priority(issue: DetectedIssue) -> tuple[RecommendationPriority, str]:
    if issue.category == IssueCategory.DATA_LEAKAGE and issue.severity in (
        SeverityLevel.CRITICAL,
        SeverityLevel.HIGH,
    ):
        return (
            RecommendationPriority.CRITICAL,
            "Priority CRITICAL: confirmed/high-risk data leakage compromises metric validity.",
        )
    if issue.severity == SeverityLevel.CRITICAL:
        return (
            RecommendationPriority.CRITICAL,
            (
                f"Priority CRITICAL: critical severity in {issue.source_engine} "
                "backed by direct measurements."
            ),
        )
    if issue.severity == SeverityLevel.HIGH:
        return (
            RecommendationPriority.HIGH,
            (
                f"Priority HIGH: high severity issue ({issue.related_metric_or_finding}) "
                "affecting model trustworthiness or accuracy."
            ),
        )
    if issue.severity == SeverityLevel.MEDIUM:
        return (
            RecommendationPriority.MEDIUM,
            f"Priority MEDIUM: moderate impact observed in {issue.source_engine}.",
        )
    if issue.severity == SeverityLevel.LOW and issue.issue_id == "ISS_GEN_INCONCLUSIVE":
        return (
            RecommendationPriority.INFORMATIONAL,
            (
                "Priority INFORMATIONAL: additional training split needed "
                "to unlock generalization checks."
            ),
        )
    return (
        RecommendationPriority.LOW,
        f"Priority LOW: minor optimization opportunity detected in {issue.source_engine}.",
    )


def _reconcile_contradictions(
    recommendations: list[AdvisorRecommendation],
) -> tuple[list[AdvisorRecommendation], list[str]]:
    """Resolve conflicting actions (e.g., increase vs decrease regularization simultaneously)."""
    warnings: list[str] = []
    by_rule = {rec.rule_id: rec for rec in recommendations}
    if (
        "ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY" in by_rule
        and "ACT_INCREASE_CAPACITY_OR_REDUCE_REG" in by_rule
    ):
        over_rec = by_rule["ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY"]
        under_rec = by_rule["ACT_INCREASE_CAPACITY_OR_REDUCE_REG"]
        keep_over = _PRIORITY_ORDER[over_rec.priority] <= _PRIORITY_ORDER[under_rec.priority]
        drop_id = (
            "ACT_INCREASE_CAPACITY_OR_REDUCE_REG"
            if keep_over
            else "ACT_INCREASE_REG_OR_REDUCE_COMPLEXITY"
        )
        recommendations = [r for r in recommendations if r.rule_id != drop_id]
        warnings.append(
            "Suppressed contradictory regularization recommendation in favor of "
            "the higher-evidence diagnosis."
        )
    return recommendations, warnings


class ImprovementAdvisorEngine:
    """Shared deterministic Rule-Based Improvement Advisor across SDK, CLI, and Web."""

    def __init__(self, provider: AdvisorNarrativeProvider | None = None) -> None:
        self.provider: AdvisorNarrativeProvider = provider or RuleBasedNarrativeProvider()

    def advise(
        self,
        *,
        report: Any = None,
        evaluation: Any = None,
        data_quality: Any = None,
        generalization: Any = None,
        robustness: Any = None,
        perturbation: Any = None,
        drift: Any = None,
        explainability: Any = None,
        benchmark: Any = None,
        comparison: Any = None,
        universal: Any = None,
        advanced_testing: Any = None,
        config: AdvisorConfig | None = None,
    ) -> AdvisorResult:
        """Analyze available audit results without redundant execution or mutations."""
        start_perf = time.perf_counter()
        generated_at = datetime.now(timezone.utc)
        cfg = config or AdvisorConfig()

        bundle: AuditBundle = normalize_audit_bundle(
            report=report,
            evaluation=evaluation,
            data_quality=data_quality,
            generalization=generalization,
            robustness=robustness,
            perturbation=perturbation,
            drift=drift,
            explainability=explainability,
            benchmark=benchmark,
            comparison=comparison,
            universal=universal,
            advanced_testing=advanced_testing,
        )

        blueprints: list[IssueBlueprint] = detect_issues(bundle, cfg)
        issues = [bp.issue for bp in blueprints]
        all_root_causes: list[RootCauseCandidate] = []
        seen_rc: set[str] = set()
        for issue in issues:
            for rc in issue.root_causes:
                if rc.cause_id not in seen_rc:
                    seen_rc.add(rc.cause_id)
                    all_root_causes.append(rc)

        # Build deduplicated recommendations grouped by rule_id
        grouped: dict[str, dict[str, Any]] = {}
        for bp in blueprints:
            issue = bp.issue
            prio, prio_expl = _compute_priority(issue)
            ev_summaries = [ev.summary for ev in issue.observed_evidence]
            for rule_id in bp.action_rule_ids:
                tmpl = _ACTION_CATALOG.get(rule_id)
                if tmpl is None:
                    continue
                if rule_id not in grouped:
                    grouped[rule_id] = {
                        "tmpl": tmpl,
                        "priority": prio,
                        "severity": issue.severity,
                        "priority_explanation": prio_expl,
                        "category": issue.category,
                        "source_engine": issue.source_engine,
                        "evidence": list(ev_summaries),
                        "issue_ids": [issue.issue_id],
                    }
                else:
                    slot = grouped[rule_id]
                    if _PRIORITY_ORDER[prio] < _PRIORITY_ORDER[slot["priority"]]:
                        slot["priority"] = prio
                        slot["severity"] = issue.severity
                        slot["priority_explanation"] = prio_expl
                    for s in ev_summaries:
                        if s not in slot["evidence"]:
                            slot["evidence"].append(s)
                    if issue.issue_id not in slot["issue_ids"]:
                        slot["issue_ids"].append(issue.issue_id)

        recs: list[AdvisorRecommendation] = []
        for idx, (rule_id, slot) in enumerate(grouped.items(), start=1):
            tmpl = slot["tmpl"]
            assert tmpl is not None
            recs.append(
                AdvisorRecommendation(
                    recommendation_id=f"REC_{idx:03d}_{rule_id}",
                    rule_id=rule_id,
                    title=tmpl.title,
                    description=tmpl.description,
                    category=slot["category"],
                    priority=slot["priority"],
                    severity=slot["severity"],
                    priority_explanation=slot["priority_explanation"],
                    why_recommended=tmpl.description,
                    supporting_evidence=slot["evidence"],
                    suggested_action=tmpl.suggested_action,
                    expected_benefit=tmpl.expected_benefit,
                    implementation_difficulty=tmpl.difficulty,
                    related_issue_ids=slot["issue_ids"],
                    source_engine=slot["source_engine"],
                )
            )

        recs, conflict_warnings = _reconcile_contradictions(recs)
        category_rank = {
            IssueCategory.DATA_LEAKAGE: 0,
            IssueCategory.DATA_QUALITY: 1,
            IssueCategory.RELIABILITY: 2,
            IssueCategory.GENERALIZATION: 3,
            IssueCategory.DRIFT: 4,
            IssueCategory.ROBUSTNESS: 5,
            IssueCategory.PREDICTION_QUALITY: 6,
            IssueCategory.EXPLAINABILITY: 7,
            IssueCategory.DEPLOYMENT: 8,
        }
        recs.sort(
            key=lambda r: (
                _PRIORITY_ORDER[r.priority],
                category_rank.get(r.category, 99),
                r.rule_id,
            )
        )

        if not cfg.include_informational:
            recs = [r for r in recs if r.priority != RecommendationPriority.INFORMATIONAL]
        if cfg.min_priority is not None:
            cutoff = _PRIORITY_ORDER[cfg.min_priority]
            recs = [r for r in recs if _PRIORITY_ORDER[r.priority] <= cutoff]
        recs = recs[: cfg.max_recommendations]

        warnings: list[str] = [*conflict_warnings]
        if not bundle.analyzed_sources:
            warnings.append(
                "No MetrivaAI audit results were available; cannot detect model issues "
                "from empty input."
            )
        elif bundle.unavailable_sources:
            skipped_list = ", ".join(sorted(bundle.unavailable_sources))
            warnings.append(
                f"Unavailable audit categories omitted cleanly: {skipped_list}."
            )

        res = AdvisorResult(
            model_name=bundle.model_name,
            analyzed_sources=bundle.analyzed_sources,
            unavailable_sources=bundle.unavailable_sources,
            issues=issues,
            root_causes=all_root_causes,
            recommendations=recs,
            warnings=warnings,
            unsupported_analyses=dict(bundle.unsupported_checks),
            provider_used=(
                self.provider.provider_name
                if cfg.use_optional_provider
                else "deterministic_rule_engine"
            ),
            execution_metadata={
                "source_count": len(bundle.analyzed_sources),
                "issue_count": len(issues),
                "recommendation_count": len(recs),
            },
            duration_seconds=max(0.0, time.perf_counter() - start_perf),
            generated_at=generated_at,
        )
        if cfg.use_optional_provider:
            return self.provider.refine(res)
        return res


__all__ = ["ImprovementAdvisorEngine"]
