"""SDK unified model audit contract and developer-friendly result summaries."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import Field, field_validator

from metriva.advanced_testing import (
    AdvancedTestingResult,
    CheckStatus,
)
from metriva.ai import AdvisorResult, ModelHealthResult
from metriva.benchmarking import ModelBenchmarkResult
from metriva.comparison import ModelComparisonResult
from metriva.core.models import (
    AuditResult,
    DatasetMetadata,
    EvaluationConfig,
    MetrivaDomainModel,
    ModelMetadata,
    Recommendation,
)
from metriva.core.validation import validate_finite_float, validate_timezone_aware
from metriva.data_quality import DataQualityResult
from metriva.deployment import DeploymentAssessmentResult
from metriva.drift import DriftResult
from metriva.evaluation import EvaluationResult
from metriva.explainability import ExplainabilityResult
from metriva.generalization import GeneralizationResult
from metriva.preparation import ModelCompatibilityReport, PreparationOutcome
from metriva.robustness import (
    ModelTestFinding,
    PerturbationAnalysisReport,
    RobustnessResult,
)
from metriva.universal import AdversarialAssessmentReport, UniversalDomainResult

if TYPE_CHECKING:
    from metriva.reporting import (
        AuditHistoryEntry,
        ReportConfig,
        ReportDashboard,
        ReportExportFormat,
        StructuredAuditReport,
    )


class ModelAuditReport(MetrivaDomainModel):
    """Unified SDK report aggregating Core Engine audit, quality, evaluation, and testing."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    model_metadata: ModelMetadata
    dataset_metadata: DatasetMetadata | None = None
    evaluation_config: EvaluationConfig | None = None
    audit_result: AuditResult
    data_quality: DataQualityResult | None = None
    evaluation: EvaluationResult | None = None
    generalization: GeneralizationResult | None = None
    benchmark: ModelBenchmarkResult | None = None
    deployment_assessment: DeploymentAssessmentResult | None = None
    universal_domain: UniversalDomainResult | None = None
    advisor: AdvisorResult | None = None
    health: ModelHealthResult | None = None
    advanced_testing: AdvancedTestingResult | None = None
    preparation_outcome: PreparationOutcome | None = None
    compatibility_report: ModelCompatibilityReport | None = None
    scores: dict[str, float | None] = Field(default_factory=dict)
    findings: list[ModelTestFinding] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    check_statuses: dict[str, CheckStatus] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    audited_at: datetime

    @field_validator("scores")
    @classmethod
    def _check_scores(cls, value: dict[str, float | None]) -> dict[str, float | None]:
        return {
            k: None if v is None else validate_finite_float(v, f"scores[{k}]")
            for k, v in value.items()
        }

    @field_validator("duration_seconds")
    @classmethod
    def _check_dur(cls, value: float) -> float:
        return validate_finite_float(value, "duration_seconds")

    @field_validator("audited_at")
    @classmethod
    def _check_ts(cls, value: datetime) -> datetime:
        return validate_timezone_aware(value, "audited_at")

    def to_audit_result(self) -> AuditResult:
        """Return the underlying canonical Phase 2 AuditResult contract."""
        return self.audit_result

    def to_structured_report(self, *, config: ReportConfig | None = None) -> StructuredAuditReport:
        """Build a Phase 12 StructuredAuditReport without re-running underlying engines."""
        from metriva.reporting import ReportBuilder

        return ReportBuilder().build_audit_report(self, config=config)

    def show(
        self,
        *,
        output_path: str | Path | None = None,
        overwrite: bool = False,
        open_browser: bool | None = None,
        config: ReportConfig | None = None,
    ) -> ReportDashboard:
        """Render an offline interactive ReportDashboard for this model audit."""
        from metriva.reporting import ReportingEngine

        return ReportingEngine().show(
            self,
            output_path=output_path,
            overwrite=overwrite,
            open_browser=open_browser,
            config=config,
        )

    def export(
        self,
        output_path: str | Path,
        *,
        format: ReportExportFormat | str = "html",
        overwrite: bool = False,
        title: str | None = None,
        structured_json: bool = False,
        csv_table: str | None = None,
        config: ReportConfig | None = None,
    ) -> Path:
        """Export this audit report to HTML, PDF, JSON, CSV, or human text safely."""
        from metriva.reporting import ReportingEngine

        _rendered, saved = ReportingEngine().export(
            self,
            output_path=output_path,
            format=format,
            overwrite=overwrite,
            title=title,
            structured_json=structured_json,
            csv_table=csv_table,
            config=config,
        )
        assert saved is not None
        return saved

    def save_history(
        self,
        *,
        history_dir: str | Path | None = None,
        history_id: str | None = None,
    ) -> AuditHistoryEntry:
        """Save this audit report to local MetrivaAI history storage."""
        from metriva.reporting import ReportingEngine

        return ReportingEngine().save_history(
            self,
            history_dir=history_dir,
            history_id=history_id,
        )

    def summary(self) -> str:
        """Return a readable multi-line audit summary for scripts and notebooks."""
        return summarize_result(self)


def summarize_result(result: Any) -> str:
    """Format a concise, readable summary for any MetrivaAI result contract."""
    if isinstance(result, EvaluationResult):
        metric_parts = [
            f"{k}={v:.4f}" if v is not None else f"{k}=undefined" for k, v in result.metrics.items()
        ]
        metrics_str = ", ".join(metric_parts) if metric_parts else "none"
        return (
            f"EvaluationResult [{result.task_type.value}] | samples={result.sample_count} | "
            f"metrics: {metrics_str} | warnings={len(result.warnings)}"
        )

    if isinstance(result, DataQualityResult):
        return (
            f"DataQualityResult | score={result.score.overall_score:.1f}/100 | "
            f"rows={result.profile.row_count}, cols={result.profile.column_count} | "
            f"leakage_findings={len(result.leakage.findings)} | "
            f"findings={len(result.findings)}"
        )

    if isinstance(result, RobustnessResult):
        applied = sum(1 for s in result.scenarios if s.applied)
        return (
            f"RobustnessResult | score={result.score.overall_score:.1f}/100 | "
            f"scenarios_applied={applied}/{len(result.scenarios)} | "
            f"findings={len(result.findings)}"
        )

    if isinstance(result, PerturbationAnalysisReport):
        stab = (
            f"{result.prediction_stability_score:.1f}/100"
            if result.prediction_stability_score is not None
            else "n/a"
        )
        return (
            f"PerturbationAnalysisReport | stability={stab} | "
            f"experiments={len(result.experiments)} | "
            f"sensitive_features={result.most_sensitive_features}"
        )

    if isinstance(result, DriftResult):
        return (
            f"DriftResult | severity={result.score.drift_severity_score:.1f}/100 | "
            f"drifted_features={result.data_drift.drifted_feature_count}/"
            f"{result.data_drift.tested_feature_count} | "
            f"prediction_drifted={result.prediction_drift.drifted} | "
            f"concept_suspected={result.concept_drift.concept_drift_suspected}"
        )

    if isinstance(result, ExplainabilityResult):
        top = [e.feature for e in result.global_importances[:3]]
        return (
            f"ExplainabilityResult | samples={result.sample_count} | "
            f"methods={result.capability_report.methods_executed} | top_features={top}"
        )

    if isinstance(result, AdvancedTestingResult):
        return (
            f"AdvancedTestingResult | model={result.model_metadata.model_name} | "
            f"robustness={result.scores.robustness_score} | "
            f"stability={result.scores.prediction_stability_score} | "
            f"drift_severity={result.scores.data_drift_severity_score} | "
            f"findings={len(result.findings)}"
        )

    if isinstance(result, GeneralizationResult):
        return result.summary()

    if isinstance(result, ModelComparisonResult):
        return result.summary()

    if isinstance(result, ModelBenchmarkResult):
        return (
            f"ModelBenchmarkResult | model={result.model_name} | "
            f"executed={result.executed} | batch_size={result.batch_size}"
        )

    if isinstance(
        result,
        (
            AdvisorResult,
            DeploymentAssessmentResult,
            ModelHealthResult,
            UniversalDomainResult,
        ),
    ):
        return result.summary()

    if isinstance(result, AdversarialAssessmentReport):
        return (
            f"AdversarialAssessmentReport | domain={result.domain.value} | "
            f"regime={result.regime.value} | max_flip={result.max_flip_rate} | "
            f"certified={result.is_formal_certification}"
        )

    if isinstance(result, ModelAuditReport):
        lines = [
            f"ModelAuditReport | status={result.audit_result.status.value} | "
            f"model={result.model_metadata.model_name} ({result.model_metadata.framework.value})",
        ]
        if result.evaluation is not None:
            lines.append(f"  Evaluation: {summarize_result(result.evaluation)}")
        if result.data_quality is not None:
            lines.append(f"  Data Quality: {summarize_result(result.data_quality)}")
        if result.advanced_testing is not None:
            lines.append(f"  Advanced Testing: {summarize_result(result.advanced_testing)}")
        lines.append(
            f"  Findings: {len(result.findings)} | Recommendations: {len(result.recommendations)}"
        )
        return "\n".join(lines)

    if isinstance(result, AuditResult):
        return (
            f"AuditResult | status={result.status.value} | model={result.model.model_name} | "
            f"task={result.task_type.value} | metrics={result.metrics}"
        )

    if isinstance(result, MetrivaDomainModel):
        return f"{type(result).__name__}({', '.join(result.model_fields.keys())})"

    return repr(result)


__all__ = [
    "ModelAuditReport",
    "summarize_result",
]
