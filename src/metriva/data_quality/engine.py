"""DataQualityEngine orchestrator and reusable CLI/SDK/Web integration functions."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from metriva.core.enums import SeverityLevel
from metriva.core.exceptions import MetrivaError
from metriva.data_quality._normalize import NormalizedDataset, normalize_dataset
from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.duplicates import analyze_duplicates
from metriva.data_quality.exceptions import DataQualityError
from metriva.data_quality.features import analyze_features
from metriva.data_quality.imbalance import analyze_class_imbalance
from metriva.data_quality.leakage import detect_leakage
from metriva.data_quality.missingness import analyze_missing_values
from metriva.data_quality.outliers import detect_outliers
from metriva.data_quality.profiling import profile_dataset
from metriva.data_quality.results import DataQualityFinding, DataQualityResult
from metriva.data_quality.scoring import compute_data_quality_score


class DataQualityEngine:
    """Shared Core Engine for dataset quality auditing and data leakage detection.

    Designed for direct reuse across CLI, Python SDK, and Web/Local Agent services.
    """

    def audit(
        self,
        data: Any,
        *,
        target: Any = None,
        test_data: Any = None,
        test_target: Any = None,
        feature_names: Sequence[str] | None = None,
        config: DataQualityConfig | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DataQualityResult:
        """Execute non-mutating dataset profiling, quality checks, and leakage detection."""
        cfg = config or DataQualityConfig()
        start_perf = time.perf_counter()
        audited_at = datetime.now(timezone.utc)

        try:
            dataset: NormalizedDataset = normalize_dataset(
                data,
                target=target,
                feature_names=feature_names,
                config=cfg,
            )
            test_dataset: NormalizedDataset | None = None
            if test_data is not None:
                test_dataset = normalize_dataset(
                    test_data,
                    target=test_target,
                    feature_names=feature_names,
                    config=cfg,
                )

            warnings: list[str] = []
            skipped_checks: dict[str, str] = {}
            findings: list[DataQualityFinding] = []
            recommendations = []

            if dataset.row_count == 0 or dataset.column_count == 0:
                findings.append(
                    DataQualityFinding(
                        category="schema_types",
                        severity=SeverityLevel.CRITICAL,
                        affected_columns=[],
                        title="Empty dataset supplied",
                        description=(
                            f"Dataset has {dataset.row_count} row(s) and "
                            f"{dataset.column_count} feature column(s)."
                        ),
                        evidence={
                            "row_count": dataset.row_count,
                            "column_count": dataset.column_count,
                        },
                    )
                )
                warnings.append(
                    "Dataset is empty (0 rows or 0 feature columns); statistical checks skipped."
                )

            dup_report, dup_findings, dup_recs = analyze_duplicates(dataset, cfg)
            profile = profile_dataset(
                dataset,
                cfg,
                duplicate_row_count=dup_report.duplicate_row_count,
                duplicate_row_pct=dup_report.duplicate_row_pct,
            )
            miss_report, miss_findings, miss_recs = analyze_missing_values(dataset, cfg)
            outlier_report, outlier_findings, outlier_recs = detect_outliers(dataset, cfg)
            imb_report, imb_findings, imb_recs = analyze_class_imbalance(dataset, cfg)
            feat_report, feat_findings = analyze_features(dataset, profile, dup_report, cfg)
            leakage_report, leak_recs = detect_leakage(
                dataset,
                feat_report,
                cfg,
                test_dataset=test_dataset,
            )

            findings.extend(miss_findings)
            findings.extend(dup_findings)
            findings.extend(outlier_findings)
            findings.extend(imb_findings)
            findings.extend(feat_findings)

            recommendations.extend(miss_recs)
            recommendations.extend(dup_recs)
            recommendations.extend(outlier_recs)
            recommendations.extend(imb_recs)
            recommendations.extend(leak_recs)

            if not imb_report.applicable and imb_report.unavailable_reason:
                skipped_checks["class_imbalance"] = imb_report.unavailable_reason
            for col_name, reason in outlier_report.skipped_columns.items():
                skipped_checks[f"outliers.{col_name}"] = reason
            skipped_checks.update(leakage_report.checks_skipped)

            score = compute_data_quality_score(
                profile=profile,
                missing_values=miss_report,
                duplicates=dup_report,
                outliers=outlier_report,
                class_imbalance=imb_report,
                leakage=leakage_report,
                config=cfg,
            )

            duration = max(0.0, time.perf_counter() - start_perf)
            return DataQualityResult(
                profile=profile,
                missing_values=miss_report,
                duplicates=dup_report,
                outliers=outlier_report,
                class_imbalance=imb_report,
                feature_analysis=feat_report,
                leakage=leakage_report,
                findings=findings,
                recommendations=recommendations,
                score=score,
                warnings=warnings,
                skipped_checks=skipped_checks,
                duration_seconds=duration,
                audited_at=audited_at,
                metadata=metadata or {},
            )

        except MetrivaError:
            raise
        except Exception as exc:
            raise DataQualityError(
                f"Data quality audit failed: {exc}",
                cause=exc,
            ) from exc


def audit_data_quality(
    data: Any,
    *,
    target: Any = None,
    target_column: str | None = None,
    test_data: Any = None,
    test_target: Any = None,
    feature_names: Sequence[str] | None = None,
    config: DataQualityConfig | None = None,
    metadata: dict[str, Any] | None = None,
) -> DataQualityResult:
    """Convenience entry point shared by SDK, CLI, and Web workflows."""
    effective_cfg = config
    if target_column is not None:
        effective_cfg = (
            config.model_copy(update={"target_column": target_column})
            if config is not None
            else DataQualityConfig(target_column=target_column)
        )
    return DataQualityEngine().audit(
        data,
        target=target,
        test_data=test_data,
        test_target=test_target,
        feature_names=feature_names,
        config=effective_cfg,
        metadata=metadata,
    )


__all__ = [
    "DataQualityEngine",
    "audit_data_quality",
]
