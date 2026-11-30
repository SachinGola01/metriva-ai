"""Duplicate row and duplicate column detection (non-mutating)."""

from __future__ import annotations

from collections import defaultdict

from metriva.core.enums import RecommendationCategory, SeverityLevel
from metriva.core.models import Recommendation
from metriva.data_quality._normalize import NormalizedDataset, canonical_cell_key
from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.exceptions import DataQualityError
from metriva.data_quality.results import DataQualityFinding, DuplicateReport


def analyze_duplicates(
    dataset: NormalizedDataset,
    config: DataQualityConfig,
) -> tuple[DuplicateReport, list[DataQualityFinding], list[Recommendation]]:
    """Detect exact duplicate rows and identical columns without removing data."""
    row_count = dataset.row_count
    findings: list[DataQualityFinding] = []
    recommendations: list[Recommendation] = []

    if config.duplicate_subset is not None:
        missing_subset = [
            col for col in config.duplicate_subset if col not in dataset.column_map
        ]
        if missing_subset:
            raise DataQualityError(
                f"Configured duplicate_subset column(s) not found: {missing_subset}.",
                context={"missing_columns": missing_subset},
            )
        row_cols = [dataset.column_map[name] for name in config.duplicate_subset]
    else:
        row_cols = list(dataset.columns)

    duplicate_row_count = 0
    if row_count > 0 and row_cols:
        seen_rows: set[tuple[tuple[int, object], ...]] = set()
        for row_idx in range(row_count):
            row_key = tuple(
                canonical_cell_key(col.values[row_idx], bool(col.missing_mask[row_idx]))
                for col in row_cols
            )
            if row_key in seen_rows:
                duplicate_row_count += 1
            else:
                seen_rows.add(row_key)

    duplicate_row_pct = float(duplicate_row_count / row_count) if row_count > 0 else 0.0

    duplicate_col_groups: list[list[str]] = []
    if config.check_duplicate_columns and row_count > 0 and dataset.column_count >= 2:
        col_buckets: dict[tuple[tuple[int, object], ...], list[str]] = defaultdict(list)
        for col in dataset.columns:
            col_sig = tuple(
                canonical_cell_key(val, bool(is_miss))
                for val, is_miss in zip(col.values, col.missing_mask, strict=True)
            )
            col_buckets[col_sig].append(col.name)
        duplicate_col_groups = [group for group in col_buckets.values() if len(group) > 1]

    if duplicate_row_count > 0:
        sev = (
            SeverityLevel.HIGH
            if duplicate_row_pct >= 0.10
            else SeverityLevel.MEDIUM
            if duplicate_row_pct >= 0.02
            else SeverityLevel.LOW
        )
        findings.append(
            DataQualityFinding(
                category="duplicates",
                severity=sev,
                affected_columns=[col.name for col in row_cols],
                title="Exact duplicate rows detected",
                description=(
                    f"Detected {duplicate_row_count} duplicate row(s) "
                    f"({duplicate_row_pct:.2%} of dataset)."
                ),
                evidence={
                    "duplicate_row_count": duplicate_row_count,
                    "duplicate_row_pct": duplicate_row_pct,
                },
            )
        )
        recommendations.append(
            Recommendation(
                title="Review and deduplicate repeated records before splitting",
                description=(
                    f"{duplicate_row_count} exact duplicate rows can bias metrics or leak across "
                    "random train/test splits."
                ),
                category=RecommendationCategory.DATA_QUALITY,
                severity=sev,
                evidence={"duplicate_row_count": duplicate_row_count},
                suggested_action=(
                    "Confirm whether repeated observations are expected; if unintended, "
                    "deduplicate prior to creating train/validation/test splits."
                ),
                confidence=0.85,
            )
        )

    if duplicate_col_groups:
        flat_dup_cols = [name for group in duplicate_col_groups for name in group]
        findings.append(
            DataQualityFinding(
                category="duplicates",
                severity=SeverityLevel.MEDIUM,
                affected_columns=flat_dup_cols,
                title="Identical duplicate columns detected",
                description=(
                    f"Found {len(duplicate_col_groups)} group(s) of columns with identical values."
                ),
                evidence={"duplicate_column_groups": duplicate_col_groups},
            )
        )
        recommendations.append(
            Recommendation(
                title="Remove redundant identical columns",
                description=f"Duplicate column groups: {duplicate_col_groups}.",
                category=RecommendationCategory.DATA_QUALITY,
                severity=SeverityLevel.MEDIUM,
                evidence={"duplicate_column_groups": duplicate_col_groups},
                suggested_action="Retain one canonical column per identical group.",
                confidence=0.90,
            )
        )

    report = DuplicateReport(
        duplicate_row_count=duplicate_row_count,
        duplicate_row_pct=duplicate_row_pct,
        subset_columns=config.duplicate_subset,
        duplicate_column_groups=duplicate_col_groups,
    )
    return report, findings, recommendations


__all__ = ["analyze_duplicates"]
