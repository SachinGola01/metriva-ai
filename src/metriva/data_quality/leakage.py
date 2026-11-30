"""Data leakage detection (target, identifier, train/test, temporal, and metadata)."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import numpy.typing as npt

from metriva.core.enums import RecommendationCategory, SeverityLevel
from metriva.core.models import Recommendation
from metriva.data_quality._normalize import (
    NormalizedColumn,
    NormalizedDataset,
    canonical_cell_key,
)
from metriva.data_quality.config import DataQualityConfig
from metriva.data_quality.exceptions import LeakageAnalysisError
from metriva.data_quality.results import (
    ColumnDType,
    FeatureAnalysisReport,
    LeakageFinding,
    LeakageReport,
    LeakageType,
)

_POST_OUTCOME_KEYWORDS: tuple[str, ...] = (
    "post_outcome",
    "post-outcome",
    "after outcome",
    "after_event",
    "after-event",
    "future",
    "target_derived",
    "settlement",
    "discharge",
    "refund",
    "churn_date",
    "outcome_date",
    "label_source",
)


def _exact_match_ratio(col: NormalizedColumn, dataset: NormalizedDataset) -> float | None:
    if dataset.target_values is None or dataset.target_missing_mask is None:
        return None
    both_valid = (~col.missing_mask) & (~dataset.target_missing_mask)
    n_valid = int(np.sum(both_valid))
    if n_valid < 3:
        return None
    matches = 0
    for f_val, t_val in zip(
        col.values[both_valid], dataset.target_values[both_valid], strict=True
    ):
        if canonical_cell_key(f_val, False) == canonical_cell_key(t_val, False):
            matches += 1
    return float(matches / n_valid)


def _is_sequential_identifier(col: NormalizedColumn) -> bool:
    if col.inferred_dtype != ColumnDType.NUMERICAL:
        return False
    valid_vals = col.values[~col.missing_mask]
    if len(valid_vals) < 10 or not np.issubdtype(valid_vals.dtype, np.number):
        return False
    vals = np.asarray(valid_vals, dtype=float)
    if not np.all(np.isfinite(vals)) or not np.all(np.equal(np.mod(vals, 1.0), 0.0)):
        return False
    diffs = np.diff(vals)
    is_monotonic = bool(np.all(diffs > 0) or np.all(diffs < 0))
    return is_monotonic and len(np.unique(vals)) == len(vals)


def _parse_timestamps_to_epoch(col: NormalizedColumn) -> npt.NDArray[np.float64] | None:
    """Parse datetime/ISO/numeric timestamp column into float epoch seconds."""
    valid_mask = ~col.missing_mask
    if int(np.sum(valid_mask)) == 0:
        return None

    epochs = np.full(len(col.values), np.nan, dtype=float)
    vals = col.values

    if np.issubdtype(vals.dtype, np.datetime64):
        for idx, val in enumerate(vals):
            if not col.missing_mask[idx]:
                dt64 = np.datetime64(val, "ns")
                epochs[idx] = float(dt64.astype("int64") / 1e9)
        return epochs

    if col.inferred_dtype == ColumnDType.NUMERICAL:
        for idx, val in enumerate(vals):
            if not col.missing_mask[idx]:
                epochs[idx] = float(val)
        return epochs

    for idx, val in enumerate(vals):
        if col.missing_mask[idx]:
            continue
        if isinstance(val, datetime) or (
            hasattr(val, "timestamp") and callable(val.timestamp)
        ):
            epochs[idx] = float(val.timestamp())
        elif isinstance(val, str):
            text = val.strip()
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            try:
                epochs[idx] = float(datetime.fromisoformat(text).timestamp())
            except ValueError:
                return None
        else:
            return None
    return epochs


def _subset_split_masks(
    dataset: NormalizedDataset,
    config: DataQualityConfig,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]] | None:
    if config.split_column is None:
        return None
    split_col = dataset.column_map.get(config.split_column)
    if split_col is None:
        raise LeakageAnalysisError(
            f"Configured split_column '{config.split_column}' not found in dataset."
        )
    train_mask = np.asarray(
        [
            (not bool(split_col.missing_mask[i]))
            and str(split_col.values[i]).strip() == config.train_split_value
            for i in range(dataset.row_count)
        ],
        dtype=bool,
    )
    test_mask = np.asarray(
        [
            (not bool(split_col.missing_mask[i]))
            and str(split_col.values[i]).strip() == config.test_split_value
            for i in range(dataset.row_count)
        ],
        dtype=bool,
    )
    return train_mask, test_mask


def detect_leakage(
    dataset: NormalizedDataset,
    feature_analysis: FeatureAnalysisReport,
    config: DataQualityConfig,
    *,
    test_dataset: NormalizedDataset | None = None,
) -> tuple[LeakageReport, list[Recommendation]]:
    """Run target, identifier, train/test, temporal, and metadata leakage checks."""
    findings: list[LeakageFinding] = []
    recommendations: list[Recommendation] = []
    checks_executed: list[str] = []
    checks_skipped: dict[str, str] = {}

    overlap_count: int | None = None
    overlap_pct: float | None = None
    temporal_violations: int | None = None

    # A. Target leakage
    if dataset.target_values is not None:
        checks_executed.append("target_leakage")
        flagged_target_cols: set[str] = set()

        for col in dataset.columns:
            match_ratio = _exact_match_ratio(col, dataset)
            if match_ratio is not None and match_ratio >= 0.99:
                flagged_target_cols.add(col.name)
                findings.append(
                    LeakageFinding(
                        leakage_type=LeakageType.TARGET_LEAKAGE,
                        severity=SeverityLevel.CRITICAL,
                        confirmed=False,
                        affected_columns=[col.name],
                        title=f"Suspicious near-identical feature-target match: '{col.name}'",
                        reason=(
                            f"Feature '{col.name}' matches target '{dataset.target_column}' on "
                            f"{match_ratio:.1%} of non-missing rows. Investigate for direct target "
                            "leakage (association alone does not prove causality)."
                        ),
                        evidence={"exact_match_ratio": match_ratio},
                        recommended_action=(
                            f"Audit whether '{col.name}' is derived from or recorded after the "
                            "target outcome."
                        ),
                    )
                )

        for assoc in feature_analysis.numerical_target_correlations:
            if (
                assoc.feature not in flagged_target_cols
                and assoc.score >= config.target_leakage_correlation_threshold
            ):
                flagged_target_cols.add(assoc.feature)
                findings.append(
                    LeakageFinding(
                        leakage_type=LeakageType.TARGET_LEAKAGE,
                        severity=SeverityLevel.HIGH,
                        confirmed=False,
                        affected_columns=[assoc.feature],
                        title=f"Suspiciously strong target correlation: '{assoc.feature}'",
                        reason=(
                            f"Feature '{assoc.feature}' has {assoc.method}={assoc.score:.4f} >= "
                            f"{config.target_leakage_correlation_threshold:.2f}. Strong "
                            "correlation is a suspicious pattern requiring domain review, "
                            "not proof of leakage."
                        ),
                        evidence={"method": assoc.method, "score": assoc.score},
                        recommended_action=(
                            f"Verify '{assoc.feature}' is legitimately known at prediction time."
                        ),
                    )
                )

        for assoc in feature_analysis.categorical_target_associations:
            if (
                assoc.feature not in flagged_target_cols
                and assoc.score >= config.target_leakage_association_threshold
            ):
                flagged_target_cols.add(assoc.feature)
                findings.append(
                    LeakageFinding(
                        leakage_type=LeakageType.TARGET_LEAKAGE,
                        severity=SeverityLevel.HIGH,
                        confirmed=False,
                        affected_columns=[assoc.feature],
                        title=(
                            "Suspiciously strong categorical target association: "
                            f"'{assoc.feature}'"
                        ),
                        reason=(
                            f"Feature '{assoc.feature}' has {assoc.method}={assoc.score:.4f} >= "
                            f"{config.target_leakage_association_threshold:.2f} with target."
                        ),
                        evidence={"method": assoc.method, "score": assoc.score},
                        recommended_action=(
                            f"Verify '{assoc.feature}' is not a post-outcome label proxy."
                        ),
                    )
                )
    else:
        checks_skipped["target_leakage"] = "No target column or target array supplied."

    # B. Identifier leakage
    if dataset.column_count > 0 and dataset.row_count > 0:
        checks_executed.append("identifier_leakage")
        seq_ids = [
            col.name for col in dataset.columns if _is_sequential_identifier(col)
        ]
        all_id_cols = list(
            dict.fromkeys([*feature_analysis.suspicious_identifiers, *seq_ids])
        )
        if all_id_cols:
            findings.append(
                LeakageFinding(
                    leakage_type=LeakageType.IDENTIFIER_LEAKAGE,
                    severity=SeverityLevel.HIGH if seq_ids else SeverityLevel.MEDIUM,
                    confirmed=False,
                    affected_columns=all_id_cols,
                    title="Potential identifier leakage detected",
                    reason=(
                        f"Columns {all_id_cols} behave like unique or sequential identifiers, "
                        "which can encode collection order or memorize entities."
                    ),
                    evidence={
                        "suspicious_identifiers": feature_analysis.suspicious_identifiers,
                        "sequential_identifiers": seq_ids,
                    },
                    recommended_action=(
                        "Exclude row/entity identifiers from model features unless explicitly "
                        "required as entity grouping keys for split stratification."
                    ),
                )
            )
    else:
        checks_skipped["identifier_leakage"] = "Dataset has no rows or feature columns."

    # C. Train/test row overlap leakage
    split_masks = _subset_split_masks(dataset, config)
    if test_dataset is not None or split_masks is not None:
        checks_executed.append("train_test_leakage")
        if test_dataset is not None:
            candidate_cols = (
                config.overlap_columns
                if config.overlap_columns is not None
                else [name for name in dataset.feature_names if name in test_dataset.column_map]
            )
            missing_train = [c for c in candidate_cols if c not in dataset.column_map]
            missing_test = [c for c in candidate_cols if c not in test_dataset.column_map]
            if missing_train or missing_test:
                raise LeakageAnalysisError(
                    "Overlap columns missing across train/test datasets.",
                    context={"missing_train": missing_train, "missing_test": missing_test},
                )
            if candidate_cols and dataset.row_count > 0 and test_dataset.row_count > 0:
                train_sigs = {
                    tuple(
                        canonical_cell_key(
                            dataset.column_map[c].values[r],
                            bool(dataset.column_map[c].missing_mask[r]),
                        )
                        for c in candidate_cols
                    )
                    for r in range(dataset.row_count)
                }
                overlap = 0
                for r in range(test_dataset.row_count):
                    sig = tuple(
                        canonical_cell_key(
                            test_dataset.column_map[c].values[r],
                            bool(test_dataset.column_map[c].missing_mask[r]),
                        )
                        for c in candidate_cols
                    )
                    if sig in train_sigs:
                        overlap += 1
                overlap_count = overlap
                overlap_pct = float(overlap / test_dataset.row_count)
        elif split_masks is not None:
            train_mask, test_mask = split_masks
            candidate_cols = (
                config.overlap_columns
                if config.overlap_columns is not None
                else [c for c in dataset.feature_names if c != config.split_column]
            )
            n_test = int(np.sum(test_mask))
            if candidate_cols and int(np.sum(train_mask)) > 0 and n_test > 0:
                train_sigs = {
                    tuple(
                        canonical_cell_key(
                            dataset.column_map[c].values[int(train_idx)],
                            bool(dataset.column_map[c].missing_mask[int(train_idx)]),
                        )
                        for c in candidate_cols
                    )
                    for train_idx in np.flatnonzero(train_mask)
                }
                overlap = 0
                for test_idx in np.flatnonzero(test_mask):
                    row_i = int(test_idx)
                    sig = tuple(
                        canonical_cell_key(
                            dataset.column_map[c].values[row_i],
                            bool(dataset.column_map[c].missing_mask[row_i]),
                        )
                        for c in candidate_cols
                    )
                    if sig in train_sigs:
                        overlap += 1
                overlap_count = overlap
                overlap_pct = float(overlap / n_test)

        if overlap_count is not None and overlap_count > 0:
            sev = (
                SeverityLevel.CRITICAL
                if (overlap_pct or 0.0) >= 0.05
                else SeverityLevel.HIGH
            )
            findings.append(
                LeakageFinding(
                    leakage_type=LeakageType.TRAIN_TEST_LEAKAGE,
                    severity=sev,
                    confirmed=True,
                    affected_columns=candidate_cols,
                    title="Confirmed train/test row overlap detected",
                    reason=(
                        f"{overlap_count} test row(s) ({(overlap_pct or 0.0):.2%}) match exact "
                        "training records across compared columns."
                    ),
                    evidence={
                        "overlap_count": overlap_count,
                        "overlap_pct": overlap_pct,
                        "compared_columns": candidate_cols,
                    },
                    recommended_action=(
                        "Deduplicate shared records and enforce group-aware or entity-aware "
                        "splitting before model evaluation."
                    ),
                )
            )
    else:
        checks_skipped["train_test_leakage"] = (
            "No comparison test dataset or split_column metadata supplied."
        )

    # D. Temporal leakage
    has_split_ref = test_dataset is not None or split_masks is not None
    if config.timestamp_column is not None and has_split_ref:
        ts_col_name = config.timestamp_column
        if ts_col_name not in dataset.column_map:
            raise LeakageAnalysisError(
                f"Configured timestamp_column '{ts_col_name}' not found in dataset."
            )
        train_ts = _parse_timestamps_to_epoch(dataset.column_map[ts_col_name])
        if train_ts is None:
            checks_skipped["temporal_leakage"] = (
                f"Could not parse timestamps in '{ts_col_name}'."
            )
        elif test_dataset is not None:
            if ts_col_name not in test_dataset.column_map:
                raise LeakageAnalysisError(
                    f"timestamp_column '{ts_col_name}' missing from test_dataset."
                )
            test_ts = _parse_timestamps_to_epoch(test_dataset.column_map[ts_col_name])
            if test_ts is None:
                checks_skipped["temporal_leakage"] = (
                    f"Could not parse timestamps in test_dataset['{ts_col_name}']."
                )
            else:
                checks_executed.append("temporal_leakage")
                valid_train = train_ts[np.isfinite(train_ts)]
                valid_test = test_ts[np.isfinite(test_ts)]
                if len(valid_train) > 0 and len(valid_test) > 0:
                    min_test = float(np.min(valid_test))
                    max_train = float(np.max(valid_train))
                    violations = int(np.sum(valid_train > min_test))
                    temporal_violations = violations
                    if violations > 0:
                        findings.append(
                            LeakageFinding(
                                leakage_type=LeakageType.TEMPORAL_LEAKAGE,
                                severity=SeverityLevel.CRITICAL,
                                confirmed=True,
                                affected_columns=[ts_col_name],
                                title="Confirmed temporal split leakage detected",
                                reason=(
                                    f"{violations} training observation(s) occur strictly after "
                                    "the earliest test observation."
                                ),
                                evidence={
                                    "violations_count": violations,
                                    "max_train_epoch": max_train,
                                    "min_test_epoch": min_test,
                                },
                                recommended_action=(
                                    "Enforce chronological time-based splits so all training "
                                    "timestamps precede validation/test timestamps."
                                ),
                            )
                        )
        elif split_masks is not None:
            checks_executed.append("temporal_leakage")
            train_mask, test_mask = split_masks
            valid_train = train_ts[train_mask & np.isfinite(train_ts)]
            valid_test = train_ts[test_mask & np.isfinite(train_ts)]
            if len(valid_train) > 0 and len(valid_test) > 0:
                min_test = float(np.min(valid_test))
                max_train = float(np.max(valid_train))
                violations = int(np.sum(valid_train > min_test))
                temporal_violations = violations
                if violations > 0:
                    findings.append(
                        LeakageFinding(
                            leakage_type=LeakageType.TEMPORAL_LEAKAGE,
                            severity=SeverityLevel.CRITICAL,
                            confirmed=True,
                            affected_columns=[ts_col_name],
                            title="Confirmed temporal split leakage detected",
                            reason=(
                                f"{violations} training observation(s) occur strictly after the "
                                "earliest test observation."
                            ),
                            evidence={
                                "violations_count": violations,
                                "max_train_epoch": max_train,
                                "min_test_epoch": min_test,
                            },
                            recommended_action=(
                                "Replace random splitting with chronological time-cutoff splits."
                            ),
                        )
                    )
    else:
        checks_skipped["temporal_leakage"] = (
            "Temporal leakage requires timestamp_column alongside split_column or test_dataset."
        )

    # E. Metadata-based leakage
    if config.feature_metadata:
        checks_executed.append("metadata_leakage")
        for col_name, spec in config.feature_metadata.items():
            if col_name not in dataset.column_map:
                continue
            if spec.is_post_outcome or spec.available_at_prediction_time is False:
                findings.append(
                    LeakageFinding(
                        leakage_type=LeakageType.METADATA_LEAKAGE,
                        severity=SeverityLevel.HIGH,
                        confirmed=True,
                        affected_columns=[col_name],
                        title=f"Post-outcome / unavailable prediction-time feature: '{col_name}'",
                        reason=(
                            f"Feature metadata indicates '{col_name}' is post-outcome or "
                            "unavailable at inference time."
                        ),
                        evidence={
                            "is_post_outcome": spec.is_post_outcome,
                            "available_at_prediction_time": spec.available_at_prediction_time,
                            "source_stage": spec.source_stage,
                        },
                        recommended_action=(
                            f"Remove '{col_name}' from production training features unless a "
                            "legitimate pre-prediction proxy exists."
                        ),
                    )
                )
            else:
                text = f"{spec.description} {spec.source_stage or ''}".lower()
                matched_kw = [kw for kw in _POST_OUTCOME_KEYWORDS if kw in text]
                if matched_kw:
                    findings.append(
                        LeakageFinding(
                            leakage_type=LeakageType.METADATA_LEAKAGE,
                            severity=SeverityLevel.MEDIUM,
                            confirmed=False,
                            affected_columns=[col_name],
                            title=f"Suspicious post-outcome metadata keywords on '{col_name}'",
                            reason=(
                                f"Feature metadata for '{col_name}' contains post-outcome "
                                f"indicators ({matched_kw}); verify prediction-time availability."
                            ),
                            evidence={"matched_keywords": matched_kw},
                            recommended_action=(
                                f"Confirm '{col_name}' is populated prior to target realization."
                            ),
                        )
                    )
    else:
        checks_skipped["metadata_leakage"] = "No feature_metadata descriptions supplied."

    for finding in findings:
        recommendations.append(
            Recommendation(
                title=finding.title,
                description=finding.reason,
                category=RecommendationCategory.DATA_QUALITY,
                severity=finding.severity,
                evidence=finding.evidence,
                suggested_action=finding.recommended_action,
                confidence=0.95 if finding.confirmed else 0.70,
            )
        )

    report = LeakageReport(
        findings=findings,
        train_test_overlap_count=overlap_count,
        train_test_overlap_pct=overlap_pct,
        temporal_violations_count=temporal_violations,
        checks_executed=checks_executed,
        checks_skipped=checks_skipped,
    )
    return report, recommendations


__all__ = ["detect_leakage"]
