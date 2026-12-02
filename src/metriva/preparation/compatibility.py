"""Pre-prediction model-dataset compatibility validator separating A/B/C causes."""

from __future__ import annotations

import re
from typing import Any

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.registry import get_default_registry
from metriva.data_quality.results import ColumnDType, DataQualityResult
from metriva.preparation.config import (
    ModelCompatibilityStatus,
    PreparationConfig,
    ProblemCategory,
)
from metriva.preparation.results import CompatibilityIssue, ModelCompatibilityReport

_SYNTHETIC_FEATURE_PATTERN = re.compile(r"^feature_\d+$")


def _extract_feature_columns(
    dq_result: DataQualityResult,
    config: PreparationConfig,
) -> list[str]:
    all_cols = [c.name for c in dq_result.profile.columns]
    excluded: set[str] = set(config.exclude_columns)
    target = config.target_column or dq_result.profile.potential_target_column
    if target and target in all_cols:
        excluded.add(target)
    return [c for c in all_cols if c not in excluded]


def _resolve_adapter(model: Any) -> BaseModelAdapter | None:
    if model is None:
        return None
    if isinstance(model, BaseModelAdapter):
        return model
    return get_default_registry().get_adapter(model, validate=True)


class ModelCompatibilityAnalyzer:
    """Inspect model contract and dataset profile before any prediction or audit."""

    @classmethod
    def analyze(
        cls,
        *,
        data_quality: DataQualityResult,
        config: PreparationConfig,
        model: Any = None,
        model_metadata: dict[str, Any] | None = None,
    ) -> ModelCompatibilityReport:
        """Analyze model expectations vs dataset profile and classify A/B/C issues."""
        candidate_features = _extract_feature_columns(data_quality, config)
        dq_issues: list[CompatibilityIssue] = []
        compat_issues: list[CompatibilityIssue] = []
        model_limitations: list[CompatibilityIssue] = []
        blocking_reasons: list[str] = []

        # Inspect model metadata from adapter or explicit pre-inspected metadata dict.
        meta: dict[str, Any] = dict(model_metadata or {})
        framework: str | None = str(meta.get("framework")) if meta.get("framework") else None
        model_class: str | None = (
            str(meta.get("estimator_class") or meta.get("module_class") or meta.get("model_class"))
            if (meta.get("estimator_class") or meta.get("module_class") or meta.get("model_class"))
            else None
        )
        expected_count: int | None = None
        expected_names: list[str] = []
        supports_proba: bool | None = meta.get("supports_predict_proba")

        adapter = _resolve_adapter(model)
        if adapter is not None:
            inspected = adapter.inspect_metadata()
            framework = inspected.framework.value
            extra = dict(inspected.metadata or {})
            meta.update(extra)
            model_class = str(
                extra.get("estimator_class") or extra.get("module_class") or inspected.model_name
            )
            if isinstance(extra.get("n_features_in"), int):
                expected_count = int(extra["n_features_in"])
            elif isinstance(extra.get("expected_input_features"), int):
                expected_count = int(extra["expected_input_features"])
            elif inspected.input_features:
                expected_count = len(inspected.input_features)

            raw_names = adapter.get_input_features()
            named_from_meta = extra.get("feature_names_in") or extra.get("expected_input_columns")
            if isinstance(named_from_meta, (list, tuple)) and named_from_meta:
                expected_names = [str(n) for n in named_from_meta]
            elif raw_names and not all(_SYNTHETIC_FEATURE_PATTERN.match(n) for n in raw_names):
                expected_names = [str(n) for n in raw_names]

            caps = adapter.get_capabilities()
            supports_proba = caps.predict_proba
        else:
            if isinstance(meta.get("n_features_in"), int):
                expected_count = int(meta["n_features_in"])
            elif isinstance(meta.get("expected_input_features"), int):
                expected_count = int(meta["expected_input_features"])
            raw_meta_names = meta.get("feature_names_in") or meta.get("expected_input_columns")
            if isinstance(raw_meta_names, (list, tuple)):
                expected_names = [str(n) for n in raw_meta_names]

        if expected_count is None and expected_names:
            expected_count = len(expected_names)

        is_pipeline = bool(meta.get("is_pipeline", False))
        has_internal_preprocessing = bool(meta.get("has_internal_preprocessing", False))
        has_internal_scaler = bool(
            meta.get("has_internal_scaler", False) or meta.get("has_scaler", False)
        )
        has_internal_encoder = bool(
            meta.get("has_internal_encoder", False) or meta.get("has_encoder", False)
        )
        has_internal_imputer = bool(
            meta.get("has_internal_imputer", False) or meta.get("has_imputer", False)
        )

        # --- B. MODEL COMPATIBILITY CHECKS ---
        if data_quality.profile.row_count == 0:
            blocking_reasons.append("Dataset contains zero rows.")
            compat_issues.append(
                CompatibilityIssue(
                    issue_id="empty_dataset",
                    category=ProblemCategory.MODEL_COMPATIBILITY,
                    severity="critical",
                    title="Dataset has no records",
                    explanation="Cannot evaluate or prepare a dataset with 0 rows.",
                    recommended_action="Provide a non-empty dataset file.",
                    repairable_by_data_prep=False,
                )
            )

        missing_required: list[str] = []
        unexpected_extra: list[str] = []
        order_mismatch = False

        if expected_names:
            missing_required = [name for name in expected_names if name not in candidate_features]
            unexpected_extra = [name for name in candidate_features if name not in expected_names]
            if missing_required:
                reason = (
                    f"Missing required model input feature(s): {missing_required}. "
                    "MetrivaAI will not fabricate missing features."
                )
                blocking_reasons.append(reason)
                compat_issues.append(
                    CompatibilityIssue(
                        issue_id="missing_required_features",
                        category=ProblemCategory.MODEL_COMPATIBILITY,
                        severity="critical",
                        title="Missing required model features",
                        explanation=reason,
                        recommended_action=(
                            "Provide a dataset containing all required model input columns "
                            f"({expected_names})."
                        ),
                        repairable_by_data_prep=False,
                        affected_columns=missing_required,
                        evidence={
                            "expected_features": expected_names,
                            "actual_features": candidate_features,
                        },
                    )
                )
            elif unexpected_extra:
                compat_issues.append(
                    CompatibilityIssue(
                        issue_id="unexpected_extra_columns",
                        category=ProblemCategory.MODEL_COMPATIBILITY,
                        severity="high",
                        title="Unexpected extra columns present alongside model inputs",
                        explanation=(
                            f"Dataset contains {len(unexpected_extra)} extra column(s) "
                            f"({unexpected_extra}) not expected by the model."
                        ),
                        recommended_action=(
                            "Verify whether extra columns are IDs/target/metadata and approve "
                            "excluding non-feature columns."
                        ),
                        repairable_by_data_prep=False,
                        requires_user_approval=True,
                        affected_columns=unexpected_extra,
                    )
                )
                if expected_count is not None and len(candidate_features) != expected_count:
                    blocking_reasons.append(
                        f"Expected {expected_count} features {expected_names}, got "
                        f"{len(candidate_features)} ({candidate_features})."
                    )
            elif candidate_features != expected_names:
                order_mismatch = True
                compat_issues.append(
                    CompatibilityIssue(
                        issue_id="feature_order_mismatch",
                        category=ProblemCategory.MODEL_COMPATIBILITY,
                        severity="medium",
                        title="Feature column order differs from model schema",
                        explanation=(
                            f"All expected columns exist, but ordering differs: dataset has "
                            f"{candidate_features}, model expects {expected_names}."
                        ),
                        recommended_action=(
                            "Reorder existing columns to match the model schema before prediction."
                        ),
                        repairable_by_data_prep=True,
                        affected_columns=expected_names,
                    )
                )
        elif expected_count is not None and len(candidate_features) != expected_count:
            reason = (
                f"Incompatible dataset: model expects {expected_count} input feature(s), "
                f"but dataset supplies {len(candidate_features)} feature column(s)."
            )
            blocking_reasons.append(reason)
            compat_issues.append(
                CompatibilityIssue(
                    issue_id="feature_count_mismatch",
                    category=ProblemCategory.MODEL_COMPATIBILITY,
                    severity="critical",
                    title="Feature count mismatch between model and dataset",
                    explanation=reason,
                    recommended_action=(
                        "Verify target/ID column selection or provide a dataset matching the "
                        f"{expected_count}-feature model schema."
                    ),
                    repairable_by_data_prep=False,
                    affected_columns=candidate_features,
                    evidence={
                        "expected_feature_count": expected_count,
                        "actual_feature_count": len(candidate_features),
                    },
                )
            )

        if has_internal_scaler or has_internal_encoder:
            stages: list[str] = []
            if has_internal_scaler:
                stages.append(f"scaler({', '.join(meta.get('scaler_steps', [])) or 'internal'})")
            if has_internal_encoder:
                stages.append(f"encoder({', '.join(meta.get('encoder_steps', [])) or 'internal'})")
            compat_issues.append(
                CompatibilityIssue(
                    issue_id="internal_pipeline_preprocessing_detected",
                    category=ProblemCategory.MODEL_COMPATIBILITY,
                    severity="info",
                    title="Model contains internal preprocessing pipeline",
                    explanation=(
                        f"Detected internal pipeline stages ({'; '.join(stages)}). "
                        "External scaling or encoding would double-transform inputs and is blocked."
                    ),
                    recommended_action=(
                        "Clean missing/invalid tokens only; leave external scaling off."
                    ),
                    repairable_by_data_prep=False,
                )
            )

        # --- A. DATA QUALITY ISSUES ---
        profile = data_quality.profile
        missing_report = data_quality.missing_values
        if missing_report.total_missing_cells > 0:
            needs_external_impute = not has_internal_imputer
            sev = "high" if needs_external_impute else "low"
            dq_issues.append(
                CompatibilityIssue(
                    issue_id="missing_values_detected",
                    category=ProblemCategory.DATA_QUALITY,
                    severity=sev,
                    title="Missing values present in dataset",
                    explanation=(
                        f"Found {missing_report.total_missing_cells} missing cell(s) across "
                        f"{missing_report.rows_with_missing_count} row(s)."
                    ),
                    recommended_action=(
                        "Apply split-safe imputation (median/mode) fitted on the training split."
                        if needs_external_impute
                        else "Model has an internal imputer, but token cleanup is still advised."
                    ),
                    repairable_by_data_prep=True,
                    affected_columns=[
                        c.column for c in missing_report.columns if c.total_missing_count > 0
                    ],
                )
            )

        if profile.infinite_value_count > 0:
            dq_issues.append(
                CompatibilityIssue(
                    issue_id="infinite_values_detected",
                    category=ProblemCategory.DATA_QUALITY,
                    severity="high",
                    title="Infinite (+/-inf) numeric values detected",
                    explanation=(
                        f"Detected {profile.infinite_value_count} infinite value(s), which break "
                        "distance, linear, and neural computations."
                    ),
                    recommended_action="Replace +/-inf with NaN and apply split-safe imputation.",
                    repairable_by_data_prep=True,
                    affected_columns=[
                        c.name for c in profile.columns if c.infinite_value_count > 0
                    ],
                )
            )

        if profile.invalid_numeric_count > 0:
            dq_issues.append(
                CompatibilityIssue(
                    issue_id="invalid_numeric_tokens",
                    category=ProblemCategory.DATA_QUALITY,
                    severity="high",
                    title="Corrupted numeric or sentinel tokens detected",
                    explanation=(
                        f"Detected {profile.invalid_numeric_count} non-numeric sentinel/corrupted "
                        "token(s) in columns containing numeric values."
                    ),
                    recommended_action=("Coerce corrupted tokens to NaN and run numeric coercion."),
                    repairable_by_data_prep=True,
                    affected_columns=[
                        c.name for c in profile.columns if c.invalid_numeric_count > 0
                    ],
                )
            )

        cat_feature_cols = [
            c.name
            for c in profile.columns
            if c.name in candidate_features
            and c.inferred_dtype in (ColumnDType.CATEGORICAL, ColumnDType.TEXT)
        ]
        if (
            cat_feature_cols
            and not has_internal_encoder
            and framework
            in {
                "scikit_learn",
                "pytorch",
                "onnx",
                "tensorflow",
                None,
            }
        ):
            dq_issues.append(
                CompatibilityIssue(
                    issue_id="unencoded_categorical_features",
                    category=ProblemCategory.DATA_QUALITY,
                    severity="high" if model is not None else "medium",
                    title="Unencoded categorical features require encoding or pipeline support",
                    explanation=(
                        f"Feature column(s) {cat_feature_cols} are categorical/text while no "
                        "internal encoder was found in the model."
                    ),
                    recommended_action=(
                        "Review and approve categorical encoding (OneHot/Ordinal fitted on train "
                        "split) unless the model handles raw categories natively."
                    ),
                    repairable_by_data_prep=True,
                    requires_user_approval=True,
                    affected_columns=cat_feature_cols,
                )
            )

        if data_quality.duplicates.conflicting_label_duplicate_count > 0:
            dq_issues.append(
                CompatibilityIssue(
                    issue_id="conflicting_label_duplicates",
                    category=ProblemCategory.DATA_QUALITY,
                    severity="high",
                    title="Conflicting labels on identical feature rows",
                    explanation=(
                        f"{data_quality.duplicates.conflicting_label_duplicate_count} row(s) share "
                        "identical feature values with contradictory labels. Automatic deletion is "
                        "blocked for safety."
                    ),
                    recommended_action=(
                        "Inspect labels manually; do not silently deduplicate contradictions."
                    ),
                    repairable_by_data_prep=False,
                    requires_user_approval=True,
                )
            )
        elif data_quality.duplicates.duplicate_row_count > 0:
            dq_issues.append(
                CompatibilityIssue(
                    issue_id="exact_duplicate_rows",
                    category=ProblemCategory.DATA_QUALITY,
                    severity="medium",
                    title="Exact duplicate rows detected",
                    explanation=(
                        f"Found {data_quality.duplicates.duplicate_row_count} "
                        "exact duplicate row(s)."
                    ),
                    recommended_action="Approve deduplication if repeated samples are unintended.",
                    repairable_by_data_prep=True,
                    requires_user_approval=True,
                )
            )

        if profile.potential_leakage_columns:
            dq_issues.append(
                CompatibilityIssue(
                    issue_id="potential_leakage_columns",
                    category=ProblemCategory.DATA_QUALITY,
                    severity="high",
                    title="Potential target leakage or post-event columns detected",
                    explanation=(
                        f"Column(s) {profile.potential_leakage_columns} match leakage cues."
                    ),
                    recommended_action=(
                        "Review and approve excluding leakage columns prior to audit."
                    ),
                    repairable_by_data_prep=True,
                    requires_user_approval=True,
                    affected_columns=profile.potential_leakage_columns,
                )
            )

        # --- C. MODEL LIMITATIONS ---
        if supports_proba is False:
            model_limitations.append(
                CompatibilityIssue(
                    issue_id="no_predict_proba",
                    category=ProblemCategory.MODEL_LIMITATION,
                    severity="info",
                    title="Model does not expose predict_proba() confidence scores",
                    explanation=(
                        "This model outputs hard predictions only. Calibration ECE/Brier/ROC-AUC "
                        "cannot be derived by changing the dataset."
                    ),
                    recommended_action=(
                        "Proceed with label-based metrics or choose a probability-capable model."
                    ),
                    repairable_by_data_prep=False,
                )
            )

        if blocking_reasons:
            status = ModelCompatibilityStatus.INCOMPATIBLE
            ready_for_audit = False
            summary = blocking_reasons[0]
        elif (
            (
                missing_report.total_missing_cells > 0
                and not has_internal_imputer
                and model is not None
            )
            or profile.infinite_value_count > 0
            or profile.invalid_numeric_count > 0
            or (bool(cat_feature_cols) and not has_internal_encoder and model is not None)
            or order_mismatch
        ):
            status = ModelCompatibilityStatus.REQUIRES_PREPROCESSING
            ready_for_audit = False
            summary = (
                "Model schema matches dataset dimensions, but safe data preparation is required "
                "before running predictions."
            )
        else:
            status = ModelCompatibilityStatus.COMPATIBLE
            ready_for_audit = True
            summary = "Dataset schema and model input expectations are compatible."

        return ModelCompatibilityReport(
            status=status,
            ready_for_audit=ready_for_audit,
            model_framework=framework,
            model_class=model_class,
            is_pipeline=is_pipeline,
            has_internal_preprocessing=has_internal_preprocessing,
            has_internal_scaler=has_internal_scaler,
            has_internal_encoder=has_internal_encoder,
            has_internal_imputer=has_internal_imputer,
            expected_feature_count=expected_count,
            actual_feature_count=len(candidate_features),
            expected_feature_names=expected_names,
            actual_feature_names=candidate_features,
            missing_required_features=missing_required,
            unexpected_extra_features=unexpected_extra,
            order_mismatch=order_mismatch,
            blocking_reasons=blocking_reasons,
            data_quality_issues=dq_issues,
            model_compatibility_issues=compat_issues,
            model_limitations=model_limitations,
            summary=summary,
        )


__all__ = ["ModelCompatibilityAnalyzer"]
