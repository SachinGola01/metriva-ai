"""Safety-tiered recommendation planner for intelligent data preparation."""

from __future__ import annotations

from metriva.data_quality.results import ColumnDType, DataQualityResult
from metriva.preparation.config import (
    EncodingStrategy,
    ImbalanceStrategy,
    MissingCategoricalStrategy,
    MissingNumericStrategy,
    OutlierStrategy,
    PreparationConfig,
    ProblemCategory,
    ScalingStrategy,
    TransformationSafety,
)
from metriva.preparation.results import (
    ModelCompatibilityReport,
    PreparationPlan,
    PreparationStepSpec,
)


class PreparationPlanner:
    """Inspect DataQualityResult + ModelCompatibilityReport and propose gated steps."""

    @classmethod
    def build_plan(
        cls,
        *,
        data_quality: DataQualityResult,
        config: PreparationConfig,
        compatibility: ModelCompatibilityReport | None = None,
    ) -> PreparationPlan:
        """Build a PreparationPlan separating SAFE, APPROVAL_REQUIRED, and UNSAFE steps."""
        profile = data_quality.profile
        missing = data_quality.missing_values
        duplicates = data_quality.duplicates
        outliers = data_quality.outliers
        imbalance = data_quality.class_imbalance

        domain = config.domain.lower().strip() or "tabular"
        detected_target = config.target_column or profile.potential_target_column
        datetime_cols = [
            c.name for c in profile.columns if c.inferred_dtype == ColumnDType.DATETIME
        ]
        detected_time = config.time_column or (datetime_cols[0] if datetime_cols else None)
        expected_features = set(compatibility.expected_feature_names) if compatibility else set()

        has_internal_scaler = bool(compatibility and compatibility.has_internal_scaler)
        has_internal_encoder = bool(compatibility and compatibility.has_internal_encoder)
        has_internal_imputer = bool(compatibility and compatibility.has_internal_imputer)

        steps: list[PreparationStepSpec] = []
        warnings: list[str] = []
        leakage_guards = [
            (
                "Fitted transformers (imputers, scalers, encoders) fit strictly on train split "
                "and transform evaluation split."
            ),
            "Original dataset files and DataFrames are never overwritten.",
        ]

        string_cols = [
            c.name
            for c in profile.columns
            if c.inferred_dtype in (ColumnDType.CATEGORICAL, ColumnDType.TEXT)
        ]

        # 1. SAFE: Whitespace trimming & sentinel token normalization
        if string_cols and (config.trim_whitespace or config.normalize_missing_tokens):
            steps.append(
                PreparationStepSpec(
                    step_id="clean_string_tokens",
                    operation="clean_string_tokens",
                    title="Trim whitespace & standardize missing tokens",
                    description=(
                        "Strip stray whitespace and normalize N/A, null, ?, - into proper NaN/None."
                    ),
                    reason=(
                        "Prevents identical categories or missing markers from splitting "
                        "into noisy strings."
                    ),
                    safety=TransformationSafety.SAFE,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=string_cols,
                    default_enabled_in_assisted=True,
                )
            )

        # 2. SAFE: Replace +inf / -inf with NaN
        inf_cols = [c.name for c in profile.columns if c.infinite_value_count > 0]
        if inf_cols and config.convert_inf_to_nan:
            steps.append(
                PreparationStepSpec(
                    step_id="convert_infinite_to_nan",
                    operation="convert_infinite_to_nan",
                    title="Convert infinite (+inf/-inf) values to NaN",
                    description=(
                        f"Replace non-finite values in {inf_cols} with NaN prior to imputation."
                    ),
                    reason=(
                        "Infinite values cause sklearn/PyTorch inference errors and "
                        "distorted statistics."
                    ),
                    safety=TransformationSafety.SAFE,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=inf_cols,
                    default_enabled_in_assisted=True,
                )
            )

        # 3. SAFE: Coerce numeric-like strings and boolean text values
        invalid_num_cols = [
            c.name
            for c in profile.columns
            if c.invalid_numeric_count > 0 and c.name != detected_target
        ]
        excluded_target = {detected_target} if detected_target else set()
        target_coerce = sorted((set(invalid_num_cols) | set(string_cols)) - excluded_target)
        if target_coerce and (config.coerce_numeric_strings or config.coerce_boolean_strings):
            steps.append(
                PreparationStepSpec(
                    step_id="coerce_types",
                    operation="coerce_types",
                    title="Safely coerce corrupted numeric & boolean strings",
                    description=(
                        "Parse clean numeric/boolean strings and coerce corrupted tokens to NaN."
                    ),
                    reason=(
                        "Fixes mixed object columns from dirty CSV entries without losing numbers."
                    ),
                    safety=TransformationSafety.SAFE,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=target_coerce,
                    default_enabled_in_assisted=True,
                )
            )

        # 4. SAFE (domain-aware): Time-series timestamp sorting
        if detected_time and (domain == "time_series" or config.sort_by_time):
            leakage_guards.append(
                "Time-series data preserves chronological order and forbids random splitting."
            )
            steps.append(
                PreparationStepSpec(
                    step_id="sort_by_timestamp",
                    operation="sort_by_timestamp",
                    title=f"Sort records chronologically by '{detected_time}'",
                    description=(
                        "Parse timestamps and order rows chronologically without shuffling splits."
                    ),
                    reason=(
                        "Unsorted timestamps break lag/window continuity and leak future records."
                    ),
                    safety=TransformationSafety.SAFE,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=[detected_time],
                    default_enabled_in_assisted=True,
                )
            )

        # 5. SAFE or APPROVAL_REQUIRED: Missing values
        num_missing_cols = [
            c.name
            for c in profile.columns
            if (
                c.inferred_dtype == ColumnDType.NUMERICAL
                or (config.coerce_numeric_strings and c.invalid_numeric_count > 0)
            )
            and (c.missing_count > 0 or c.infinite_value_count > 0 or c.invalid_numeric_count > 0)
            and c.name != detected_target
        ]
        cat_missing_cols = [
            c.name
            for c in profile.columns
            if c.inferred_dtype in (ColumnDType.CATEGORICAL, ColumnDType.BOOLEAN, ColumnDType.TEXT)
            and c.name not in num_missing_cols
            and c.missing_count > 0
            and c.name != detected_target
        ]
        if num_missing_cols:
            num_is_drop = config.numeric_missing_strategy == MissingNumericStrategy.DROP_ROWS
            steps.append(
                PreparationStepSpec(
                    step_id="impute_numeric_missing",
                    operation="impute_numeric_missing",
                    title=(
                        "Drop rows with missing numeric values"
                        if num_is_drop
                        else (
                            "Impute missing numeric values "
                            f"({config.numeric_missing_strategy.value})"
                        )
                    ),
                    description=(
                        "Fit numeric statistics on train split and fill missing cells cleanly."
                    ),
                    reason=(
                        "Most ML estimators reject NaN inputs."
                        if not has_internal_imputer
                        else "Ensures clean numeric stats while preserving rows."
                    ),
                    safety=(
                        TransformationSafety.APPROVAL_REQUIRED
                        if num_is_drop
                        else TransformationSafety.SAFE
                    ),
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=num_missing_cols,
                    parameters={
                        "strategy": config.numeric_missing_strategy.value,
                        "add_indicators": config.add_missing_indicators,
                    },
                    default_enabled_in_assisted=not num_is_drop,
                    requires_approval=num_is_drop,
                    side_effect_warning=(
                        "Dropping rows reduces evaluation sample size." if num_is_drop else None
                    ),
                )
            )
        if cat_missing_cols:
            cat_is_drop = (
                config.categorical_missing_strategy == MissingCategoricalStrategy.DROP_ROWS
            )
            steps.append(
                PreparationStepSpec(
                    step_id="impute_categorical_missing",
                    operation="impute_categorical_missing",
                    title=(
                        "Drop rows with missing categories"
                        if cat_is_drop
                        else (
                            "Fill missing categories "
                            f"({config.categorical_missing_strategy.value})"
                        )
                    ),
                    description=(
                        "Fill missing categorical cells using train statistics or '__missing__'."
                    ),
                    reason="Prevents NaN propagation into encoders or NLP/tabular pipelines.",
                    safety=(
                        TransformationSafety.APPROVAL_REQUIRED
                        if cat_is_drop
                        else TransformationSafety.SAFE
                    ),
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=cat_missing_cols,
                    parameters={"strategy": config.categorical_missing_strategy.value},
                    default_enabled_in_assisted=not cat_is_drop,
                    requires_approval=cat_is_drop,
                )
            )

        # 6. SAFE: Column alignment when order differs (never drops/fabricates)
        if (
            compatibility
            and compatibility.order_mismatch
            and not compatibility.missing_required_features
        ):
            steps.append(
                PreparationStepSpec(
                    step_id="align_feature_order",
                    operation="align_feature_order",
                    title="Align feature column order to match model schema",
                    description=(
                        "Reorder existing columns to match expected model schema without "
                        "inventing or dropping features."
                    ),
                    reason="Model expects columns in a specific positional order.",
                    safety=TransformationSafety.SAFE,
                    category=ProblemCategory.MODEL_COMPATIBILITY,
                    target_columns=list(compatibility.expected_feature_names),
                    default_enabled_in_assisted=True,
                )
            )

        # 7. APPROVAL REQUIRED (or BLOCKED): Duplicate removal
        if duplicates.conflicting_label_duplicate_count > 0:
            warnings.append(
                f"{duplicates.conflicting_label_duplicate_count} rows have identical features "
                "with conflicting labels; automatic deduplication is blocked."
            )
            steps.append(
                PreparationStepSpec(
                    step_id="drop_exact_duplicates",
                    operation="drop_exact_duplicates",
                    title="Exact deduplication (Blocked due to conflicting labels)",
                    description=(
                        "Identical features with differing labels require manual review first."
                    ),
                    reason="Deleting conflicting-label rows alters ground truth silently.",
                    safety=TransformationSafety.UNSAFE,
                    category=ProblemCategory.DATA_QUALITY,
                    default_enabled_in_assisted=False,
                    requires_approval=True,
                    side_effect_warning=(
                        "Blocked: conflicting labels detected on repeated features."
                    ),
                )
            )
        elif duplicates.duplicate_row_count > 0:
            steps.append(
                PreparationStepSpec(
                    step_id="drop_exact_duplicates",
                    operation="drop_exact_duplicates",
                    title=f"Remove {duplicates.duplicate_row_count} exact duplicate row(s)",
                    description=(
                        "Deduplicate byte-for-byte repeated rows while keeping first occurrence."
                    ),
                    reason=(
                        "Exact duplicates inflate metrics artificially and leak across CV folds."
                    ),
                    safety=TransformationSafety.APPROVAL_REQUIRED,
                    category=ProblemCategory.DATA_QUALITY,
                    default_enabled_in_assisted=False,
                    requires_approval=True,
                    side_effect_warning=(
                        "Reduces total sample count; confirm duplicates are unintentional."
                    ),
                )
            )

        # 8. APPROVAL REQUIRED: Drop constant / high-missing / ID / leakage cols
        deletable_constant = [
            col
            for col in profile.constant_columns
            if col != detected_target and col not in expected_features
        ]
        if deletable_constant:
            steps.append(
                PreparationStepSpec(
                    step_id="drop_constant_columns",
                    operation="drop_constant_columns",
                    title=f"Drop constant column(s): {', '.join(deletable_constant)}",
                    description="Remove features carrying only a single unique value.",
                    reason="Zero-variance columns provide no predictive signal.",
                    safety=TransformationSafety.APPROVAL_REQUIRED,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=deletable_constant,
                    default_enabled_in_assisted=False,
                    requires_approval=True,
                    side_effect_warning=(
                        "Changes dimensionality; verify model does not expect these columns."
                    ),
                )
            )

        high_miss_cols = [
            c.column
            for c in missing.columns
            if c.missing_pct >= config.high_missing_threshold
            and c.column != detected_target
            and c.column not in expected_features
        ]
        if high_miss_cols:
            steps.append(
                PreparationStepSpec(
                    step_id="drop_high_missing_columns",
                    operation="drop_high_missing_columns",
                    title=(
                        f"Drop high-missingness column(s) (>= {config.high_missing_threshold:.0%})"
                    ),
                    description=f"Remove sparse column(s): {', '.join(high_miss_cols)}.",
                    reason="Severe missingness degrades imputation reliability.",
                    safety=TransformationSafety.APPROVAL_REQUIRED,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=high_miss_cols,
                    default_enabled_in_assisted=False,
                    requires_approval=True,
                    side_effect_warning="Dropping columns reduces input feature count.",
                )
            )

        id_candidates = [
            col
            for col in sorted(set(profile.potential_id_columns) | set(config.id_columns))
            if col != detected_target and col not in expected_features
        ]
        if id_candidates:
            steps.append(
                PreparationStepSpec(
                    step_id="drop_id_columns",
                    operation="drop_id_columns",
                    title=f"Exclude identifier column(s): {', '.join(id_candidates)}",
                    description="Exclude synthetic IDs before model prediction.",
                    reason="Identifier columns leak spurious signal or mismatch model features.",
                    safety=TransformationSafety.APPROVAL_REQUIRED,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=id_candidates,
                    default_enabled_in_assisted=False,
                    requires_approval=True,
                )
            )

        leakage_candidates = [
            col
            for col in sorted(
                set(profile.potential_leakage_columns) | set(config.drop_leakage_columns)
            )
            if col != detected_target and col not in expected_features
        ]
        if leakage_candidates:
            steps.append(
                PreparationStepSpec(
                    step_id="drop_leakage_columns",
                    operation="drop_leakage_columns",
                    title=f"Exclude potential leakage column(s): {', '.join(leakage_candidates)}",
                    description="Exclude columns flagged for target or post-event leakage.",
                    reason=(
                        "Target/future leakage creates unrealistically inflated offline metrics."
                    ),
                    safety=TransformationSafety.APPROVAL_REQUIRED,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=leakage_candidates,
                    default_enabled_in_assisted=False,
                    requires_approval=True,
                    side_effect_warning=(
                        "Verify column represents post-outcome leakage before dropping."
                    ),
                )
            )

        # 9. APPROVAL REQUIRED: Outliers
        outlier_cols = list(outliers.affected_columns)
        if outlier_cols or config.outlier_strategy != OutlierStrategy.NONE:
            out_strategy = (
                config.outlier_strategy
                if config.outlier_strategy != OutlierStrategy.NONE
                else OutlierStrategy.WINSORIZE
            )
            steps.append(
                PreparationStepSpec(
                    step_id="handle_outliers",
                    operation="handle_outliers",
                    title=f"Mitigate outliers ({out_strategy.value}) on numeric columns",
                    description=(
                        f"Detected outliers in {outlier_cols or ['numeric features']}; "
                        f"apply {out_strategy.value}."
                    ),
                    reason=(
                        "Extreme anomalies skew scaling, linear weights, and MAE/RMSE sensitivity."
                    ),
                    safety=TransformationSafety.APPROVAL_REQUIRED,
                    category=ProblemCategory.DATA_QUALITY,
                    target_columns=outlier_cols,
                    parameters={
                        "strategy": out_strategy.value,
                        "threshold": config.outlier_threshold,
                    },
                    default_enabled_in_assisted=False,
                    requires_approval=True,
                    side_effect_warning=(
                        "Modifies extreme feature magnitudes or removes anomalous rows."
                    ),
                )
            )

        # 10. APPROVAL REQUIRED or BLOCKED (UNSAFE double preprocessing): Scaling & Encoding
        numeric_cols = [
            c.name
            for c in profile.columns
            if c.inferred_dtype == ColumnDType.NUMERICAL and c.name != detected_target
        ]
        if (
            numeric_cols
            and domain in {"tabular", "time_series"}
            and (config.scaling_strategy != ScalingStrategy.NONE or has_internal_scaler)
        ):
            if has_internal_scaler:
                steps.append(
                    PreparationStepSpec(
                        step_id="scale_numeric_features",
                        operation="scale_numeric_features",
                        title="External scaling (Blocked: internal Pipeline scaler exists)",
                        description="Model already contains an internal scikit-learn scaler.",
                        reason="Prevent double scaling which corrupts learned feature thresholds.",
                        safety=TransformationSafety.UNSAFE,
                        category=ProblemCategory.MODEL_COMPATIBILITY,
                        target_columns=numeric_cols,
                        default_enabled_in_assisted=False,
                        requires_approval=True,
                        side_effect_warning="Blocked automatically to avoid double scaling.",
                    )
                )
            else:
                chosen_scale = (
                    config.scaling_strategy
                    if config.scaling_strategy != ScalingStrategy.NONE
                    else ScalingStrategy.STANDARD
                )
                steps.append(
                    PreparationStepSpec(
                        step_id="scale_numeric_features",
                        operation="scale_numeric_features",
                        title=f"Scale numeric features ({chosen_scale.value}) on train split",
                        description=(
                            "Fit scaler strictly on training split and apply to evaluation split."
                        ),
                        reason=("Normalizes feature magnitudes without leaking test distribution."),
                        safety=TransformationSafety.APPROVAL_REQUIRED,
                        category=ProblemCategory.MODEL_COMPATIBILITY,
                        target_columns=numeric_cols,
                        parameters={"strategy": chosen_scale.value},
                        default_enabled_in_assisted=False,
                        requires_approval=True,
                    )
                )

        categorical_cols = [
            c.name
            for c in profile.columns
            if c.inferred_dtype == ColumnDType.CATEGORICAL and c.name != detected_target
        ]
        if categorical_cols and domain in {"tabular", "time_series"}:
            if has_internal_encoder:
                steps.append(
                    PreparationStepSpec(
                        step_id="encode_categorical_features",
                        operation="encode_categorical_features",
                        title="External encoding (Blocked: internal Pipeline encoder exists)",
                        description="Model already embeds an internal categorical encoder.",
                        reason="Prevent double encoding and schema break.",
                        safety=TransformationSafety.UNSAFE,
                        category=ProblemCategory.MODEL_COMPATIBILITY,
                        target_columns=categorical_cols,
                        default_enabled_in_assisted=False,
                        requires_approval=True,
                        side_effect_warning="Blocked automatically to avoid double encoding.",
                    )
                )
            else:
                chosen_enc = (
                    config.encoding_strategy
                    if config.encoding_strategy != EncodingStrategy.NONE
                    else EncodingStrategy.ONEHOT
                )
                steps.append(
                    PreparationStepSpec(
                        step_id="encode_categorical_features",
                        operation="encode_categorical_features",
                        title=f"Encode categorical features ({chosen_enc.value}, unknown-safe)",
                        description=(
                            "Fit encoder on train split with handle_unknown='ignore' mapping."
                        ),
                        reason="Converts string categories safely without unseen-category crashes.",
                        safety=TransformationSafety.APPROVAL_REQUIRED,
                        category=ProblemCategory.DATA_QUALITY,
                        target_columns=categorical_cols,
                        parameters={"strategy": chosen_enc.value},
                        default_enabled_in_assisted=False,
                        requires_approval=True,
                        side_effect_warning=(
                            "Changes encoded columns; verify against model input contract."
                        ),
                    )
                )

        # 11. Class imbalance handling (train-split restricted for resampling)
        has_imbalance = bool(
            imbalance
            and imbalance.applicable
            and (
                imbalance.severity is not None
                or (imbalance.minority_pct is not None and imbalance.minority_pct < 0.35)
            )
        )
        if has_imbalance:
            if config.imbalance_strategy in {
                ImbalanceStrategy.RANDOM_OVERSAMPLE,
                ImbalanceStrategy.RANDOM_UNDERSAMPLE,
                ImbalanceStrategy.SMOTE,
            }:
                steps.append(
                    PreparationStepSpec(
                        step_id="rebalance_train_classes",
                        operation="rebalance_train_classes",
                        title=f"Rebalance training split only ({config.imbalance_strategy.value})",
                        description=(
                            "Resample classes ONLY in training split; eval/test stays untouched."
                        ),
                        reason=(
                            "Severe imbalance biases predictions while eval split must remain real."
                        ),
                        safety=TransformationSafety.APPROVAL_REQUIRED,
                        category=ProblemCategory.DATA_QUALITY,
                        target_columns=[detected_target] if detected_target else [],
                        parameters={"strategy": config.imbalance_strategy.value},
                        default_enabled_in_assisted=False,
                        requires_approval=True,
                        blocked_in_eval_split=True,
                        side_effect_warning=(
                            "Applied strictly on train split; never applied to eval/test."
                        ),
                    )
                )
            else:
                minority_ratio = imbalance.minority_pct or 0.0
                steps.append(
                    PreparationStepSpec(
                        step_id="compute_class_weight_hint",
                        operation="compute_class_weight_hint",
                        title="Compute balanced class-weight guidance",
                        description=(
                            f"Minority ratio {minority_ratio:.1%}; generate class-weight guidance."
                        ),
                        reason="Avoids synthetic sample distortion on evaluation distributions.",
                        safety=TransformationSafety.SAFE,
                        category=ProblemCategory.DATA_QUALITY,
                        target_columns=[detected_target] if detected_target else [],
                        default_enabled_in_assisted=True,
                    )
                )

        if domain == "nlp":
            warnings.append("NLP mode enabled: numeric scaling will not distort free-text columns.")
        elif domain == "vision":
            warnings.append(
                "Vision mode enabled: verify channel order (NCHW vs NHWC) and intensity scaling."
            )

        safe_ids = [s.step_id for s in steps if s.safety == TransformationSafety.SAFE]
        approval_ids = [
            s.step_id for s in steps if s.safety == TransformationSafety.APPROVAL_REQUIRED
        ]
        blocked_ids = [s.step_id for s in steps if s.safety == TransformationSafety.UNSAFE]

        return PreparationPlan(
            mode=config.mode,
            domain=domain,
            detected_target_column=detected_target,
            detected_time_column=detected_time,
            steps=steps,
            safe_step_ids=safe_ids,
            approval_required_step_ids=approval_ids,
            blocked_step_ids=blocked_ids,
            warnings=warnings,
            leakage_guards=leakage_guards,
        )


__all__ = ["PreparationPlanner"]
