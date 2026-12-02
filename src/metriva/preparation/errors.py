"""Intelligent error translator turning raw exceptions into actionable diagnostics."""

from __future__ import annotations

import re
from typing import Any

from metriva.preparation.config import ProblemCategory
from metriva.preparation.results import ActionableErrorDetail

_FEATURE_MISMATCH_PATTERNS = (
    re.compile(
        r"X has (?P<actual>\d+) features, but (?P<est>.+?) is expecting (?P<expected>\d+) features",
        re.IGNORECASE,
    ),
    re.compile(
        r"Feature shape mismatch,\s*expected:\s*(?P<expected>\d+),\s*got\s*(?P<actual>\d+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"Expected (?P<expected>\d+) features.*?got (?P<actual>\d+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"shapes .*? not aligned: .*?\(dim \d+\) != (?P<expected>\d+)",
        re.IGNORECASE,
    ),
)

_MATMUL_MISMATCH_PATTERN = re.compile(
    r"mat1 and mat2 shapes cannot be multiplied \((\d+)x(\d+) and (\d+)x(\d+)\)",
    re.IGNORECASE,
)

_MISSING_MODULE_PATTERN = re.compile(r"No module named ['\"](?P<pkg>[^'\"]+)['\"]")

_INSTALL_HINTS: dict[str, str] = {
    "torch": "pip install metriva-ai[pytorch]",
    "xgboost": "pip install metriva-ai[xgboost]",
    "lightgbm": "pip install metriva-ai[lightgbm]",
    "tensorflow": "pip install metriva-ai[tensorflow]",
    "onnxruntime": "pip install metriva-ai[onnx]",
    "pandas": "pip install pandas",
    "pyarrow": "pip install pyarrow",
    "imblearn": "pip install imbalanced-learn",
    "PIL": "pip install pillow",
}


class ErrorRecoveryTranslator:
    """Translates raw ML, adapter, and dataset errors into structured recovery guidance."""

    @classmethod
    def translate(
        cls,
        error: Exception | str,
        *,
        context: dict[str, Any] | None = None,
    ) -> ActionableErrorDetail:
        """Convert an exception or message string into an ActionableErrorDetail."""
        message = str(error)
        ctx = dict(context or {})

        for pattern in _FEATURE_MISMATCH_PATTERNS:
            match = pattern.search(message)
            if match:
                actual = int(match.group("actual")) if "actual" in match.groupdict() else None
                expected = int(match.group("expected")) if "expected" in match.groupdict() else None
                est = match.groupdict().get("est", "the model")
                return ActionableErrorDetail(
                    error_code="FEATURE_COUNT_MISMATCH",
                    problem_category=ProblemCategory.MODEL_COMPATIBILITY,
                    what_happened=(
                        f"Incompatible dataset: model ({est}) expects {expected} input feature(s), "
                        f"but the dataset supplied {actual}."
                    ),
                    why_it_happened=(
                        "The dataset has extra, missing, or unexcluded columns (such as an ID or "
                        "target column), or was built for a different feature schema."
                    ),
                    can_auto_repair=False,
                    requires_approval=True,
                    recommended_action=(
                        "Review the feature schema in Prepare Data or New Audit compatibility: "
                        "check target/ID exclusion or provide matching columns without fabricating "
                        "features."
                    ),
                    details={"expected_features": expected, "actual_features": actual, **ctx},
                )

        mat_match = _MATMUL_MISMATCH_PATTERN.search(message)
        if mat_match:
            actual_in = int(mat_match.group(2))
            expected_in = int(mat_match.group(3))
            return ActionableErrorDetail(
                error_code="TENSOR_SHAPE_MISMATCH",
                problem_category=ProblemCategory.MODEL_COMPATIBILITY,
                what_happened=(
                    f"Input tensor shape mismatch: layer expects {expected_in} features, "
                    f"received {actual_in}."
                ),
                why_it_happened=(
                    "The dataset feature dimension or tensor channel order does not match the "
                    "neural network's input layer contract."
                ),
                can_auto_repair=False,
                requires_approval=True,
                recommended_action=(
                    "Inspect model input layer expectations and ensure target/non-feature columns "
                    "are separated before running inference."
                ),
                details={
                    "expected_features": expected_in,
                    "actual_features": actual_in,
                    **ctx,
                },
            )

        mod_match = _MISSING_MODULE_PATTERN.search(message)
        if mod_match:
            pkg = mod_match.group("pkg").split(".")[0]
            install_cmd = _INSTALL_HINTS.get(pkg, f"pip install {pkg}")
            return ActionableErrorDetail(
                error_code="MISSING_OPTIONAL_DEPENDENCY",
                problem_category=ProblemCategory.MODEL_LIMITATION,
                what_happened=f"Required optional dependency '{pkg}' is not installed.",
                why_it_happened=(
                    f"This model framework or dataset format relies on '{pkg}', which is not part "
                    "of the minimal runtime environment."
                ),
                can_auto_repair=False,
                requires_approval=False,
                recommended_action=f"Install '{pkg}' in your environment using `{install_cmd}`.",
                install_command=install_cmd,
                details={"missing_package": pkg, **ctx},
            )

        lowered = message.lower()
        if (
            "contains nan" in lowered
            or "input x contains nan" in lowered
            or "missing values" in lowered
        ):
            return ActionableErrorDetail(
                error_code="DATASET_CONTAINS_MISSING_VALUES",
                problem_category=ProblemCategory.DATA_QUALITY,
                what_happened="Dataset contains missing values (NaN/None) rejected by the model.",
                why_it_happened=(
                    "This estimator does not natively accept missing values and has no internal "
                    "imputer stage."
                ),
                can_auto_repair=True,
                requires_approval=False,
                recommended_action=(
                    "Run Data Preparation with numeric (median/mean) and categorical imputation "
                    "(fitted on the training split only) before auditing."
                ),
                details=ctx,
            )

        if (
            "infinity" in lowered
            or "too large for dtype" in lowered
            or ("inf" in lowered and "finite" in lowered)
        ):
            return ActionableErrorDetail(
                error_code="DATASET_CONTAINS_INFINITE_VALUES",
                problem_category=ProblemCategory.DATA_QUALITY,
                what_happened="Dataset contains infinite (+/-inf) or overflow values.",
                why_it_happened="Non-finite numeric values cause model prediction math to fail.",
                can_auto_repair=True,
                requires_approval=False,
                recommended_action=(
                    "Convert +inf/-inf values to NaN in Data Preparation and apply safe imputation."
                ),
                details=ctx,
            )

        if "could not convert string to float" in lowered or "invalid literal for" in lowered:
            return ActionableErrorDetail(
                error_code="NON_NUMERIC_OR_UNENCODED_FEATURES",
                problem_category=ProblemCategory.DATA_QUALITY,
                what_happened="Model received string values where numeric inputs were expected.",
                why_it_happened=(
                    "Categorical text, boolean words, or invalid numeric tokens (e.g. 'N/A', '?') "
                    "were not coerced or encoded prior to prediction."
                ),
                can_auto_repair=True,
                requires_approval=True,
                recommended_action=(
                    "Enable invalid-token cleanup and apply OneHot or Ordinal encoding (only "
                    "when the model lacks an internal encoder)."
                ),
                details=ctx,
            )

        if not isinstance(error, AttributeError) and (
            "predict_proba" in lowered or "decision_function" in lowered
        ):
            return ActionableErrorDetail(
                error_code="UNSUPPORTED_MODEL_CAPABILITY",
                problem_category=ProblemCategory.MODEL_LIMITATION,
                what_happened="The model does not expose probability or confidence scoring.",
                why_it_happened=(
                    "This limitation belongs to the trained model architecture or configuration "
                    "and cannot be repaired by modifying the dataset."
                ),
                can_auto_repair=False,
                requires_approval=False,
                recommended_action=(
                    "Proceed with label-based metrics or supply a probability-enabled estimator."
                ),
                details=ctx,
            )

        if "feature_names" in lowered or "columns are missing" in lowered:
            return ActionableErrorDetail(
                error_code="FEATURE_NAME_OR_ORDER_MISMATCH",
                problem_category=ProblemCategory.MODEL_COMPATIBILITY,
                what_happened="Dataset column names or ordering do not match the model schema.",
                why_it_happened=message,
                can_auto_repair=False,
                requires_approval=True,
                recommended_action=(
                    "Align or reorder existing columns to match the model schema, or supply a "
                    "compatible dataset."
                ),
                details=ctx,
            )

        return ActionableErrorDetail(
            error_code="PREPARATION_OR_AUDIT_ERROR",
            problem_category=ProblemCategory.MODEL_COMPATIBILITY,
            what_happened=message
            or "Unexpected error during dataset preparation or model execution.",
            why_it_happened="See error message details and dataset compatibility report.",
            can_auto_repair=False,
            requires_approval=False,
            recommended_action="Inspect the Compatibility & Data Quality tabs before re-running.",
            details=ctx,
        )


__all__ = ["ErrorRecoveryTranslator"]
