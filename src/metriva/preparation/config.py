"""Configuration models and enumerations for intelligent data preparation."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class PreparationMode(str, Enum):
    """User interaction posture for data preparation."""

    MANUAL = "manual"
    ASSISTED = "assisted"
    AUTOMATIC = "automatic"


class TransformationSafety(str, Enum):
    """Risk classification governing whether an operation requires user approval."""

    SAFE = "safe"
    APPROVAL_REQUIRED = "approval_required"
    UNSAFE = "unsafe"


class ProblemCategory(str, Enum):
    """Explicit separation between dataset repairability and model constraints."""

    DATA_QUALITY = "data_quality"
    MODEL_COMPATIBILITY = "model_compatibility"
    MODEL_LIMITATION = "model_limitation"


class ModelCompatibilityStatus(str, Enum):
    """Pre-prediction compatibility status between a model and dataset."""

    COMPATIBLE = "compatible"
    REQUIRES_PREPROCESSING = "requires_preprocessing"
    INCOMPATIBLE = "incompatible"


class MissingNumericStrategy(str, Enum):
    """Supported numeric imputation strategies."""

    MEAN = "mean"
    MEDIAN = "median"
    ZERO = "zero"
    CONSTANT = "constant"
    FORWARD_FILL = "ffill"
    BACKWARD_FILL = "bfill"
    DROP_ROWS = "drop_rows"


class MissingCategoricalStrategy(str, Enum):
    """Supported categorical imputation strategies."""

    MODE = "mode"
    MISSING_TOKEN = "missing_token"
    CONSTANT = "constant"
    DROP_ROWS = "drop_rows"


class ScalingStrategy(str, Enum):
    """Supported numeric scaling transformations."""

    NONE = "none"
    STANDARD = "standard"
    MINMAX = "minmax"
    ROBUST = "robust"


class EncodingStrategy(str, Enum):
    """Supported categorical encoding transformations."""

    NONE = "none"
    ONEHOT = "onehot"
    ORDINAL = "ordinal"


class OutlierStrategy(str, Enum):
    """Supported outlier mitigation policies (all approval-gated)."""

    NONE = "none"
    WINSORIZE = "winsorize"
    CLIP_IQR = "clip_iqr"
    CLIP_ZSCORE = "clip_zscore"
    CLIP_MAD = "clip_mad"
    REMOVE_ROWS = "remove_rows"


class ImbalanceStrategy(str, Enum):
    """Supported class imbalance policies (train-split restricted where resampling applies)."""

    NONE = "none"
    CLASS_WEIGHT_HINT = "class_weight_hint"
    RANDOM_OVERSAMPLE = "random_oversample"
    RANDOM_UNDERSAMPLE = "random_undersample"
    SMOTE = "smote"


class PreparationConfig(BaseModel):
    """Configuration controlling dataset profiling, planning, transformation, and export."""

    model_config = ConfigDict(extra="forbid")

    mode: PreparationMode = PreparationMode.ASSISTED
    domain: str = "tabular"
    target_column: str | None = None
    time_column: str | None = None
    id_columns: list[str] = Field(default_factory=list)
    approved_step_ids: list[str] = Field(default_factory=list)
    rejected_step_ids: list[str] = Field(default_factory=list)

    # Safe cleaning controls
    convert_inf_to_nan: bool = True
    trim_whitespace: bool = True
    normalize_missing_tokens: bool = True
    coerce_boolean_strings: bool = True
    coerce_numeric_strings: bool = True
    parse_datetimes: bool = True
    sort_by_time: bool = False

    # Missing data handling
    numeric_missing_strategy: MissingNumericStrategy = MissingNumericStrategy.MEDIAN
    numeric_constant_fill: float = 0.0
    categorical_missing_strategy: MissingCategoricalStrategy = (
        MissingCategoricalStrategy.MISSING_TOKEN
    )
    categorical_constant_fill: str = "__missing__"
    add_missing_indicators: bool = False

    # Scaling & encoding
    scaling_strategy: ScalingStrategy = ScalingStrategy.NONE
    encoding_strategy: EncodingStrategy = EncodingStrategy.NONE
    max_onehot_cardinality: int = Field(default=20, ge=2, le=200)

    # Outliers & duplicates & column drops (approval-gated)
    outlier_strategy: OutlierStrategy = OutlierStrategy.NONE
    outlier_threshold: float = Field(default=1.5, gt=0.0)
    drop_exact_duplicates: bool = False
    drop_constant_columns: bool = False
    drop_high_missing_columns: bool = False
    high_missing_threshold: float = Field(default=0.90, ge=0.1, le=1.0)
    drop_leakage_columns: list[str] = Field(default_factory=list)
    exclude_columns: list[str] = Field(default_factory=list)

    # Imbalance
    imbalance_strategy: ImbalanceStrategy = ImbalanceStrategy.NONE

    # Safety & reproducibility
    allow_destructive_in_automatic: bool = False
    random_seed: int = 42
    export_format: str | None = None
    export_dir: str | None = None


__all__ = [
    "EncodingStrategy",
    "ImbalanceStrategy",
    "MissingCategoricalStrategy",
    "MissingNumericStrategy",
    "ModelCompatibilityStatus",
    "OutlierStrategy",
    "PreparationConfig",
    "PreparationMode",
    "ProblemCategory",
    "ScalingStrategy",
    "TransformationSafety",
]
