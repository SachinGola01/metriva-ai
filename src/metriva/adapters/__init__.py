"""Universal Model Adapter System for MetrivaAI."""

from __future__ import annotations

from metriva.adapters.base import (
    ArtifactFormat,
    ArtifactInspectionResult,
    BaseModelAdapter,
    ModelAdapterProtocol,
)
from metriva.adapters.capabilities import CORE_CAPABILITY_NAMES, ModelCapabilities
from metriva.adapters.custom import CustomModelAdapter
from metriva.adapters.data import (
    DetectionAnnotation,
    NLPInputContract,
    TimeSeriesInputContract,
    VisionInputContract,
    adapt_domain_inputs,
    inspect_image_file_header,
    load_image_array_from_path,
    normalize_nlp_inputs,
    normalize_timeseries_inputs,
    normalize_vision_inputs,
)
from metriva.adapters.detection import (
    detect_framework_hints_from_object,
    inspect_artifact,
    missing_packages_for_framework,
)
from metriva.adapters.exceptions import (
    AdapterDetectionError,
    AdapterError,
    AdapterRegistrationError,
    MissingDependencyError,
    ModelError,
    ModelLoadError,
    SecurityError,
    UnsupportedModelError,
)
from metriva.adapters.lightgbm import LightGBMAdapter
from metriva.adapters.onnx import ONNXAdapter
from metriva.adapters.pytorch import PyTorchAdapter
from metriva.adapters.registry import (
    AdapterRegistry,
    create_default_registry,
    get_default_registry,
)
from metriva.adapters.sklearn import SklearnAdapter
from metriva.adapters.tensorflow import TensorFlowAdapter
from metriva.adapters.xgboost import XGBoostAdapter

__all__ = [
    "CORE_CAPABILITY_NAMES",
    "AdapterDetectionError",
    "AdapterError",
    "AdapterRegistrationError",
    "AdapterRegistry",
    "ArtifactFormat",
    "ArtifactInspectionResult",
    "BaseModelAdapter",
    "CustomModelAdapter",
    "DetectionAnnotation",
    "LightGBMAdapter",
    "MissingDependencyError",
    "ModelAdapterProtocol",
    "ModelCapabilities",
    "ModelError",
    "ModelLoadError",
    "NLPInputContract",
    "ONNXAdapter",
    "PyTorchAdapter",
    "SecurityError",
    "SklearnAdapter",
    "TensorFlowAdapter",
    "TimeSeriesInputContract",
    "UnsupportedModelError",
    "VisionInputContract",
    "XGBoostAdapter",
    "adapt_domain_inputs",
    "create_default_registry",
    "detect_framework_hints_from_object",
    "get_default_registry",
    "inspect_artifact",
    "inspect_image_file_header",
    "load_image_array_from_path",
    "missing_packages_for_framework",
    "normalize_nlp_inputs",
    "normalize_timeseries_inputs",
    "normalize_vision_inputs",
]
