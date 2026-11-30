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
    "LightGBMAdapter",
    "MissingDependencyError",
    "ModelAdapterProtocol",
    "ModelCapabilities",
    "ModelError",
    "ModelLoadError",
    "ONNXAdapter",
    "PyTorchAdapter",
    "SecurityError",
    "SklearnAdapter",
    "TensorFlowAdapter",
    "UnsupportedModelError",
    "XGBoostAdapter",
    "create_default_registry",
    "detect_framework_hints_from_object",
    "get_default_registry",
    "inspect_artifact",
    "missing_packages_for_framework",
]
