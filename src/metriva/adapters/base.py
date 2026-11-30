"""Base adapter contract, artifact models, and structural protocol."""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from pydantic import Field

from metriva.adapters.capabilities import ModelCapabilities
from metriva.adapters.exceptions import (
    AdapterError,
    MissingDependencyError,
    UnsupportedModelError,
)
from metriva.core.enums import FrameworkType
from metriva.core.models import MetrivaDomainModel, ModelMetadata
from metriva.core.validation import validate_path


class ArtifactFormat(str, Enum):
    """Recognized saved model artifact format identifiers (inspection only)."""

    PICKLE = "pickle"
    JOBLIB = "joblib"
    ONNX = "onnx"
    SAFETENSORS = "safetensors"
    TORCHSCRIPT = "torchscript"
    TORCH_CHECKPOINT = "torch_checkpoint"
    KERAS = "keras"
    HDF5 = "hdf5"
    SAVED_MODEL = "saved_model"
    XGBOOST_JSON = "xgboost_json"
    XGBOOST_UBJ = "xgboost_ubj"
    LIGHTGBM_TEXT = "lightgbm_text"
    PYTHON_SOURCE = "python_source"
    ZIP_ARCHIVE = "zip_archive"
    UNKNOWN = "unknown"


class ArtifactInspectionResult(MetrivaDomainModel):
    """Safe, non-deserializing inspection report for a saved model artifact path."""

    path: Path
    exists: bool
    is_file: bool
    readable: bool
    size_bytes: int | None = Field(default=None, ge=0)
    extension: str = ""
    detected_format: ArtifactFormat = ArtifactFormat.UNKNOWN
    candidate_frameworks: list[FrameworkType] = Field(default_factory=list)
    requires_trust_opt_in: bool = True
    is_safe_declarative_format: bool = False
    missing_dependencies: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    is_valid_for_inspection: bool = False


@runtime_checkable
class ModelAdapterProtocol(Protocol):
    """Structural protocol satisfied by all MetrivaAI model adapters."""

    framework: ClassVar[FrameworkType]
    adapter_name: ClassVar[str]

    def get_capabilities(self) -> ModelCapabilities:
        """Return runtime-inspected capabilities for the adapted model."""
        ...

    def inspect_metadata(self) -> ModelMetadata:
        """Return structured Phase 2 ModelMetadata for the adapted model."""
        ...

    def predict(self, inputs: Any) -> Any:
        """Execute inference and return model predictions."""
        ...

    def validate_model(self) -> None:
        """Validate that the wrapped model is usable for inference and inspection."""
        ...


class BaseModelAdapter(ABC):
    """Abstract base class for MetrivaAI framework adapters."""

    framework: ClassVar[FrameworkType]
    adapter_name: ClassVar[str]
    install_extra: ClassVar[str | None] = None
    required_packages: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        model: Any = None,
        *,
        model_ref: str | Path | None = None,
        metadata: ModelMetadata | None = None,
    ) -> None:
        self.model: Any = model
        self.model_ref: str | Path | None = (
            validate_path(model_ref, field_name="model_ref")
            if isinstance(model_ref, Path)
            else model_ref
        )
        self._explicit_metadata: ModelMetadata | None = metadata

    @classmethod
    def missing_dependencies(cls) -> list[str]:
        """Return required optional package names that are not importable."""
        missing: list[str] = []
        for package in cls.required_packages:
            if importlib.util.find_spec(package) is None:
                missing.append(package)
        return missing

    @classmethod
    def is_available(cls) -> bool:
        """Return True if all required framework packages are importable."""
        return len(cls.missing_dependencies()) == 0

    @classmethod
    def ensure_available(cls) -> None:
        """Raise MissingDependencyError if any required package is unavailable."""
        missing = cls.missing_dependencies()
        if missing:
            raise MissingDependencyError(
                cls.framework.value,
                missing,
                install_extra=cls.install_extra,
            )

    @classmethod
    @abstractmethod
    def can_handle(cls, model: Any) -> bool:
        """Return True if this adapter handles the supplied model object."""

    @abstractmethod
    def get_capabilities(self) -> ModelCapabilities:
        """Inspect the actual bound model object and report accurate capabilities."""

    @abstractmethod
    def inspect_metadata(self) -> ModelMetadata:
        """Inspect the bound model object and build Phase 2 ModelMetadata."""

    @abstractmethod
    def predict(self, inputs: Any) -> Any:
        """Run normalized inference on the adapted model."""

    def predict_proba(self, inputs: Any) -> Any:
        """Run probability prediction if supported by the actual bound model."""
        caps = self.get_capabilities()
        if caps.predict_proba is not True:
            raise UnsupportedModelError(
                f"Model adapted by '{self.adapter_name}' does not support predict_proba().",
                context={"framework": self.framework.value, "adapter": self.adapter_name},
            )
        raise UnsupportedModelError(
            f"predict_proba() is not implemented for '{self.adapter_name}'.",
            context={"framework": self.framework.value, "adapter": self.adapter_name},
        )

    def decision_function(self, inputs: Any) -> Any:
        """Return decision scores if supported by the actual bound model."""
        caps = self.get_capabilities()
        if caps.decision_function is not True:
            raise UnsupportedModelError(
                f"Model adapted by '{self.adapter_name}' does not support decision_function().",
                context={"framework": self.framework.value, "adapter": self.adapter_name},
            )
        raise UnsupportedModelError(
            f"decision_function() is not implemented for '{self.adapter_name}'.",
            context={"framework": self.framework.value, "adapter": self.adapter_name},
        )

    def get_input_features(self) -> list[str]:
        """Return inspected input feature names, or an empty list if unavailable."""
        return list(self.inspect_metadata().input_features)

    def get_output_info(self) -> dict[str, Any]:
        """Return inspected output metadata dictionary."""
        return dict(self.inspect_metadata().output_info)

    def get_feature_importance(self) -> dict[str, float] | None:
        """Return feature importance scores if supported by the bound model, else None."""
        return None

    def validate_model(self) -> None:
        """Validate that a non-None model object is bound to this adapter."""
        if self.model is None:
            raise AdapterError(
                f"No model instance bound to adapter '{self.adapter_name}'.",
                context={"framework": self.framework.value, "adapter": self.adapter_name},
            )

    def is_compatible_with(self, framework: FrameworkType | None = None) -> bool:
        """Return True if this adapter matches the requested framework (or any if None)."""
        if framework is None:
            return True
        return self.framework == framework

    def get_model_reference(self) -> str | Path | None:
        """Return the model path or reference associated with this adapter."""
        if self.model_ref is not None:
            return self.model_ref
        if self._explicit_metadata is not None:
            return self._explicit_metadata.model_path
        return None

    def _resolved_model_path(self) -> Path | None:
        """Return a Path if model_ref or explicit metadata defines a filesystem path."""
        if isinstance(self.model_ref, Path):
            return self.model_ref
        if isinstance(self.model_ref, str) and self.model_ref.strip():
            return validate_path(self.model_ref, field_name="model_ref")
        if self._explicit_metadata is not None:
            return self._explicit_metadata.model_path
        return None

    def _default_model_name(self) -> str:
        """Return explicit metadata model name or the bound model class name."""
        if self._explicit_metadata is not None:
            return self._explicit_metadata.model_name
        if self.model is not None:
            return type(self.model).__name__
        return self.adapter_name


__all__ = [
    "ArtifactFormat",
    "ArtifactInspectionResult",
    "BaseModelAdapter",
    "ModelAdapterProtocol",
]
