"""Extensible custom adapter base for user-defined ML frameworks and models."""

from __future__ import annotations

from typing import Any, ClassVar

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.adapters.exceptions import AdapterError, UnsupportedModelError
from metriva.core.enums import FrameworkType
from metriva.core.models import ModelMetadata


class CustomModelAdapter(BaseModelAdapter):
    """Extensible adapter for custom Python models implementing a ``predict`` method.

    Developers can subclass ``CustomModelAdapter`` (or ``BaseModelAdapter``) and
    register their adapter with ``AdapterRegistry.register(...)`` without modifying
    MetrivaAI's Core Engine.
    """

    framework: ClassVar[FrameworkType] = FrameworkType.CUSTOM
    adapter_name: ClassVar[str] = "custom"
    install_extra: ClassVar[str | None] = None
    required_packages: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        """Return False by default so arbitrary objects require explicit opt-in.

        Custom adapter subclasses should override ``can_handle`` to detect their
        specific model classes deterministically.
        """
        return False

    def validate_model(self) -> None:
        """Validate that the bound custom model exposes a callable ``predict`` method."""
        super().validate_model()
        if not callable(getattr(self.model, "predict", None)):
            raise AdapterError(
                f"Custom model '{self._default_model_name()}' must define a callable predict().",
                context={"framework": self.framework.value},
            )

    def get_capabilities(self) -> ModelCapabilities:
        """Inspect actual callable attributes on the bound custom model."""
        self.validate_model()
        has_predict = callable(getattr(self.model, "predict", None))
        has_proba = callable(getattr(self.model, "predict_proba", None))
        has_decision = callable(getattr(self.model, "decision_function", None))
        has_feat_names = hasattr(self.model, "feature_names_in_")
        has_importance = hasattr(self.model, "feature_importances_")

        return ModelCapabilities(
            predict=has_predict,
            predict_proba=has_proba,
            decision_function=has_decision,
            feature_importance=has_importance,
            feature_names=has_feat_names,
            metadata_inspection=True,
            batch_inference=None,
            serialization=None,
            native_loading=False,
        )

    def inspect_metadata(self) -> ModelMetadata:
        """Extract basic metadata from a custom model object."""
        self.validate_model()
        raw_features = getattr(self.model, "feature_names_in_", None)
        input_features = [str(f) for f in raw_features] if raw_features is not None else []
        return ModelMetadata(
            model_name=self._default_model_name(),
            framework=self.framework,
            model_path=self._resolved_model_path(),
            input_features=input_features,
            metadata={
                "model_class": type(self.model).__name__,
                "model_module": type(self.model).__module__,
            },
        )

    def predict(self, inputs: Any) -> Any:
        """Delegate prediction to the custom model's ``predict`` method."""
        self.validate_model()
        try:
            return self.model.predict(inputs)
        except Exception as exc:
            raise AdapterError(
                f"Custom model prediction failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc

    def predict_proba(self, inputs: Any) -> Any:
        """Delegate probability prediction if the custom model supports ``predict_proba``."""
        self.validate_model()
        if not callable(getattr(self.model, "predict_proba", None)):
            raise UnsupportedModelError(
                f"Custom model '{self._default_model_name()}' does not support predict_proba().",
                context={"framework": self.framework.value},
            )
        return self.model.predict_proba(inputs)

    def decision_function(self, inputs: Any) -> Any:
        """Delegate decision scores if the custom model supports ``decision_function``."""
        self.validate_model()
        if not callable(getattr(self.model, "decision_function", None)):
            raise UnsupportedModelError(
                f"Custom model '{self._default_model_name()}' does not support "
                "decision_function().",
                context={"framework": self.framework.value},
            )
        return self.model.decision_function(inputs)


__all__ = ["CustomModelAdapter"]
