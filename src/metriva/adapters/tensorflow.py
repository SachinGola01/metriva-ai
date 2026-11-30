"""TensorFlow / Keras model adapter implementation."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any, ClassVar

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.adapters.exceptions import AdapterError, MissingDependencyError
from metriva.core.enums import FrameworkType
from metriva.core.models import ModelMetadata


def _import_keras_model_base() -> type[Any] | None:
    """Resolve Keras Model base class from tensorflow.keras or standalone keras."""
    if importlib.util.find_spec("tensorflow") is not None:
        tf = importlib.import_module("tensorflow")
        model_cls: type[Any] = tf.keras.Model
        return model_cls
    if importlib.util.find_spec("keras") is not None:
        keras_mod = importlib.import_module("keras")
        model_cls = keras_mod.Model
        return model_cls
    return None


class TensorFlowAdapter(BaseModelAdapter):
    """Adapter for TensorFlow / Keras ``Model`` objects."""

    framework: ClassVar[FrameworkType] = FrameworkType.TENSORFLOW
    adapter_name: ClassVar[str] = "tensorflow"
    install_extra: ClassVar[str | None] = "tensorflow"
    required_packages: ClassVar[tuple[str, ...]] = ("tensorflow",)

    @classmethod
    def is_available(cls) -> bool:
        """Return True if either tensorflow or standalone keras is importable."""
        return (
            importlib.util.find_spec("tensorflow") is not None
            or importlib.util.find_spec("keras") is not None
        )

    @classmethod
    def ensure_available(cls) -> None:
        """Raise MissingDependencyError when neither tensorflow nor keras exists."""
        if not cls.is_available():
            raise MissingDependencyError(
                cls.framework.value,
                ["tensorflow"],
                install_extra=cls.install_extra,
            )

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        """Return True for TensorFlow/Keras Model instances."""
        if model is None:
            return False
        base_cls = _import_keras_model_base()
        if base_cls is None:
            return False
        return isinstance(model, base_cls)

    def get_capabilities(self) -> ModelCapabilities:
        """Inspect actual runtime capabilities of the bound Keras/TF model."""
        self.validate_model()
        has_predict = callable(getattr(self.model, "predict", None))
        has_shapes = hasattr(self.model, "input_shape") or hasattr(self.model, "output_shape")

        return ModelCapabilities(
            predict=has_predict,
            predict_proba=False,
            decision_function=False,
            feature_importance=False,
            feature_names=False,
            metadata_inspection=has_shapes or hasattr(self.model, "layers"),
            batch_inference=has_predict,
            serialization=True,
            native_loading=True,
        )

    def inspect_metadata(self) -> ModelMetadata:
        """Inspect model input/output shapes, layer count, and parameter totals."""
        self.validate_model()
        input_shape = getattr(self.model, "input_shape", None)
        output_shape = getattr(self.model, "output_shape", None)
        layers = getattr(self.model, "layers", None)

        extra_meta: dict[str, Any] = {
            "model_class": type(self.model).__name__,
            "built": bool(getattr(self.model, "built", False)),
        }
        if input_shape is not None:
            extra_meta["input_shape"] = str(input_shape)
        if layers is not None:
            extra_meta["layer_count"] = len(layers)
        if callable(getattr(self.model, "count_params", None)):
            try:
                extra_meta["total_parameters"] = int(self.model.count_params())
            except ValueError:
                extra_meta["total_parameters"] = None

        output_info: dict[str, Any] = {}
        if output_shape is not None:
            output_info["output_shape"] = str(output_shape)

        return ModelMetadata(
            model_name=self._default_model_name(),
            framework=self.framework,
            model_path=self._resolved_model_path(),
            output_info=output_info,
            metadata=extra_meta,
        )

    def predict(self, inputs: Any) -> Any:
        """Run model.predict(inputs) via TensorFlow/Keras."""
        self.validate_model()
        if not callable(getattr(self.model, "predict", None)):
            raise AdapterError(
                f"TensorFlow/Keras model '{self._default_model_name()}' has no predict() method."
            )
        try:
            return self.model.predict(inputs)
        except Exception as exc:
            raise AdapterError(
                f"TensorFlow/Keras predict() failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc


__all__ = ["TensorFlowAdapter"]
