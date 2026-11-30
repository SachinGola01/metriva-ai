"""ONNX Runtime model adapter supporting InferenceSession objects."""

from __future__ import annotations

import importlib
from typing import Any, ClassVar

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.adapters.exceptions import AdapterError
from metriva.core.enums import FrameworkType
from metriva.core.models import ModelMetadata


class ONNXAdapter(BaseModelAdapter):
    """Adapter for ``onnxruntime.InferenceSession`` runtime objects."""

    framework: ClassVar[FrameworkType] = FrameworkType.ONNX
    adapter_name: ClassVar[str] = "onnx"
    install_extra: ClassVar[str | None] = "onnx"
    required_packages: ClassVar[tuple[str, ...]] = ("onnxruntime",)

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        """Return True for ``onnxruntime.InferenceSession`` instances."""
        if model is None or not cls.is_available():
            return False
        ort = importlib.import_module("onnxruntime")
        return isinstance(model, ort.InferenceSession)

    def validate_model(self) -> None:
        """Validate that the bound session exposes run() and get_inputs()."""
        super().validate_model()
        if not callable(getattr(self.model, "run", None)) or not callable(
            getattr(self.model, "get_inputs", None)
        ):
            raise AdapterError(
                f"ONNX object '{self._default_model_name()}' is not a valid InferenceSession.",
                context={"framework": self.framework.value},
            )

    def _session_inputs(self) -> list[Any]:
        return list(self.model.get_inputs())

    def _session_outputs(self) -> list[Any]:
        if callable(getattr(self.model, "get_outputs", None)):
            return list(self.model.get_outputs())
        return []

    def get_capabilities(self) -> ModelCapabilities:
        """Inspect actual InferenceSession input/output capabilities."""
        self.validate_model()
        inputs_meta = self._session_inputs()
        has_named_inputs = any(bool(getattr(item, "name", None)) for item in inputs_meta)

        batch_supported: bool | None = None
        if inputs_meta:
            first_shape = getattr(inputs_meta[0], "shape", None)
            if isinstance(first_shape, (list, tuple)) and first_shape:
                batch_dim = first_shape[0]
                if batch_dim is None or isinstance(batch_dim, str):
                    batch_supported = True

        return ModelCapabilities(
            predict=True,
            predict_proba=False,
            decision_function=False,
            feature_importance=False,
            feature_names=has_named_inputs,
            metadata_inspection=True,
            batch_inference=batch_supported,
            serialization=False,
            native_loading=True,
            capability_notes={
                "serialization": (
                    "ONNX Runtime InferenceSession is an active execution session and is "
                    "not serialized directly in Python."
                ),
            },
        )

    def inspect_metadata(self) -> ModelMetadata:
        """Inspect ONNX Runtime input names, shapes, element types, and providers."""
        self.validate_model()
        inputs_meta = self._session_inputs()
        outputs_meta = self._session_outputs()

        input_features = [str(item.name) for item in inputs_meta if getattr(item, "name", None)]
        input_schema = {
            str(item.name): f"{getattr(item, 'type', 'unknown')} {getattr(item, 'shape', [])}"
            for item in inputs_meta
            if getattr(item, "name", None)
        }
        output_descriptors = [
            {
                "name": str(getattr(item, "name", "")),
                "shape": list(getattr(item, "shape", []) or []),
                "type": str(getattr(item, "type", "unknown")),
            }
            for item in outputs_meta
        ]
        providers = (
            list(self.model.get_providers())
            if callable(getattr(self.model, "get_providers", None))
            else []
        )

        return ModelMetadata(
            model_name=self._default_model_name(),
            framework=self.framework,
            model_path=self._resolved_model_path(),
            input_features=input_features,
            input_schema=input_schema,
            output_info={"outputs": output_descriptors},
            metadata={
                "providers": providers,
                "n_inputs": len(inputs_meta),
                "n_outputs": len(outputs_meta),
            },
        )

    def predict(self, inputs: Any) -> Any:
        """Execute ``InferenceSession.run`` with dict or single-tensor input."""
        self.validate_model()
        inputs_meta = self._session_inputs()
        outputs_meta = self._session_outputs()
        output_names = [item.name for item in outputs_meta] if outputs_meta else None

        if isinstance(inputs, dict):
            feed = inputs
        elif len(inputs_meta) == 1:
            feed = {inputs_meta[0].name: inputs}
        else:
            raise AdapterError(
                "ONNX InferenceSession expects a dict mapping input names to values when "
                f"the graph has {len(inputs_meta)} inputs.",
                context={"expected_inputs": [item.name for item in inputs_meta]},
            )

        try:
            results = self.model.run(output_names, feed)
            return results[0] if isinstance(results, list) and len(results) == 1 else results
        except Exception as exc:
            raise AdapterError(
                f"ONNX Runtime inference failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc


__all__ = ["ONNXAdapter"]
