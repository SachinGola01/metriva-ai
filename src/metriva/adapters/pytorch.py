"""PyTorch model adapter supporting torch.nn.Module objects."""

from __future__ import annotations

import importlib
from typing import Any, ClassVar

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.adapters.exceptions import AdapterError
from metriva.core.enums import FrameworkType
from metriva.core.models import ModelMetadata


def _infer_pytorch_input_hints(model: Any) -> dict[str, Any]:
    """Extract first-layer shape expectations from a torch.nn.Module when discoverable."""
    hints: dict[str, Any] = {}
    if not hasattr(model, "modules"):
        return hints
    try:
        modules = list(model.modules())
    except Exception:
        return hints

    last_out_features: int | None = None
    for mod in modules:
        if mod is model:
            continue
        cls_name = type(mod).__name__
        if "first_layer_type" not in hints and (
            hasattr(mod, "in_features") or hasattr(mod, "in_channels")
        ):
            hints["first_layer_type"] = cls_name
        if "expected_input_features" not in hints and hasattr(mod, "in_features"):
            in_feat = getattr(mod, "in_features", None)
            if isinstance(in_feat, int) and in_feat > 0:
                hints["expected_input_features"] = in_feat
        if "expected_input_channels" not in hints and hasattr(mod, "in_channels"):
            in_ch = getattr(mod, "in_channels", None)
            if isinstance(in_ch, int) and in_ch > 0:
                hints["expected_input_channels"] = in_ch
        out_feat = getattr(mod, "out_features", None)
        if isinstance(out_feat, int) and out_feat > 0:
            last_out_features = out_feat

    if last_out_features is not None:
        hints["expected_output_features"] = last_out_features
    return hints


class PyTorchAdapter(BaseModelAdapter):
    """Adapter for in-memory PyTorch ``torch.nn.Module`` models."""

    framework: ClassVar[FrameworkType] = FrameworkType.PYTORCH
    adapter_name: ClassVar[str] = "pytorch"
    install_extra: ClassVar[str | None] = "pytorch"
    required_packages: ClassVar[tuple[str, ...]] = ("torch",)

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        """Return True for ``torch.nn.Module`` instances."""
        if model is None or not cls.is_available():
            return False
        torch_nn = importlib.import_module("torch.nn")
        return isinstance(model, torch_nn.Module)

    def validate_model(self) -> None:
        """Validate that the bound object is a callable torch.nn.Module."""
        super().validate_model()
        if not callable(self.model):
            raise AdapterError(
                f"PyTorch model '{self._default_model_name()}' is not callable.",
                context={"framework": self.framework.value},
            )

    def get_capabilities(self) -> ModelCapabilities:
        """Report PyTorch capabilities conservatively without assuming tensor semantics."""
        self.validate_model()
        has_proba = callable(getattr(self.model, "predict_proba", None))
        return ModelCapabilities(
            predict=True,
            predict_proba=has_proba,
            decision_function=False,
            feature_importance=False,
            feature_names=False,
            metadata_inspection=True,
            batch_inference=None,
            serialization=True,
            native_loading=False,
            capability_notes={
                "batch_inference": (
                    "Batch semantics depend on the module's custom forward() signature."
                ),
                "native_loading": (
                    "Arbitrary PyTorch checkpoint files are pickle-based and require "
                    "explicit trust validation."
                ),
            },
        )

    def inspect_metadata(self) -> ModelMetadata:
        """Inspect module parameters, devices, and submodule structure."""
        self.validate_model()
        params = list(self.model.parameters())
        total_params = sum(int(p.numel()) for p in params)
        trainable_params = sum(int(p.numel()) for p in params if p.requires_grad)
        devices = sorted({str(p.device) for p in params})
        dtypes = sorted({str(p.dtype) for p in params})
        submodules = [name for name, _ in self.model.named_modules() if name]
        input_shape_hints = _infer_pytorch_input_hints(self.model)

        return ModelMetadata(
            model_name=self._default_model_name(),
            framework=self.framework,
            model_path=self._resolved_model_path(),
            output_info={
                "semantics": "unknown_tensor_output",
                "requires_caller_interpretation": True,
            },
            metadata={
                "module_class": type(self.model).__name__,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
                "submodule_count": len(submodules),
                "devices": devices,
                "dtypes": dtypes,
                "training_mode": bool(getattr(self.model, "training", False)),
                **input_shape_hints,
            },
        )

    def predict(self, inputs: Any) -> Any:
        """Execute inference inside ``torch.no_grad()`` while preserving training mode."""
        self.validate_model()
        self.ensure_available()
        torch = importlib.import_module("torch")

        was_training = bool(getattr(self.model, "training", False))
        try:
            self.model.eval()
            prepared = (
                inputs
                if isinstance(inputs, (torch.Tensor, dict, tuple))
                else torch.as_tensor(inputs)
            )
            with torch.no_grad():
                return self.model(prepared)
        except Exception as exc:
            raise AdapterError(
                f"PyTorch forward inference failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc
        finally:
            if was_training:
                self.model.train()


__all__ = ["PyTorchAdapter"]
