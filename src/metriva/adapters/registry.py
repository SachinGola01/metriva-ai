"""Centralized, extensible model adapter registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.detection import (
    detect_framework_hints_from_object,
    missing_packages_for_framework,
)
from metriva.adapters.exceptions import (
    AdapterDetectionError,
    AdapterRegistrationError,
    MissingDependencyError,
    UnsupportedModelError,
)
from metriva.core.enums import FrameworkType


class AdapterRegistry:
    """Registry managing framework and custom model adapters."""

    def __init__(self) -> None:
        self._adapters: dict[tuple[FrameworkType, str], type[BaseModelAdapter]] = {}
        self._primary_by_framework: dict[FrameworkType, tuple[FrameworkType, str]] = {}

    def register(
        self,
        adapter_cls: type[BaseModelAdapter],
        *,
        overwrite: bool = False,
        make_default: bool = True,
    ) -> None:
        """Register an adapter class for its FrameworkType and adapter_name."""
        if not isinstance(adapter_cls, type) or not issubclass(adapter_cls, BaseModelAdapter):
            raise AdapterRegistrationError(
                "Registered adapter must be a subclass of BaseModelAdapter."
            )

        key = (adapter_cls.framework, adapter_cls.adapter_name)
        if key in self._adapters and not overwrite:
            raise AdapterRegistrationError(
                f"Adapter '{adapter_cls.adapter_name}' for framework "
                f"'{adapter_cls.framework.value}' is already registered.",
                context={
                    "framework": adapter_cls.framework.value,
                    "adapter_name": adapter_cls.adapter_name,
                },
            )

        self._adapters[key] = adapter_cls
        if make_default or adapter_cls.framework not in self._primary_by_framework:
            self._primary_by_framework[adapter_cls.framework] = key

    def unregister(self, framework: FrameworkType, adapter_name: str | None = None) -> None:
        """Unregister an adapter by framework (and optional adapter_name)."""
        if adapter_name is not None:
            key = (framework, adapter_name)
            if key not in self._adapters:
                raise AdapterRegistrationError(
                    f"No adapter '{adapter_name}' registered for '{framework.value}'."
                )
            del self._adapters[key]
            if self._primary_by_framework.get(framework) == key:
                remaining = [k for k in self._adapters if k[0] == framework]
                if remaining:
                    self._primary_by_framework[framework] = remaining[0]
                else:
                    del self._primary_by_framework[framework]
            return

        keys_to_remove = [k for k in self._adapters if k[0] == framework]
        if not keys_to_remove:
            raise AdapterRegistrationError(
                f"No adapters registered for framework '{framework.value}'."
            )
        for key in keys_to_remove:
            del self._adapters[key]
        self._primary_by_framework.pop(framework, None)

    def list_adapters(self) -> list[type[BaseModelAdapter]]:
        """Return all registered adapter classes in registration order."""
        return list(self._adapters.values())

    def list_supported_frameworks(self) -> list[FrameworkType]:
        """Return unique FrameworkTypes registered in this registry."""
        seen: set[FrameworkType] = set()
        result: list[FrameworkType] = []
        for fw, _ in self._adapters:
            if fw not in seen:
                seen.add(fw)
                result.append(fw)
        return result

    def check_availability(self, framework: FrameworkType) -> dict[str, Any]:
        """Report registration and optional dependency availability for a framework."""
        key = self._primary_by_framework.get(framework)
        if key is None:
            return {
                "framework": framework.value,
                "registered": False,
                "available": False,
                "missing_dependencies": missing_packages_for_framework(framework),
            }
        adapter_cls = self._adapters[key]
        missing = adapter_cls.missing_dependencies()
        return {
            "framework": framework.value,
            "adapter_name": adapter_cls.adapter_name,
            "registered": True,
            "available": len(missing) == 0,
            "missing_dependencies": missing,
        }

    def get_adapter_class(
        self,
        framework: FrameworkType,
        *,
        adapter_name: str | None = None,
    ) -> type[BaseModelAdapter]:
        """Look up a registered adapter class explicitly by framework and optional name."""
        if adapter_name is not None:
            key = (framework, adapter_name)
            if key not in self._adapters:
                raise UnsupportedModelError(
                    f"No adapter '{adapter_name}' registered for framework '{framework.value}'.",
                    context={"framework": framework.value, "adapter_name": adapter_name},
                )
            return self._adapters[key]

        primary_key = self._primary_by_framework.get(framework)
        if primary_key is None:
            raise UnsupportedModelError(
                f"No adapter registered for framework '{framework.value}'.",
                context={"framework": framework.value},
            )
        return self._adapters[primary_key]

    def detect_adapter_class(self, model: Any) -> type[BaseModelAdapter]:
        """Automatically determine the single most appropriate adapter for a model object."""
        if model is None:
            raise UnsupportedModelError("Cannot detect an adapter for None.")

        matches: list[type[BaseModelAdapter]] = []
        for adapter_cls in self._adapters.values():
            if adapter_cls.can_handle(model):
                matches.append(adapter_cls)

        if len(matches) == 1:
            return matches[0]

        if len(matches) > 1:
            names = [cls.adapter_name for cls in matches]
            raise AdapterDetectionError(
                f"Ambiguous model type '{type(model).__name__}' matched multiple adapters: "
                f"{', '.join(names)}. Specify `framework` or `adapter_name` explicitly.",
                context={"model_type": type(model).__name__, "matched_adapters": names},
            )

        # No adapter matched directly; check if object belongs to a known uninstalled framework.
        hints = detect_framework_hints_from_object(model)
        for hinted_fw in hints:
            missing = missing_packages_for_framework(hinted_fw)
            if missing:
                extra = "pytorch" if hinted_fw == FrameworkType.PYTORCH else hinted_fw.value
                raise MissingDependencyError(
                    hinted_fw.value,
                    missing,
                    install_extra=extra if hinted_fw != FrameworkType.SCIKIT_LEARN else "sklearn",
                )

        raise UnsupportedModelError(
            f"Unsupported model type '{type(model).__name__}'. No registered adapter can "
            "handle this model.",
            context={"model_type": type(model).__name__},
        )

    def get_adapter(
        self,
        model: Any,
        *,
        framework: FrameworkType | None = None,
        adapter_name: str | None = None,
        model_ref: str | Path | None = None,
        validate: bool = True,
    ) -> BaseModelAdapter:
        """Resolve, instantiate, and optionally validate an adapter for a model."""
        if framework is not None:
            adapter_cls = self.get_adapter_class(framework, adapter_name=adapter_name)
        elif adapter_name is not None:
            candidates = [
                cls for (_, name), cls in self._adapters.items() if name == adapter_name
            ]
            if not candidates:
                raise UnsupportedModelError(
                    f"No registered adapter named '{adapter_name}'.",
                    context={"adapter_name": adapter_name},
                )
            if len(candidates) > 1:
                raise AdapterDetectionError(
                    f"Multiple frameworks register adapter '{adapter_name}'. "
                    "Specify `framework` explicitly."
                )
            adapter_cls = candidates[0]
        else:
            adapter_cls = self.detect_adapter_class(model)

        adapter_cls.ensure_available()
        adapter = adapter_cls(model, model_ref=model_ref)
        if validate:
            adapter.validate_model()
        return adapter


def create_default_registry() -> AdapterRegistry:
    """Create a fresh AdapterRegistry pre-populated with built-in framework adapters."""
    from metriva.adapters.lightgbm import LightGBMAdapter
    from metriva.adapters.onnx import ONNXAdapter
    from metriva.adapters.pytorch import PyTorchAdapter
    from metriva.adapters.sklearn import SklearnAdapter
    from metriva.adapters.tensorflow import TensorFlowAdapter
    from metriva.adapters.xgboost import XGBoostAdapter

    registry = AdapterRegistry()
    for adapter_cls in (
        SklearnAdapter,
        XGBoostAdapter,
        LightGBMAdapter,
        PyTorchAdapter,
        TensorFlowAdapter,
        ONNXAdapter,
    ):
        registry.register(adapter_cls)
    return registry


_default_registry: AdapterRegistry | None = None


def get_default_registry() -> AdapterRegistry:
    """Return the shared default AdapterRegistry instance (lazily initialized)."""
    global _default_registry
    if _default_registry is None:
        _default_registry = create_default_registry()
    return _default_registry


__all__ = [
    "AdapterRegistry",
    "create_default_registry",
    "get_default_registry",
]
