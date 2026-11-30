# Custom Adapter Guide

Developers can integrate proprietary or unsupported ML frameworks into MetrivaAI without modifying `metriva.core`.

## 1. Subclass `CustomModelAdapter` (or `BaseModelAdapter`)

```python
from typing import Any, ClassVar

from metriva.adapters import CustomModelAdapter, ModelCapabilities, create_default_registry
from metriva.core.enums import FrameworkType
from metriva.core.models import ModelMetadata


class MyCustomModel:
    def predict(self, inputs: list[list[float]]) -> list[int]:
        return [1 if row[0] > 0 else 0 for row in inputs]


class MyCustomAdapter(CustomModelAdapter):
    framework: ClassVar[FrameworkType] = FrameworkType.CUSTOM
    adapter_name: ClassVar[str] = "my_custom_framework"

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        return isinstance(model, MyCustomModel)

    def get_capabilities(self) -> ModelCapabilities:
        self.validate_model()
        return ModelCapabilities(
            predict=True,
            predict_proba=False,
            decision_function=False,
            feature_importance=False,
            feature_names=False,
            metadata_inspection=True,
            batch_inference=True,
            serialization=None,
            native_loading=False,
        )

    def inspect_metadata(self) -> ModelMetadata:
        self.validate_model()
        return ModelMetadata(
            model_name=self._default_model_name(),
            framework=self.framework,
            metadata={"adapter": self.adapter_name},
        )
```

## 2. Register with `AdapterRegistry`

```python
registry = create_default_registry()
registry.register(MyCustomAdapter)

adapter = registry.get_adapter(MyCustomModel())
predictions = adapter.predict([[1.5, -0.2]])
```

- Calling `registry.register(...)` with a duplicate `(framework, adapter_name)` raises `AdapterRegistrationError` unless `overwrite=True`.
- If multiple custom adapters match the same object, `registry.get_adapter(...)` raises `AdapterDetectionError`; pass `framework=FrameworkType.CUSTOM, adapter_name="..."` to disambiguate explicitly.
