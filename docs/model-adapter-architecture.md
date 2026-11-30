# Model Adapter Architecture

> **Status:** Implemented in Phase 3 (`metriva.adapters`).
> Supports in-memory models across `scikit-learn`, `XGBoost`, `LightGBM`, `PyTorch`, `TensorFlow/Keras`, `ONNX Runtime`, and custom adapters, plus safe non-deserializing artifact format inspection. Hardened artifact deserialization and sandboxed loading remain **planned** for future security phases.

---

## 1. Design Goals

ML frameworks expose incompatible APIs (`predict()`, `predict_proba()`, `forward()`, `InferenceSession.run()`, `DMatrix`). The MetrivaAI Adapter Layer (`metriva.adapters`) normalizes these differences behind one contract shared by future **CLI**, **Python SDK**, and **Web / Local Agent** interfaces:

```mermaid
flowchart LR
    CALLER["Core Engine / Future Interfaces<br/>(CLI · Python SDK · Local Agent)"]
    REG["AdapterRegistry (`metriva.adapters.registry`)"]
    DET["Framework & Artifact Inspection<br/>(`metriva.adapters.detection`)"]
    BASE["BaseModelAdapter & ModelCapabilities<br/>(`metriva.adapters.base`, `capabilities`)"]

    CALLER --> REG
    REG --> DET
    REG --> BASE
    BASE --> SK["SklearnAdapter"]
    BASE --> XGB["XGBoostAdapter"]
    BASE --> LGB["LightGBMAdapter"]
    BASE --> PT["PyTorchAdapter"]
    BASE --> TF["TensorFlowAdapter"]
    BASE --> ONNX["ONNXAdapter"]
    BASE --> CUST["CustomModelAdapter"]
```

---

## 2. Core Components

### `BaseModelAdapter` & `ModelAdapterProtocol` (`metriva.adapters.base`)
- Defines common lifecycle and inspection methods: `can_handle()`, `validate_model()`, `get_capabilities()`, `inspect_metadata()`, `predict()`, `predict_proba()`, `decision_function()`, `get_input_features()`, `get_output_info()`, `get_feature_importance()`, and `get_model_reference()`.
- Integrates directly with Phase 2 `ModelMetadata`, `FrameworkType`, `TaskType`, and `MetrivaError` subclasses (`AdapterError`, `ModelError`, `UnsupportedModelError`, `MissingDependencyError`).

### `ModelCapabilities` (`metriva.adapters.capabilities`)
Reports **runtime-inspected** tri-state capabilities (`True`, `False`, or `None` for unknown) across:
- `predict`, `predict_proba`, `decision_function`, `feature_importance`, `feature_names`, `metadata_inspection`, `batch_inference`, `serialization`, `native_loading`, plus extensible `custom_capabilities`.
- `get_capability(name)` returns `None` for unknown capability names without crashing.

### `AdapterRegistry` (`metriva.adapters.registry`)
- Manages registration, duplicate prevention (`AdapterRegistrationError`), removal, availability checks (`check_availability()`), automatic framework detection (`detect_adapter_class()`), and explicit adapter selection (`get_adapter(model, framework=..., adapter_name=...)`).
- Never relies on bare filenames or fragile class-name strings; inspects MRO package roots and `isinstance` checks against optional libraries.
- Raises `MissingDependencyError` with actionable `pip install 'metriva-ai[<extra>]'` instructions when a model belongs to a framework whose optional package is uninstalled.
- Raises `AdapterDetectionError` on ambiguous multi-adapter matches, prompting explicit selection.

### Safe Artifact Inspection (`metriva.adapters.detection.inspect_artifact`)
- Checks path validity, file existence, regular-file status, readability, size, extension, header magic bytes, candidate frameworks, and missing dependencies—**without** deserializing or executing any model artifact.
