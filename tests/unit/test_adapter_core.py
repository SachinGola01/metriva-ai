"""Unit tests for MetrivaAI universal adapter contracts, registry, detection, and artifacts."""

from __future__ import annotations

import builtins
import importlib.util
from pathlib import Path
from typing import Any, ClassVar

import pytest

from metriva.adapters import (
    AdapterDetectionError,
    AdapterRegistrationError,
    AdapterRegistry,
    ArtifactFormat,
    BaseModelAdapter,
    CustomModelAdapter,
    LightGBMAdapter,
    MissingDependencyError,
    ModelAdapterProtocol,
    ModelCapabilities,
    ONNXAdapter,
    PyTorchAdapter,
    TensorFlowAdapter,
    UnsupportedModelError,
    XGBoostAdapter,
    create_default_registry,
    detect_framework_hints_from_object,
    inspect_artifact,
)
from metriva.core.enums import FrameworkType
from metriva.core.models import ModelMetadata


class _DummyCustomPredictor:
    def __init__(self) -> None:
        self.feature_names_in_ = ["f1", "f2"]
        self.feature_importances_ = [0.7, 0.3]

    def predict(self, inputs: list[list[float]]) -> list[int]:
        return [1 if row[0] > 0 else 0 for row in inputs]


class _RegisteredCustomAdapter(CustomModelAdapter):
    adapter_name: ClassVar[str] = "dummy_custom"

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        return isinstance(model, _DummyCustomPredictor)


class _DuplicateSklearnAdapter(BaseModelAdapter):
    framework: ClassVar[FrameworkType] = FrameworkType.SCIKIT_LEARN
    adapter_name: ClassVar[str] = "sklearn"

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        return False

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities()

    def inspect_metadata(self) -> ModelMetadata:
        return ModelMetadata(model_name="dup", framework=self.framework)

    def predict(self, inputs: Any) -> Any:
        return inputs


@pytest.mark.unit
def test_model_capabilities_tri_state_and_unknown_handling() -> None:
    """Verify ModelCapabilities handles True, False, None, and unknown names safely."""
    caps = ModelCapabilities(
        predict=True,
        predict_proba=False,
        batch_inference=None,
        custom_capabilities={"onnx_dynamic_axes": True},
    )
    assert caps.is_supported("predict") is True
    assert caps.is_supported("predict_proba") is False
    assert caps.get_capability("batch_inference") is None
    assert caps.status_label("predict") == "supported"
    assert caps.status_label("predict_proba") == "unsupported"
    assert caps.status_label("batch_inference") == "unknown"

    # Unknown capability queries must return None without raising.
    assert caps.get_capability("non_existent_capability") is None
    assert caps.is_supported("non_existent_capability") is False
    assert caps.status_label("non_existent_capability") == "unknown"
    assert caps.get_capability("onnx_dynamic_axes") is True

    summary = caps.summary()
    assert summary["predict"] == "supported"
    assert summary["onnx_dynamic_axes"] == "supported"


@pytest.mark.unit
def test_adapter_registry_registration_lookup_and_duplicates() -> None:
    """Verify registration, duplicate rejection, overwrite, unregister, and availability."""
    registry = create_default_registry()
    frameworks = registry.list_supported_frameworks()
    assert FrameworkType.SCIKIT_LEARN in frameworks
    assert FrameworkType.XGBOOST in frameworks
    assert FrameworkType.LIGHTGBM in frameworks
    assert FrameworkType.PYTORCH in frameworks
    assert FrameworkType.TENSORFLOW in frameworks
    assert FrameworkType.ONNX in frameworks

    with pytest.raises(AdapterRegistrationError):
        registry.register(_DuplicateSklearnAdapter)

    registry.register(_DuplicateSklearnAdapter, overwrite=True)
    assert registry.get_adapter_class(FrameworkType.SCIKIT_LEARN) is _DuplicateSklearnAdapter

    registry.unregister(FrameworkType.SCIKIT_LEARN, "sklearn")
    with pytest.raises(UnsupportedModelError):
        registry.get_adapter_class(FrameworkType.SCIKIT_LEARN)


@pytest.mark.unit
def test_custom_adapter_registration_and_protocol() -> None:
    """Verify user-defined custom adapters work without modifying Core Engine."""
    registry = create_default_registry()
    registry.register(_RegisteredCustomAdapter)

    model = _DummyCustomPredictor()
    adapter = registry.get_adapter(model, model_ref="custom/model.bin")
    assert isinstance(adapter, _RegisteredCustomAdapter)
    assert isinstance(adapter, ModelAdapterProtocol)
    assert adapter.is_compatible_with(FrameworkType.CUSTOM)
    assert adapter.get_model_reference() == "custom/model.bin"

    caps = adapter.get_capabilities()
    assert caps.predict is True
    assert caps.predict_proba is False
    assert caps.decision_function is False
    assert caps.feature_names is True
    assert caps.feature_importance is True

    meta = adapter.inspect_metadata()
    assert meta.framework == FrameworkType.CUSTOM
    assert meta.input_features == ["f1", "f2"]
    assert adapter.predict([[1.0, 2.0], [-1.0, 0.5]]) == [1, 0]

    with pytest.raises(UnsupportedModelError):
        adapter.predict_proba([[1.0, 2.0]])


@pytest.mark.unit
def test_framework_detection_unsupported_and_ambiguous_models() -> None:
    """Verify unsupported models fail cleanly and ambiguous matches require selection."""

    class _UnknownModel:
        pass

    registry = create_default_registry()
    with pytest.raises(UnsupportedModelError):
        registry.get_adapter(_UnknownModel())

    class _AmbiguousAdapterA(CustomModelAdapter):
        framework: ClassVar[FrameworkType] = FrameworkType.CUSTOM
        adapter_name: ClassVar[str] = "custom_a"

        @classmethod
        def can_handle(cls, model: Any) -> bool:
            return isinstance(model, _DummyCustomPredictor)

    class _AmbiguousAdapterB(CustomModelAdapter):
        framework: ClassVar[FrameworkType] = FrameworkType.CUSTOM
        adapter_name: ClassVar[str] = "custom_b"

        @classmethod
        def can_handle(cls, model: Any) -> bool:
            return isinstance(model, _DummyCustomPredictor)

    ambiguous_registry = AdapterRegistry()
    ambiguous_registry.register(_AmbiguousAdapterA)
    ambiguous_registry.register(_AmbiguousAdapterB)

    model = _DummyCustomPredictor()
    with pytest.raises(AdapterDetectionError):
        ambiguous_registry.get_adapter(model)

    explicit = ambiguous_registry.get_adapter(
        model,
        framework=FrameworkType.CUSTOM,
        adapter_name="custom_b",
    )
    assert isinstance(explicit, _AmbiguousAdapterB)


@pytest.mark.unit
def test_missing_optional_dependency_detection_and_import_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing optional frameworks produce actionable errors without crashing."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    registry = create_default_registry()
    availability = registry.check_availability(FrameworkType.XGBOOST)
    assert availability["available"] is False
    assert availability["missing_dependencies"] == ["xgboost"]

    FakeXGB = type("XGBClassifier", (), {"__module__": "xgboost.sklearn"})
    fake_xgb = FakeXGB()
    assert detect_framework_hints_from_object(fake_xgb) == [FrameworkType.XGBOOST]

    with pytest.raises(MissingDependencyError) as exc_info:
        registry.get_adapter(fake_xgb)
    assert "xgboost" in str(exc_info.value).lower()


@pytest.mark.unit
def test_artifact_inspection_security_and_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify artifact inspection checks formats safely without deserializing."""
    missing = inspect_artifact(tmp_path / "does_not_exist.pkl")
    assert missing.exists is False
    assert missing.is_valid_for_inspection is False
    assert missing.errors

    directory_result = inspect_artifact(tmp_path)
    assert directory_result.exists is True
    assert directory_result.is_file is False
    assert directory_result.is_valid_for_inspection is False

    # Pickle opcode disguised with a .bin extension must be caught by header check.
    disguised = tmp_path / "model.bin"
    disguised.write_bytes(b"\x80\x04\x95\x0b\x00\x00\x00\x00\x00\x00\x00\x8c\x04evil")
    disguised_res = inspect_artifact(disguised)
    assert disguised_res.is_valid_for_inspection is True
    assert disguised_res.detected_format == ArtifactFormat.PICKLE
    assert disguised_res.requires_trust_opt_in is True
    assert disguised_res.is_safe_declarative_format is False

    # ZIP-based PyTorch checkpoint must warn and not trust ZIP blindly.
    pt_zip = tmp_path / "weights.pt"
    pt_zip.write_bytes(b"PK\x03\x04dummy-zip-payload")
    pt_res = inspect_artifact(pt_zip)
    assert pt_res.detected_format == ArtifactFormat.TORCH_CHECKPOINT
    assert pt_res.requires_trust_opt_in is True
    assert any("zip" in w.lower() for w in pt_res.warnings)

    # HDF5 magic header detection.
    h5_file = tmp_path / "model.bin"
    h5_file.write_bytes(b"\x89HDF\r\n\x1a\npayload")
    h5_res = inspect_artifact(h5_file)
    assert h5_res.detected_format == ArtifactFormat.HDF5
    assert FrameworkType.TENSORFLOW in h5_res.candidate_frameworks

    # Python source files are flagged and never executed.
    py_file = tmp_path / "arch.py"
    py_file.write_text("raise RuntimeError('should never execute')\n", encoding="utf-8")
    py_res = inspect_artifact(py_file)
    assert py_res.detected_format == ArtifactFormat.PYTHON_SOURCE
    assert py_res.requires_trust_opt_in is True

    # ONNX and safetensors are marked declarative, with non-boundary warning on ONNX.
    onnx_file = tmp_path / "net.onnx"
    onnx_file.write_bytes(b"\x08\x07\x12\x02ok")
    onnx_res = inspect_artifact(onnx_file)
    assert onnx_res.detected_format == ArtifactFormat.ONNX
    assert onnx_res.is_safe_declarative_format is True
    assert onnx_res.requires_trust_opt_in is False

    # Guard against accidental pickle.load or builtins.exec during inspection.
    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Deserialization/execution must never occur during inspection!")

    monkeypatch.setattr(builtins, "exec", _forbid)
    inspect_artifact(disguised)
    inspect_artifact(py_file)


@pytest.mark.unit
def test_mocked_optional_framework_adapters() -> None:
    """Validate XGBoost, LightGBM, TensorFlow, PyTorch, and ONNX adapter logic via mocks."""

    class _MockXGBEstimator:
        def __init__(self) -> None:
            self.classes_ = [0, 1]
            self.feature_names_in_ = ["a", "b"]
            self.feature_importances_ = [0.6, 0.4]

        def predict(self, inputs: Any) -> list[int]:
            return [1 for _ in inputs]

        def predict_proba(self, inputs: Any) -> list[list[float]]:
            return [[0.2, 0.8] for _ in inputs]

    xgb_adapter = XGBoostAdapter(_MockXGBEstimator())
    xgb_caps = xgb_adapter.get_capabilities()
    assert xgb_caps.predict is True
    assert xgb_caps.predict_proba is True
    assert xgb_caps.native_loading is True
    assert xgb_adapter.inspect_metadata().framework == FrameworkType.XGBOOST
    assert xgb_adapter.predict([[1, 2]]) == [1]
    assert xgb_adapter.predict_proba([[1, 2]]) == [[0.2, 0.8]]

    class _MockLGBMBooster:
        objective = "regression"

        def feature_name(self) -> list[str]:
            return ["f_x", "f_y"]

        def feature_importance(self) -> list[int]:
            return [5, 3]

        def predict(self, inputs: Any) -> list[float]:
            return [0.5 for _ in inputs]

    lgb_adapter = LightGBMAdapter(_MockLGBMBooster())
    lgb_caps = lgb_adapter.get_capabilities()
    assert lgb_caps.predict is True
    assert lgb_caps.predict_proba is False
    assert lgb_caps.feature_names is True
    assert lgb_adapter.inspect_metadata().input_features == ["f_x", "f_y"]
    assert lgb_adapter.predict([[1, 2]]) == [0.5]
    with pytest.raises(UnsupportedModelError):
        lgb_adapter.predict_proba([[1, 2]])

    class _MockKerasModel:
        def __init__(self) -> None:
            self.input_shape = (None, 4)
            self.output_shape = (None, 2)
            self.layers = [object(), object()]
            self.built = True

        def count_params(self) -> int:
            return 42

        def predict(self, inputs: Any) -> list[list[float]]:
            return [[0.1, 0.9] for _ in inputs]

    tf_adapter = TensorFlowAdapter(_MockKerasModel())
    tf_caps = tf_adapter.get_capabilities()
    assert tf_caps.predict is True
    assert tf_caps.predict_proba is False
    assert tf_caps.metadata_inspection is True
    tf_meta = tf_adapter.inspect_metadata()
    assert tf_meta.metadata["layer_count"] == 2
    assert tf_meta.metadata["total_parameters"] == 42
    assert tf_adapter.predict([[1, 2, 3, 4]]) == [[0.1, 0.9]]

    class _MockNodeArg:
        def __init__(self, name: str, shape: list[Any], type_str: str) -> None:
            self.name = name
            self.shape = shape
            self.type = type_str

    class _MockORTSession:
        def get_inputs(self) -> list[_MockNodeArg]:
            return [_MockNodeArg("x", [None, 2], "tensor(float)")]

        def get_outputs(self) -> list[_MockNodeArg]:
            return [_MockNodeArg("y", [None, 1], "tensor(float)")]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, output_names: Any, feed: dict[str, Any]) -> list[Any]:
            assert "x" in feed
            return [[[1.0]] for _ in range(1)]

    onnx_adapter = ONNXAdapter(_MockORTSession())
    onnx_caps = onnx_adapter.get_capabilities()
    assert onnx_caps.predict is True
    assert onnx_caps.feature_names is True
    assert onnx_caps.batch_inference is True
    assert onnx_caps.serialization is False
    assert onnx_caps.native_loading is True
    assert onnx_adapter.inspect_metadata().input_features == ["x"]
    assert onnx_adapter.predict([[1.0, 2.0]]) == [[1.0]]

    # PyTorchAdapter capability sanity on minimal callable check without importing torch.
    class _MockTorchLike:
        training = False

        def parameters(self) -> list[Any]:
            return []

        def named_modules(self) -> list[tuple[str, Any]]:
            return [("", self)]

        def __call__(self, x: Any) -> Any:
            return x

    pt_adapter = PyTorchAdapter(_MockTorchLike())
    pt_caps = pt_adapter.get_capabilities()
    assert pt_caps.predict is True
    assert pt_caps.batch_inference is None
    assert pt_caps.native_loading is False
