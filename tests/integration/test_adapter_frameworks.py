"""Integration tests against real optional ML frameworks when installed."""

from __future__ import annotations

from typing import Any

import pytest

from metriva.adapters import (
    ONNXAdapter,
    PyTorchAdapter,
    SklearnAdapter,
    create_default_registry,
)
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.exceptions import ModelError, UnsupportedModelError


def _build_minimal_onnx_identity_bytes() -> bytes:
    """Construct a minimal valid ONNX Identity graph without requiring the `onnx` package."""

    def varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def ld(field: int, payload: bytes) -> bytes:
        return varint((field << 3) | 2) + varint(len(payload)) + payload

    def vi(field: int, value: int) -> bytes:
        return varint((field << 3) | 0) + varint(value)

    def s(field: int, text: str) -> bytes:
        return ld(field, text.encode("utf-8"))

    shape = ld(1, vi(2, 1)) + ld(1, vi(2, 2))
    tensor_type = vi(1, 1) + ld(2, shape)
    type_proto = ld(1, tensor_type)
    x_info = s(1, "x") + ld(2, type_proto)
    y_info = s(1, "y") + ld(2, type_proto)
    node = s(1, "x") + s(2, "y") + s(4, "Identity")
    graph = ld(1, node) + s(2, "identity_graph") + ld(11, x_info) + ld(12, y_info)
    opset = ld(1, b"") + vi(2, 13)
    return vi(1, 7) + ld(7, graph) + ld(8, opset)


@pytest.mark.integration
def test_sklearn_fitted_classifier_regressor_and_pipeline() -> None:
    """Verify SklearnAdapter with real fitted classifier, regressor, and Pipeline."""
    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(40, 3)), columns=["age", "income", "score"])
    y_cls = (X["age"] + X["income"] > 0).astype(int)
    y_reg = 2.0 * X["age"] - 1.5 * X["score"] + 0.5

    registry = create_default_registry()

    # Unfitted estimator must fail validation.
    with pytest.raises(ModelError):
        registry.get_adapter(LogisticRegression())

    # Fitted classifier
    clf = LogisticRegression(random_state=42).fit(X, y_cls)
    clf_adapter = registry.get_adapter(clf)
    assert isinstance(clf_adapter, SklearnAdapter)
    clf_caps = clf_adapter.get_capabilities()
    assert clf_caps.predict is True
    assert clf_caps.predict_proba is True
    assert clf_caps.decision_function is True
    assert clf_caps.feature_importance is True
    assert clf_caps.feature_names is True
    clf_meta = clf_adapter.inspect_metadata()
    assert clf_meta.task_type == TaskType.BINARY_CLASSIFICATION
    assert clf_meta.input_features == ["age", "income", "score"]
    assert clf_adapter.predict(X.iloc[:5]).shape == (5,)
    assert clf_adapter.predict_proba(X.iloc[:5]).shape == (5, 2)
    assert clf_adapter.decision_function(X.iloc[:5]).shape == (5,)
    importance = clf_adapter.get_feature_importance()
    assert importance is not None
    assert set(importance.keys()) == {"age", "income", "score"}

    # Fitted regressor
    reg = LinearRegression().fit(X, y_reg)
    reg_adapter = registry.get_adapter(reg)
    reg_caps = reg_adapter.get_capabilities()
    assert reg_caps.predict is True
    assert reg_caps.predict_proba is False
    assert reg_caps.decision_function is False
    assert reg_adapter.inspect_metadata().task_type == TaskType.REGRESSION
    with pytest.raises(UnsupportedModelError):
        reg_adapter.predict_proba(X.iloc[:2])

    # Pipeline with clusterer (must accurately report predict_proba=False)
    pipe = Pipeline([("scaler", StandardScaler()), ("kmeans", KMeans(n_clusters=2, n_init=1))])
    pipe.fit(X)
    pipe_adapter = registry.get_adapter(pipe)
    pipe_caps = pipe_adapter.get_capabilities()
    assert pipe_caps.predict is True
    assert pipe_caps.predict_proba is False
    assert pipe_adapter.inspect_metadata().metadata["is_pipeline"] is True


@pytest.mark.integration
def test_pytorch_real_module_integration() -> None:
    """Verify PyTorchAdapter with a real torch.nn.Module."""
    torch = pytest.importorskip("torch")

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 2),
    )
    model.train()

    registry = create_default_registry()
    adapter = registry.get_adapter(model)
    assert isinstance(adapter, PyTorchAdapter)

    caps = adapter.get_capabilities()
    assert caps.predict is True
    assert caps.predict_proba is False
    assert caps.batch_inference is None

    meta = adapter.inspect_metadata()
    assert meta.framework == FrameworkType.PYTORCH
    assert meta.metadata["total_parameters"] == 58

    sample = [[1.0, 0.5, -0.5, 0.2]]
    out = adapter.predict(sample)
    assert tuple(out.shape) == (1, 2)
    # Training mode must be restored after inference.
    assert model.training is True


@pytest.mark.integration
def test_onnx_real_inference_session_integration() -> None:
    """Verify ONNXAdapter with a real onnxruntime.InferenceSession."""
    ort = pytest.importorskip("onnxruntime")
    np = pytest.importorskip("numpy")

    session = ort.InferenceSession(_build_minimal_onnx_identity_bytes())
    registry = create_default_registry()
    adapter = registry.get_adapter(session)
    assert isinstance(adapter, ONNXAdapter)

    caps = adapter.get_capabilities()
    assert caps.predict is True
    assert caps.feature_names is True
    assert caps.batch_inference is True
    assert caps.serialization is False
    assert caps.native_loading is True

    meta = adapter.inspect_metadata()
    assert meta.framework == FrameworkType.ONNX
    assert meta.input_features == ["x"]

    arr = np.array([[1.0, 2.0]], dtype=np.float32)
    out = adapter.predict(arr)
    assert np.allclose(out, arr)


@pytest.mark.integration
def test_xgboost_real_integration_when_installed() -> None:
    """Verify XGBoostAdapter with real XGBClassifier when xgboost is installed."""
    xgb = pytest.importorskip("xgboost")
    np = pytest.importorskip("numpy")

    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.1, 0.9], [0.9, 0.1]])
    y = np.array([0, 1, 0, 1])
    clf = xgb.XGBClassifier(n_estimators=2, max_depth=2, eval_metric="logloss").fit(X, y)

    registry = create_default_registry()
    adapter = registry.get_adapter(clf)
    assert adapter.inspect_metadata().framework == FrameworkType.XGBOOST
    assert adapter.get_capabilities().predict_proba is True
    assert len(adapter.predict(X)) == 4


@pytest.mark.integration
def test_lightgbm_real_integration_when_installed() -> None:
    """Verify LightGBMAdapter with real LGBMClassifier when lightgbm is installed."""
    lgb = pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")

    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.1, 0.9], [0.9, 0.1]])
    y = np.array([0, 1, 0, 1])
    clf = lgb.LGBMClassifier(n_estimators=2, min_child_samples=1, verbose=-1).fit(X, y)

    registry = create_default_registry()
    adapter = registry.get_adapter(clf)
    assert adapter.inspect_metadata().framework == FrameworkType.LIGHTGBM
    assert adapter.get_capabilities().predict_proba is True
    assert len(adapter.predict(X)) == 4


@pytest.mark.integration
def test_tensorflow_real_integration_when_installed() -> None:
    """Verify TensorFlowAdapter with real Keras model when tensorflow is installed."""
    tf = pytest.importorskip("tensorflow")
    np = pytest.importorskip("numpy")

    model: Any = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    registry = create_default_registry()
    adapter = registry.get_adapter(model)
    assert adapter.inspect_metadata().framework == FrameworkType.TENSORFLOW
    assert adapter.get_capabilities().predict is True
    out = adapter.predict(np.array([[1.0, 2.0]], dtype="float32"))
    assert out.shape == (1, 1)
