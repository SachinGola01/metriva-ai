# Supported Frameworks & Optional Extras

MetrivaAI keeps its base installation lightweight (`pydantic>=2.0` only). Optional framework adapters are installed individually or together using extras in `pyproject.toml`:

| Framework | Extra | Required Package | Supported In-Memory Types | Verification Status (Phase 3) |
| --- | --- | --- | --- | --- |
| **Scikit-learn** | `metriva-ai[sklearn]` | `scikit-learn>=1.4` | Fitted estimators, classifiers, regressors, clusterers, `Pipeline` | **Verified with real fitted models** (`scikit-learn`) |
| **PyTorch** | `metriva-ai[pytorch]` (or `[torch]`) | `torch>=2.2` | `torch.nn.Module` | **Verified with real `torch.nn.Module`** |
| **ONNX Runtime** | `metriva-ai[onnx]` | `onnxruntime>=1.17` | `onnxruntime.InferenceSession` | **Verified with real `InferenceSession`** |
| **XGBoost** | `metriva-ai[xgboost]` | `xgboost>=2.0` | `XGBModel` estimators & `Booster` | Tested with mocked objects (optional package not installed in base env) |
| **LightGBM** | `metriva-ai[lightgbm]` | `lightgbm>=4.0` | `LGBMModel` estimators & `Booster` | Tested with mocked objects (optional package not installed in base env) |
| **TensorFlow / Keras** | `metriva-ai[tensorflow]` | `tensorflow>=2.15` | `tf.keras.Model` / `keras.Model` | Tested with mocked objects (optional package not installed in base env) |
| **Custom** | *(none)* | Standard Python | User subclasses of `CustomModelAdapter` / `BaseModelAdapter` | **Verified with custom adapter tests** |

Install all optional integrations together with:

```bash
pip install "metriva-ai[all]"
```

> **Capability Honesty:** `ModelCapabilities` inspects the **actual bound model instance** rather than assuming framework-wide support (for example, a `LinearRegression` or a `Pipeline` ending in `KMeans` reports `predict_proba=False`, and `PyTorchAdapter` reports `batch_inference=None` because `forward()` tensor semantics vary by model).
