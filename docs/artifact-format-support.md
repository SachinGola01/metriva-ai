# Artifact Format Support & Security Boundaries

> **Status:** Phase 3 provides **safe metadata and header inspection only** (`metriva.adapters.inspect_artifact`). Automatic model file deserialization is intentionally **not implemented** in Phase 3.

---

## 1. Inspection vs. Deserialization

MetrivaAI separates saved model handling into three distinct stages:

1. **Artifact Format Inspection** *(Implemented in Phase 3)* — Validates path, existence, regular-file status, readability, size, file extension, and magic header bytes (up to 16 bytes) without loading or executing the file.
2. **Security Policy & Sandboxed Loading** *(Planned)* — Enforces workspace bounds, checksums, trust opt-in, and subprocess/container isolation before any file is deserialized.
3. **Framework Deserialization** *(Planned)* — Loads verified artifacts into their corresponding framework adapter.

---

## 2. Recognized Formats & Security Posture

| Format | Extensions / Header | Candidate Frameworks | `is_safe_declarative_format` | `requires_trust_opt_in` |
| --- | --- | --- | --- | --- |
| Pickle | `.pkl`, `.pickle`, `\x80\x02`–`\x80\x05` | `scikit_learn`, `xgboost`, `lightgbm` | `False` | `True` |
| Joblib | `.joblib` | `scikit_learn`, `xgboost`, `lightgbm` | `False` | `True` |
| PyTorch Checkpoint | `.pt`, `.pth`, ZIP `PK\x03\x04` | `pytorch` | `False` | `True` |
| Keras / HDF5 | `.keras`, `.h5`, `.hdf5`, `\x89HDF` | `tensorflow` | `False` | `True` |
| ONNX | `.onnx` | `onnx` | `True` | `False` |
| Safetensors | `.safetensors` | `pytorch`, `tensorflow` | `True` | `False` |
| XGBoost Native | `.ubj`, `.json` | `xgboost` | `True` | `False` |
| LightGBM Native | `.txt` | `lightgbm` | `True` | `False` |
| Python Source | `.py` | `custom` | `False` | `True` |
| ZIP Archive | `.zip`, `PK\x03\x04` | *(unspecified)* | `False` | `True` |

---

## 3. Mandatory Security Boundaries

- **No Automatic Unpickling:** Pickle/joblib files can execute arbitrary Python code on load; `inspect_artifact()` never calls `pickle.load` or `joblib.load`.
- **No Arbitrary PyTorch Checkpoint Loading:** `.pt`/`.pth` files are not passed to `torch.load` during inspection.
- **No Code Execution:** Uploaded `.py` architecture files are never imported or executed.
- **No Blind Trust of Extensions or ZIPs:** Header bytes are inspected independently (e.g., pickle opcodes disguised under `.bin` are still flagged as `ArtifactFormat.PICKLE`), and file extensions are never treated as a security boundary.
