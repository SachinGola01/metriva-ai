"""Deterministic framework detection and safe artifact inspection."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from metriva.adapters.base import ArtifactFormat, ArtifactInspectionResult
from metriva.core.enums import FrameworkType
from metriva.core.exceptions import ValidationError
from metriva.core.validation import validate_path

_PICKLE_OPCODES = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
_ZIP_MAGIC = b"PK\x03\x04"
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"

_MODULE_FRAMEWORK_MAP: dict[str, tuple[FrameworkType, tuple[str, ...], str]] = {
    "sklearn": (FrameworkType.SCIKIT_LEARN, ("sklearn",), "sklearn"),
    "xgboost": (FrameworkType.XGBOOST, ("xgboost",), "xgboost"),
    "lightgbm": (FrameworkType.LIGHTGBM, ("lightgbm",), "lightgbm"),
    "torch": (FrameworkType.PYTORCH, ("torch",), "pytorch"),
    "tensorflow": (FrameworkType.TENSORFLOW, ("tensorflow",), "tensorflow"),
    "keras": (FrameworkType.TENSORFLOW, ("keras",), "tensorflow"),
    "onnxruntime": (FrameworkType.ONNX, ("onnxruntime",), "onnx"),
}

_EXTENSION_INFO: dict[
    str, tuple[ArtifactFormat, tuple[FrameworkType, ...], bool, bool]
] = {
    ".pkl": (
        ArtifactFormat.PICKLE,
        (FrameworkType.SCIKIT_LEARN, FrameworkType.XGBOOST, FrameworkType.LIGHTGBM),
        True,
        False,
    ),
    ".pickle": (
        ArtifactFormat.PICKLE,
        (FrameworkType.SCIKIT_LEARN, FrameworkType.XGBOOST, FrameworkType.LIGHTGBM),
        True,
        False,
    ),
    ".joblib": (
        ArtifactFormat.JOBLIB,
        (FrameworkType.SCIKIT_LEARN, FrameworkType.XGBOOST, FrameworkType.LIGHTGBM),
        True,
        False,
    ),
    ".onnx": (ArtifactFormat.ONNX, (FrameworkType.ONNX,), False, True),
    ".safetensors": (
        ArtifactFormat.SAFETENSORS,
        (FrameworkType.PYTORCH, FrameworkType.TENSORFLOW),
        False,
        True,
    ),
    ".pt": (ArtifactFormat.TORCH_CHECKPOINT, (FrameworkType.PYTORCH,), True, False),
    ".pth": (ArtifactFormat.TORCH_CHECKPOINT, (FrameworkType.PYTORCH,), True, False),
    ".keras": (ArtifactFormat.KERAS, (FrameworkType.TENSORFLOW,), True, False),
    ".h5": (ArtifactFormat.HDF5, (FrameworkType.TENSORFLOW,), True, False),
    ".hdf5": (ArtifactFormat.HDF5, (FrameworkType.TENSORFLOW,), True, False),
    ".ubj": (ArtifactFormat.XGBOOST_UBJ, (FrameworkType.XGBOOST,), False, True),
    ".json": (ArtifactFormat.XGBOOST_JSON, (FrameworkType.XGBOOST,), False, True),
    ".txt": (ArtifactFormat.LIGHTGBM_TEXT, (FrameworkType.LIGHTGBM,), False, True),
    ".py": (ArtifactFormat.PYTHON_SOURCE, (FrameworkType.CUSTOM,), True, False),
    ".zip": (ArtifactFormat.ZIP_ARCHIVE, (), True, False),
}

_FRAMEWORK_REQUIRED_PACKAGES: dict[FrameworkType, tuple[str, ...]] = {
    FrameworkType.SCIKIT_LEARN: ("sklearn",),
    FrameworkType.XGBOOST: ("xgboost",),
    FrameworkType.LIGHTGBM: ("lightgbm",),
    FrameworkType.PYTORCH: ("torch",),
    FrameworkType.TENSORFLOW: ("tensorflow",),
    FrameworkType.ONNX: ("onnxruntime",),
}


def detect_framework_hints_from_object(model: Any) -> list[FrameworkType]:
    """Identify candidate FrameworkTypes by inspecting a model's MRO package roots.

    This avoids fragile bare class-name string matching and does not rely on filenames.
    """
    if model is None:
        return []
    found: list[FrameworkType] = []
    seen: set[FrameworkType] = set()
    for cls in type(model).__mro__:
        module_name = getattr(cls, "__module__", "")
        root_pkg = module_name.split(".", 1)[0]
        entry = _MODULE_FRAMEWORK_MAP.get(root_pkg)
        if entry is not None:
            framework = entry[0]
            if framework not in seen:
                seen.add(framework)
                found.append(framework)
    return found


def missing_packages_for_framework(framework: FrameworkType) -> list[str]:
    """Return uninstalled package names required for a given FrameworkType."""
    packages = _FRAMEWORK_REQUIRED_PACKAGES.get(framework, ())
    return [pkg for pkg in packages if importlib.util.find_spec(pkg) is None]


def _read_magic_header(path: Path, size: int = 16) -> bytes:
    """Safely read at most ``size`` raw header bytes without deserializing."""
    with path.open("rb") as handle:
        return handle.read(size)


def inspect_artifact(artifact_path: str | Path) -> ArtifactInspectionResult:
    """Safely inspect a saved model artifact path without deserializing or executing it.

    Never unpickles files, never loads PyTorch/Keras/ONNX binaries, never executes
    Python source files, and never treats file extensions as a security boundary.
    """
    try:
        path = validate_path(artifact_path, field_name="artifact_path")
    except ValidationError as exc:
        return ArtifactInspectionResult(
            path=Path(str(artifact_path).strip() or "."),
            exists=False,
            is_file=False,
            readable=False,
            errors=[exc.message],
            is_valid_for_inspection=False,
        )

    extension = path.suffix.lower()
    exists = path.exists()
    is_file = path.is_file() if exists else False
    warnings: list[str] = []
    errors: list[str] = []

    if not exists:
        errors.append(f"Artifact path does not exist: {path}")
        return ArtifactInspectionResult(
            path=path,
            exists=False,
            is_file=False,
            readable=False,
            extension=extension,
            errors=errors,
            is_valid_for_inspection=False,
        )

    if not is_file:
        errors.append(f"Artifact path is not a regular file: {path}")
        return ArtifactInspectionResult(
            path=path,
            exists=True,
            is_file=False,
            readable=False,
            extension=extension,
            errors=errors,
            is_valid_for_inspection=False,
        )

    try:
        size_bytes = path.stat().st_size
        header = _read_magic_header(path)
        readable = True
    except OSError as exc:
        errors.append(f"Artifact file is not readable: {exc}")
        return ArtifactInspectionResult(
            path=path,
            exists=True,
            is_file=True,
            readable=False,
            extension=extension,
            errors=errors,
            is_valid_for_inspection=False,
        )

    ext_entry = _EXTENSION_INFO.get(extension)
    detected_format = ext_entry[0] if ext_entry else ArtifactFormat.UNKNOWN
    candidate_frameworks = list(ext_entry[1]) if ext_entry else []
    requires_trust = ext_entry[2] if ext_entry else True
    is_safe_declarative = ext_entry[3] if ext_entry else False

    # Inspect magic bytes without trusting extension alone.
    if header.startswith(_PICKLE_OPCODES):
        if detected_format not in (ArtifactFormat.PICKLE, ArtifactFormat.JOBLIB):
            warnings.append(
                f"File header matches Python pickle opcodes despite "
                f"'{extension or 'no'}' extension."
            )
            detected_format = ArtifactFormat.PICKLE
        requires_trust = True
        is_safe_declarative = False
    elif header.startswith(_ZIP_MAGIC):
        if detected_format == ArtifactFormat.UNKNOWN:
            detected_format = ArtifactFormat.ZIP_ARCHIVE
        requires_trust = True
        is_safe_declarative = False
        warnings.append(
            "ZIP-based model archives (e.g. .pt, .keras, .zip) are not assumed trustworthy "
            "and require explicit security validation before loading."
        )
    elif header.startswith(_HDF5_MAGIC):
        detected_format = ArtifactFormat.HDF5
        if FrameworkType.TENSORFLOW not in candidate_frameworks:
            candidate_frameworks.append(FrameworkType.TENSORFLOW)
        requires_trust = True
        is_safe_declarative = False

    if detected_format in (ArtifactFormat.PICKLE, ArtifactFormat.JOBLIB):
        warnings.append(
            "Pickle/joblib artifacts can execute arbitrary code upon deserialization and "
            "are never automatically unpickled during inspection."
        )
    elif detected_format == ArtifactFormat.TORCH_CHECKPOINT:
        warnings.append(
            "PyTorch checkpoint files may contain pickle payloads and are not loaded automatically."
        )
    elif detected_format == ArtifactFormat.PYTHON_SOURCE:
        warnings.append(
            "Python source files are never executed or imported by MetrivaAI artifact inspection."
        )
    elif detected_format == ArtifactFormat.ONNX:
        warnings.append(
            "Extension '.onnx' alone does not verify structural validity; runtime parsing "
            "requires explicit ONNX Runtime loading."
        )

    if size_bytes == 0:
        warnings.append("Artifact file is empty (0 bytes).")

    missing_deps: list[str] = []
    for fw in candidate_frameworks:
        for pkg in missing_packages_for_framework(fw):
            if pkg not in missing_deps:
                missing_deps.append(pkg)

    return ArtifactInspectionResult(
        path=path,
        exists=True,
        is_file=True,
        readable=readable,
        size_bytes=size_bytes,
        extension=extension,
        detected_format=detected_format,
        candidate_frameworks=candidate_frameworks,
        requires_trust_opt_in=requires_trust,
        is_safe_declarative_format=is_safe_declarative,
        missing_dependencies=missing_deps,
        warnings=warnings,
        errors=errors,
        is_valid_for_inspection=True,
    )


__all__ = [
    "detect_framework_hints_from_object",
    "inspect_artifact",
    "missing_packages_for_framework",
]
