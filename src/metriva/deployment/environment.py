"""Safe offline artifact inspection and environment compatibility assessment."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path

from metriva._version import __version__
from metriva.adapters import inspect_artifact
from metriva.adapters.base import BaseModelAdapter
from metriva.benchmarking.profiler import capture_environment_snapshot
from metriva.benchmarking.results import EnvironmentSnapshot
from metriva.deployment.config import CompatibilityStatus
from metriva.deployment.results import (
    ArtifactAnalysisReport,
    EnvironmentCompatibilityReport,
)

_CORE_PACKAGES = ("numpy", "pydantic", "scipy", "scikit-learn")
_FRAMEWORK_PACKAGES: dict[str, tuple[str, ...]] = {
    "sklearn": ("scikit-learn", "joblib"),
    "scikit_learn": ("scikit-learn", "joblib"),
    "scikit-learn": ("scikit-learn", "joblib"),
    "xgboost": ("xgboost", "numpy"),
    "lightgbm": ("lightgbm", "numpy"),
    "catboost": ("catboost", "numpy"),
    "pytorch": ("torch", "numpy"),
    "torch": ("torch", "numpy"),
    "onnx": ("onnxruntime", "numpy"),
    "onnxruntime": ("onnxruntime", "numpy"),
}


def _compute_sha256_prefix(path: Path, length: int = 16) -> str | None:
    """Compute a truncated SHA-256 digest without loading or executing the artifact."""
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()[:length]
    except OSError:
        return None


def inspect_deployment_artifact(
    adapter: BaseModelAdapter,
    *,
    artifact_path: Path | None = None,
    compute_sha256: bool = True,
) -> ArtifactAnalysisReport:
    """Safely inspect model artifact metadata without arbitrary pickle deserialization."""
    resolved = artifact_path
    if resolved is None:
        meta_path = adapter.inspect_metadata().model_path
        if meta_path is not None:
            resolved = Path(meta_path)

    if resolved is None:
        return ArtifactAnalysisReport(
            available=False,
            missing_reason=(
                "Model was supplied in memory without an associated on-disk artifact path."
            ),
        )

    inspected = inspect_artifact(resolved)
    if not inspected.exists or not inspected.is_file:
        reason = (
            "; ".join(inspected.errors)
            if inspected.errors
            else f"Artifact path '{resolved}' does not exist as a readable file."
        )
        return ArtifactAnalysisReport(
            available=False,
            artifact_path=str(resolved),
            detected_format=inspected.detected_format.value,
            requires_trust_opt_in=inspected.requires_trust_opt_in,
            is_safe_declarative_format=inspected.is_safe_declarative_format,
            candidate_frameworks=list(inspected.candidate_frameworks),
            missing_reason=reason,
            warnings=list(inspected.warnings),
        )

    size_bytes = inspected.size_bytes
    size_mb = float(size_bytes / (1024.0 * 1024.0)) if size_bytes is not None else None
    sha_prefix = (
        _compute_sha256_prefix(resolved) if (compute_sha256 and inspected.readable) else None
    )

    return ArtifactAnalysisReport(
        available=True,
        artifact_path=str(resolved),
        detected_format=inspected.detected_format.value,
        size_bytes=size_bytes,
        size_mb=size_mb,
        sha256_prefix=sha_prefix,
        requires_trust_opt_in=inspected.requires_trust_opt_in,
        is_safe_declarative_format=inspected.is_safe_declarative_format,
        candidate_frameworks=list(inspected.candidate_frameworks),
        warnings=list(inspected.warnings),
    )


def _installed_version(pkg_name: str) -> str | None:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        spec = importlib.util.find_spec(pkg_name.replace("-", "_"))
        if spec is not None:
            return "installed (version metadata unavailable)"
        return None


def assess_environment_compatibility(
    adapter: BaseModelAdapter,
    *,
    snapshot: EnvironmentSnapshot | None = None,
    artifact: ArtifactAnalysisReport | None = None,
) -> EnvironmentCompatibilityReport:
    """Assess local offline environment compatibility with zero network or pip calls."""
    snap = snapshot if snapshot is not None else capture_environment_snapshot()
    meta = adapter.inspect_metadata()
    framework = (meta.framework or "unknown").strip().lower()
    adapter_name = type(adapter).__name__

    missing_required = list(adapter.missing_dependencies())
    candidates = list(_CORE_PACKAGES) + list(_FRAMEWORK_PACKAGES.get(framework, ()))
    installed_versions: dict[str, str] = {}
    for pkg in dict.fromkeys(candidates):
        ver = _installed_version(pkg)
        if ver is not None:
            installed_versions[pkg] = ver
        elif pkg in _FRAMEWORK_PACKAGES.get(framework, ()) and pkg not in missing_required:
            missing_required.append(pkg)

    warnings: list[str] = []
    if artifact is not None and artifact.requires_trust_opt_in is True:
        warnings.append(
            f"Artifact format '{artifact.detected_format}' uses pickle-based serialization "
            "and requires explicit trust opt-in in production deployments."
        )
    if framework in ("", "unknown", "custom"):
        warnings.append(
            "Model framework is custom/unknown; dependency compatibility could only be "
            "partially verified locally."
        )

    if missing_required:
        status = CompatibilityStatus.INCOMPATIBLE
        rationale = (
            f"Missing required runtime package(s) for '{framework}': "
            f"{', '.join(missing_required)}."
        )
    elif warnings:
        status = CompatibilityStatus.POTENTIALLY_COMPATIBLE
        rationale = (
            f"Core dependencies for '{framework}' are present locally, with warnings: "
            f"{warnings[0]}"
        )
    elif framework:
        status = CompatibilityStatus.COMPATIBLE
        rationale = (
            f"Offline check confirmed Python {snap.python_version} and required local "
            f"packages for '{framework}' are installed."
        )
    else:
        status = CompatibilityStatus.UNKNOWN
        rationale = "Environment compatibility could not be determined."

    return EnvironmentCompatibilityReport(
        environment=snap,
        metriva_version=__version__,
        framework=meta.framework or "unknown",
        adapter_name=adapter_name,
        installed_package_versions=installed_versions,
        missing_required_packages=missing_required,
        compatibility_status=status,
        compatibility_rationale=rationale,
        warnings=warnings,
    )


__all__ = ["assess_environment_compatibility", "inspect_deployment_artifact"]
