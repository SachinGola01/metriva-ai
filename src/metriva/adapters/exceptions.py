"""Adapter-layer exceptions built on top of Phase 2 core exception contracts."""

from __future__ import annotations

from typing import Any

from metriva.core.exceptions import (
    AdapterError,
    ModelError,
    ModelLoadError,
    SecurityError,
    UnsupportedModelError,
)


class AdapterRegistrationError(AdapterError):
    """Raised when registering or resolving an adapter fails due to registry conflicts."""

    default_code = "METRIVA_ADAPTER_REGISTRATION_ERROR"


class AdapterDetectionError(AdapterError):
    """Raised when automatic framework detection is ambiguous or fails."""

    default_code = "METRIVA_ADAPTER_DETECTION_ERROR"


class MissingDependencyError(AdapterError):
    """Raised when an adapter requires an uninstalled optional ML framework."""

    default_code = "METRIVA_MISSING_DEPENDENCY_ERROR"

    def __init__(
        self,
        framework: str,
        missing_packages: list[str],
        *,
        install_extra: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        pkg_list = ", ".join(missing_packages)
        hint = (
            f" Install optional support with: pip install 'metriva-ai[{install_extra}]'"
            if install_extra
            else ""
        )
        message = (
            f"Optional dependency missing for framework '{framework}': {pkg_list}.{hint}"
        )
        context: dict[str, Any] = {
            "framework": framework,
            "missing_packages": missing_packages,
        }
        if install_extra is not None:
            context["install_extra"] = install_extra
        super().__init__(message, context=context, cause=cause)


__all__ = [
    "AdapterDetectionError",
    "AdapterError",
    "AdapterRegistrationError",
    "MissingDependencyError",
    "ModelError",
    "ModelLoadError",
    "SecurityError",
    "UnsupportedModelError",
]
