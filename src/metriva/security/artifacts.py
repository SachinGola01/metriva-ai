"""Non-deserializing artifact security inspection and explicit trust gates."""

from __future__ import annotations

from pathlib import Path

from metriva.adapters import ArtifactInspectionResult, inspect_artifact
from metriva.core.exceptions import SecurityError


def inspect_and_authorize_artifact(
    artifact_path: Path,
    *,
    trust_model: bool = False,
    max_size_bytes: int | None = None,
) -> ArtifactInspectionResult:
    """Inspect a local artifact without executing it and enforce pickle/trust policies."""
    inspection = inspect_artifact(artifact_path)
    if not inspection.exists:
        raise SecurityError(
            f"Model artifact does not exist: '{artifact_path}'.",
            context={"path": str(artifact_path)},
        )
    if (
        max_size_bytes is not None
        and inspection.size_bytes is not None
        and inspection.size_bytes > max_size_bytes
    ):
        raise SecurityError(
            f"Model artifact exceeds limit ({inspection.size_bytes} > {max_size_bytes} bytes).",
            context={"size_bytes": inspection.size_bytes, "max_size_bytes": max_size_bytes},
        )
    if inspection.requires_trust_opt_in and not trust_model:
        raise SecurityError(
            f"Artifact '{artifact_path.name}' uses executable deserialization format "
            f"({inspection.detected_format.value}). Explicit trust confirmation "
            "(`trust_model=True`) is required before loading.",
            context={
                "format": inspection.detected_format.value,
                "requires_trust_opt_in": True,
            },
        )
    return inspection


__all__ = ["inspect_and_authorize_artifact"]
