"""Security policies, path guards, network/CSRF protections, and token primitives."""

from __future__ import annotations

from metriva.security.artifacts import inspect_and_authorize_artifact
from metriva.security.network import (
    DEFAULT_ALLOWED_ORIGINS,
    LOOPBACK_HOSTS,
    expand_loopback_origins,
    is_loopback_host,
    validate_agent_bind_host,
    validate_host_header,
    validate_origin_header,
    validate_sec_fetch_site,
)
from metriva.security.paths import (
    ALLOWED_DATASET_EXTENSIONS,
    ALLOWED_MODEL_EXTENSIONS,
    normalize_approved_roots,
    validate_scoped_path,
    validate_upload_filename,
    validate_upload_size,
)
from metriva.security.tokens import (
    EphemeralTokenManager,
    TokenRecord,
    generate_session_token,
    hash_token,
    verify_token,
)

__all__ = [
    "ALLOWED_DATASET_EXTENSIONS",
    "ALLOWED_MODEL_EXTENSIONS",
    "DEFAULT_ALLOWED_ORIGINS",
    "LOOPBACK_HOSTS",
    "EphemeralTokenManager",
    "TokenRecord",
    "expand_loopback_origins",
    "generate_session_token",
    "hash_token",
    "inspect_and_authorize_artifact",
    "is_loopback_host",
    "normalize_approved_roots",
    "validate_agent_bind_host",
    "validate_host_header",
    "validate_origin_header",
    "validate_scoped_path",
    "validate_sec_fetch_site",
    "validate_upload_filename",
    "validate_upload_size",
    "verify_token",
]
