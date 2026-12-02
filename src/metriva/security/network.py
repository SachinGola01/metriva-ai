"""Loopback binding, Origin/CSRF protection, and DNS-rebinding Host guards."""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import urlparse

from metriva.core.exceptions import SecurityError

DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:8765",
    "http://127.0.0.1:8765",
    "http://testserver",
)

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _extract_host_without_port(host_header: str) -> str | None:
    raw = host_header.strip().lower()
    if not raw or any(ch.isspace() for ch in raw) or "@" in raw:
        return None
    if raw.startswith("["):
        if "]" not in raw:
            return None
        return raw.split("]", 1)[0] + "]"
    return raw.split(":", 1)[0]


def expand_loopback_origins(allowed_origins: Sequence[str]) -> list[str]:
    """Keep ``localhost`` and ``127.0.0.1`` origin entries symmetric per port."""
    expanded: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        norm = item.strip().rstrip("/").lower()
        if norm and norm not in seen:
            seen.add(norm)
            expanded.append(norm)

    for raw in allowed_origins:
        norm = raw.strip().rstrip("/").lower()
        if not norm:
            continue
        _add(norm)
        try:
            parsed = urlparse(norm)
            port = parsed.port
        except ValueError:
            continue
        if parsed.scheme in {"http", "https"} and parsed.hostname in {"localhost", "127.0.0.1"}:
            port_suffix = f":{port}" if port is not None else ""
            alt_host = "127.0.0.1" if parsed.hostname == "localhost" else "localhost"
            _add(f"{parsed.scheme}://{alt_host}{port_suffix}")
    return expanded


def is_loopback_host(host: str) -> bool:
    """Return True if host refers strictly to local loopback."""
    cleaned = host.strip().lower().strip("[]")
    if ":" in cleaned and cleaned not in {"::1"}:
        cleaned = cleaned.split(":", 1)[0]
    return cleaned in LOOPBACK_HOSTS


def validate_agent_bind_host(host: str, *, allow_non_loopback: bool = False) -> str:
    """Enforce loopback binding for the Local Agent by default."""
    cleaned = host.strip()
    if not cleaned:
        raise SecurityError("Bind host must not be empty.")
    if not allow_non_loopback and not is_loopback_host(cleaned):
        raise SecurityError(
            f"Refusing non-loopback Local Agent bind host '{cleaned}'. "
            "Local Agent must bind to 127.0.0.1 / localhost by default.",
            context={"host": cleaned},
        )
    return cleaned


def validate_host_header(
    host_header: str | None,
    *,
    allowed_hosts: Sequence[str] = ("localhost", "127.0.0.1", "[::1]", "testserver"),
) -> None:
    """Validate HTTP Host header against expected local hosts to stop DNS rebinding."""
    if not host_header:
        return
    raw = host_header.strip().lower()
    if any(ch.isspace() for ch in raw) or "@" in raw:
        raise SecurityError(
            "Malformed Host header rejected.",
            context={"host": raw},
        )
    hostname = raw.split("]", 1)[0] + "]" if raw.startswith("[") else raw.split(":", 1)[0]
    normalized_allowed = {h.strip().lower() for h in allowed_hosts}
    if hostname not in normalized_allowed:
        raise SecurityError(
            f"Rejected untrusted Host header '{hostname}' (DNS rebinding guard).",
            context={"host": hostname},
        )


def _is_trusted_loopback_cross_origin(
    *,
    origin_header: str | None,
    allowed_origins: Sequence[str] | None,
    host_header: str | None,
) -> bool:
    """Return True only for explicitly allowlisted local loopback Origin -> Host transitions."""
    if not origin_header or not allowed_origins:
        return False
    cleaned = origin_header.strip().rstrip("/").lower()
    if not cleaned or cleaned == "null" or any(ch.isspace() for ch in cleaned):
        return False
    try:
        parsed = urlparse(cleaned)
        _ = parsed.port
    except ValueError:
        return False
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        return False
    origin_host = (parsed.hostname or "").lower()
    if not is_loopback_host(origin_host):
        return False
    origin_norm = f"{parsed.scheme}://{parsed.netloc}"
    allowed_norm = set(expand_loopback_origins(allowed_origins))
    if origin_norm not in allowed_norm:
        return False
    if host_header is not None:
        target_host = _extract_host_without_port(host_header)
        if not target_host or not is_loopback_host(target_host):
            return False
    return True


def validate_sec_fetch_site(
    sec_fetch_site: str | None,
    method: str,
    *,
    origin_header: str | None = None,
    allowed_origins: Sequence[str] | None = None,
    host_header: str | None = None,
) -> None:
    """Block browser cross-site state-changing requests via Sec-Fetch-Site CSRF guard.

    Browsers treat ``localhost`` and ``127.0.0.1`` as separate sites and send
    ``Sec-Fetch-Site: cross-site`` on direct Local Agent uploads from ``http://localhost``.
    Only explicitly allowlisted loopback ``Origin`` -> loopback ``Host`` transitions may proceed.
    """
    if not sec_fetch_site:
        return
    if (
        method.upper() in {"POST", "PUT", "PATCH", "DELETE"}
        and sec_fetch_site.strip().lower() == "cross-site"
    ):
        if _is_trusted_loopback_cross_origin(
            origin_header=origin_header,
            allowed_origins=allowed_origins,
            host_header=host_header,
        ):
            return
        raise SecurityError(
            "Rejected cross-site mutation request (CSRF Sec-Fetch-Site guard).",
            context={"sec_fetch_site": sec_fetch_site, "method": method.upper()},
        )


def validate_origin_header(
    origin_header: str | None,
    *,
    allowed_origins: Sequence[str] = DEFAULT_ALLOWED_ORIGINS,
    allow_missing_origin: bool = True,
) -> None:
    """Validate browser Origin header against explicit local allowlist (CSRF guard)."""
    if origin_header is None or not origin_header.strip():
        if allow_missing_origin:
            return
        raise SecurityError("Missing Origin header for browser mutation request.")

    cleaned = origin_header.strip().rstrip("/").lower()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise SecurityError(
            "Malformed Origin header.",
            context={"origin": origin_header},
        )
    origin_norm = f"{parsed.scheme}://{parsed.netloc}"
    allowed_norm = {o.strip().rstrip("/").lower() for o in allowed_origins}
    if origin_norm not in allowed_norm:
        raise SecurityError(
            f"Rejected cross-origin request from untrusted Origin '{origin_norm}'.",
            context={"origin": origin_norm},
        )


__all__ = [
    "DEFAULT_ALLOWED_ORIGINS",
    "LOOPBACK_HOSTS",
    "expand_loopback_origins",
    "is_loopback_host",
    "validate_agent_bind_host",
    "validate_host_header",
    "validate_origin_header",
    "validate_sec_fetch_site",
]
