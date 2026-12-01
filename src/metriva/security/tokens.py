"""Cryptographic short-lived token generation, hashing, and constant-time verification."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from threading import Lock
from uuid import uuid4

from pydantic import Field

from metriva.core.exceptions import SecurityError
from metriva.core.models import MetrivaDomainModel


def generate_session_token(num_bytes: int = 32) -> str:
    """Generate a high-entropy URL-safe session/pairing token."""
    if num_bytes < 16:
        raise SecurityError("Token entropy must be at least 16 bytes.")
    return secrets.token_urlsafe(num_bytes)


def hash_token(token: str) -> str:
    """Return a SHA-256 hex digest of a token so plaintext tokens are never stored."""
    if not isinstance(token, str) or not token.strip():
        raise SecurityError("Authentication token must be a non-empty string.")
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_token(candidate: str, expected_hash: str) -> bool:
    """Verify a candidate token against a SHA-256 hash using constant-time comparison."""
    if not isinstance(candidate, str) or not candidate.strip():
        return False
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        return False
    candidate_hash = hashlib.sha256(candidate.encode("utf-8")).hexdigest()
    return hmac.compare_digest(candidate_hash, expected_hash)


class TokenRecord(MetrivaDomainModel):
    """Non-secret metadata for an issued pairing/bearer token (stores hash only)."""

    token_id: str = Field(default_factory=lambda: str(uuid4()))
    token_hash: str
    agent_id: str | None = None
    scopes: list[str] = Field(default_factory=lambda: ["agent:execute"])
    issued_at: datetime
    expires_at: datetime
    revoked: bool = False


class EphemeralTokenManager:
    """Thread-safe short-lived pairing and session token manager (hash-only storage)."""

    def __init__(self, *, default_ttl_seconds: int = 3600) -> None:
        if default_ttl_seconds < 30:
            raise SecurityError("Token TTL must be at least 30 seconds.")
        self.default_ttl_seconds = default_ttl_seconds
        self._records: dict[str, TokenRecord] = {}
        self._lock = Lock()

    def issue(
        self,
        *,
        agent_id: str | None = None,
        ttl_seconds: int | None = None,
        scopes: list[str] | None = None,
    ) -> tuple[str, TokenRecord]:
        """Issue a new ephemeral bearer token and store only its SHA-256 hash."""
        raw_token = generate_session_token()
        digest = hash_token(raw_token)
        now = datetime.now(timezone.utc)
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds
        if ttl < 1:
            raise SecurityError("Token TTL must be positive.")
        record = TokenRecord(
            token_hash=digest,
            agent_id=agent_id,
            scopes=list(scopes or ["agent:execute"]),
            issued_at=now,
            expires_at=now + timedelta(seconds=ttl),
        )
        with self._lock:
            self._prune_expired_locked(now)
            self._records[digest] = record
        return raw_token, record

    def register_existing_hash(
        self,
        token_hash: str,
        *,
        agent_id: str | None = None,
        expires_at: datetime | None = None,
        scopes: list[str] | None = None,
    ) -> TokenRecord:
        """Register an externally created SHA-256 token hash without storing plaintext."""
        now = datetime.now(timezone.utc)
        exp = expires_at or (now + timedelta(seconds=self.default_ttl_seconds))
        record = TokenRecord(
            token_hash=token_hash,
            agent_id=agent_id,
            scopes=list(scopes or ["agent:execute"]),
            issued_at=now,
            expires_at=exp,
        )
        with self._lock:
            self._prune_expired_locked(now)
            self._records[token_hash] = record
        return record

    def authenticate(self, bearer_token: str | None) -> TokenRecord:
        """Validate a presented bearer token and enforce expiry and revocation."""
        if not bearer_token or not isinstance(bearer_token, str):
            raise SecurityError(
                "Missing authentication bearer token.",
                context={"reason": "missing_token"},
            )
        cleaned = bearer_token.strip()
        if not cleaned:
            raise SecurityError("Empty authentication token.", context={"reason": "empty_token"})
        candidate_hash = hash_token(cleaned)
        now = datetime.now(timezone.utc)
        with self._lock:
            self._prune_expired_locked(now)
            matched: TokenRecord | None = None
            for digest, rec in self._records.items():
                if hmac.compare_digest(candidate_hash, digest):
                    matched = rec
                    break
            if matched is None:
                raise SecurityError(
                    "Invalid or expired Local Agent authentication token.",
                    context={"reason": "invalid_or_expired"},
                )
            if matched.revoked or matched.expires_at <= now:
                raise SecurityError(
                    "Authentication token has been revoked or expired.",
                    context={"token_id": matched.token_id},
                )
            return matched

    def revoke_all(self, *, agent_id: str | None = None) -> int:
        """Revoke all active tokens or those belonging to a specific agent."""
        count = 0
        with self._lock:
            for digest, rec in list(self._records.items()):
                if agent_id is None or rec.agent_id == agent_id:
                    self._records[digest] = rec.model_copy(update={"revoked": True})
                    count += 1
        return count

    def active_count(self) -> int:
        """Return count of non-revoked, unexpired token records."""
        now = datetime.now(timezone.utc)
        with self._lock:
            self._prune_expired_locked(now)
            return sum(1 for rec in self._records.values() if not rec.revoked)

    def _prune_expired_locked(self, now: datetime) -> None:
        expired = [k for k, rec in self._records.items() if rec.expires_at <= now]
        for key in expired:
            self._records.pop(key, None)


__all__ = [
    "EphemeralTokenManager",
    "TokenRecord",
    "generate_session_token",
    "hash_token",
    "verify_token",
]
