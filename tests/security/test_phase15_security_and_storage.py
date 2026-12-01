"""Security and SQLite persistence tests for Phase 15."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from metriva.core.exceptions import SecurityError
from metriva.security import (
    EphemeralTokenManager,
    generate_session_token,
    hash_token,
    inspect_and_authorize_artifact,
    is_loopback_host,
    validate_agent_bind_host,
    validate_host_header,
    validate_origin_header,
    validate_scoped_path,
    validate_upload_filename,
    validate_upload_size,
    verify_token,
)
from metriva.storage import (
    JobLifecycleStatus,
    RegisteredAgentRecord,
    RegisteredDatasetRecord,
    RegisteredModelRecord,
    SQLiteMetadataRepository,
    WebAuditRecord,
    WebExecutionMode,
)


@pytest.mark.security
def test_token_hashing_expiry_and_revocation() -> None:
    mgr = EphemeralTokenManager(default_ttl_seconds=60)
    raw, rec = mgr.issue(agent_id="agent-1")
    assert raw != rec.token_hash
    assert len(rec.token_hash) == 64
    assert verify_token(raw, rec.token_hash) is True
    assert verify_token("wrong-token", rec.token_hash) is False

    authed = mgr.authenticate(raw)
    assert authed.agent_id == "agent-1"

    # Reject missing or invalid tokens
    with pytest.raises(SecurityError):
        mgr.authenticate(None)
    with pytest.raises(SecurityError):
        mgr.authenticate("forged-token")

    # Reject revoked token
    assert mgr.revoke_all(agent_id="agent-1") == 1
    with pytest.raises(SecurityError):
        mgr.authenticate(raw)

    # Expired token fails closed
    expired_hash = hash_token(generate_session_token())
    mgr.register_existing_hash(
        expired_hash,
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=5),
    )
    assert mgr.active_count() == 0


@pytest.mark.security
def test_scoped_paths_network_headers_and_uploads(tmp_path: Path) -> None:
    workspace = tmp_path / "approved"
    outside = tmp_path / "secret"
    workspace.mkdir()
    outside.mkdir()

    ok_file = workspace / "model.onnx"
    ok_file.write_bytes(b"onnx-placeholder")
    outside_file = outside / "escape.onnx"
    outside_file.write_bytes(b"secret")

    resolved = validate_scoped_path(
        "model.onnx", approved_roots=[workspace], must_exist=True, expect_file=True
    )
    assert resolved == ok_file.resolve()

    with pytest.raises(SecurityError):
        validate_scoped_path("../secret/escape.onnx", approved_roots=[workspace])
    with pytest.raises(SecurityError):
        validate_scoped_path(str(outside_file), approved_roots=[workspace])
    with pytest.raises(SecurityError):
        validate_scoped_path("bad\x00path.onnx", approved_roots=[workspace])

    # Upload filename & size checks
    assert validate_upload_filename("good-model.onnx") == "good-model.onnx"
    with pytest.raises(SecurityError):
        validate_upload_filename("../../evil.onnx")
    with pytest.raises(SecurityError):
        validate_upload_filename("malware.exe", allowed_extensions=frozenset({".onnx"}))
    with pytest.raises(SecurityError):
        validate_upload_size(2048, max_bytes=1024)

    # Loopback binding, Host DNS-rebinding & Origin CSRF checks
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("0.0.0.0") is False
    assert validate_agent_bind_host("127.0.0.1") == "127.0.0.1"
    with pytest.raises(SecurityError):
        validate_agent_bind_host("0.0.0.0")

    validate_host_header("127.0.0.1:8765")
    with pytest.raises(SecurityError):
        validate_host_header("evil.attacker.com:8765")

    validate_origin_header("http://localhost:5173")
    with pytest.raises(SecurityError):
        validate_origin_header("https://evil.example.com")

    # Pickle requires trust_model=True
    pkl = workspace / "clf.joblib"
    pkl.write_bytes(b"fake")
    with pytest.raises(SecurityError):
        inspect_and_authorize_artifact(pkl, trust_model=False)
    insp = inspect_and_authorize_artifact(pkl, trust_model=True)
    assert insp.requires_trust_opt_in is True


@pytest.mark.security
def test_sqlite_repository_crud_pagination_and_retention(tmp_path: Path) -> None:
    db_file = tmp_path / "metriva.db"
    repo = SQLiteMetadataRepository(db_file)
    try:
        m = RegisteredModelRecord(name="m1", domain="tabular", local_path=str(tmp_path / "m1.onnx"))
        d = RegisteredDatasetRecord(
            name="d1", domain="tabular", local_path=str(tmp_path / "d1.csv")
        )
        repo.save_model(m)
        repo.save_dataset(d)
        assert repo.get_model(m.model_id) is not None
        assert repo.get_dataset(d.dataset_id) is not None

        old_dt = datetime.now(timezone.utc) - timedelta(days=45)
        a_old = WebAuditRecord(
            model_id=m.model_id,
            model_name="old_model",
            dataset_id=d.dataset_id,
            status=JobLifecycleStatus.COMPLETED,
            health_score=80.0,
            created_at=old_dt,
        )
        a_new = WebAuditRecord(
            model_id=m.model_id,
            model_name="fresh_model",
            dataset_id=d.dataset_id,
            execution_mode=WebExecutionMode.LOCAL_FIRST,
            status=JobLifecycleStatus.FAILED,
            domain="nlp",
        )
        repo.save_audit(a_old)
        repo.save_audit(a_new)

        items, total = repo.list_audits(limit=1, offset=0, search="fresh")
        assert total == 1 and items[0].audit_id == a_new.audit_id

        # Token hash persisted without plaintext token
        tok_hash = hash_token("secret-token-value")
        ag = RegisteredAgentRecord(agent_id="a1", token_hash=tok_hash)
        repo.save_agent(ag)
        raw_db_text = db_file.read_bytes()
        assert b"secret-token-value" not in raw_db_text
        assert repo.get_latest_agent() is not None

        removed = repo.cleanup_retention(max_age_days=30)
        assert removed == 1
        assert repo.get_audit(a_old.audit_id) is None
        assert repo.get_audit(a_new.audit_id) is not None
    finally:
        repo.close()
