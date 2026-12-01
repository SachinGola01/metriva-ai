# MetrivaAI Local-First Security Architecture (`metriva.security`)

Phase 15 enforces defense-in-depth controls across the Local Agent (`127.0.0.1`), Web Backend (`/api/v1`), and SQLite persistence (`metriva.storage`):

1. **Loopback-Only Default Binding:** `LocalAgentConfig` enforces `is_loopback_host(host)` (`127.0.0.1`, `localhost`, `::1`) and refuses public interfaces (`0.0.0.0`) unless explicitly configured (`allow_non_loopback=True`).
2. **Short-Lived Cryptographic Tokens (Hash-Only Persistence):** Pairing exchanges a pairing secret in constant time (`hmac.compare_digest`) for an ephemeral bearer token (`secrets.token_urlsafe(32)`). Only the 64-char SHA-256 digest (`hash_token`) is stored in memory/SQLite — zero plaintext tokens are saved to disk or emitted in logs.
3. **DNS Rebinding & CSRF Defenses:** HTTP middleware validates `Host` headers against allowed local hosts (`localhost`, `127.0.0.1`, `[::1]`) and `Origin` headers against the explicit local `allowed_origins` list alongside scoped CORS.
4. **Workspace Path Containment:** `validate_scoped_path` rejects `..` traversal, null bytes, and paths resolving (including symlink resolution) outside configured `approved_directories`.
5. **Safe Deserialization Gate:** Safe declarative formats (`.onnx`) inspect and load without code execution; `.pkl`/`.joblib`/`.pt` files require explicit `trust_model=True` confirmation (`inspect_and_authorize_artifact`). Arbitrary Python evaluation from web requests is never permitted.
6. **Zero Silent Uploads & Zero Hidden Telemetry:** `default_execution_mode` is `local_first`, `allow_server_execution` defaults to `False`, `telemetry_enabled` defaults to `False`, and SQLite stores metadata/reports only (never raw dataset rows or model binaries).
