# MetrivaAI Security Architecture

> **Status:** Security Architecture (`0.1.0` Implemented across `metriva.security`, `metriva.adapters`, `metriva.local_agent`, and `web/backend`). See [docs/local-first-security.md](local-first-security.md) for detailed Phase 15–16 HTTP/storage enforcement guarantees.

---

## 1. Local-First Security Principles

MetrivaAI treats models, datasets, and evaluation artifacts as sensitive assets:

1. **Data Residency by Default**: Evaluation, data-quality checks, explainability, and optimization run locally on the user's machine. Neither raw datasets nor model weights leave the local host during default workflows.
2. **Least Privilege & Explicit Workspace Scope**: Local jobs operate only within explicitly configured workspace directories and declared input/output paths.
3. **No Embedded Secrets**: MetrivaAI never hardcodes credentials, API keys, or tokens, and redacts sensitive environment values from logs and generated reports.
4. **Fail-Closed Validation**: Unrecognized formats, untrusted origins, invalid tokens, or path-traversal attempts must fail explicitly rather than falling back to permissive behavior.

---

## 2. Model-File & Deserialization Risks

Loading saved ML models is one of the highest-risk operations in any ML platform:

- **Arbitrary Code Execution via Pickle**: Formats based on Python `pickle` (including standard `.pkl`, `.joblib`, and default `torch.load` without `weights_only=True`) can execute arbitrary Python code upon deserialization.
- **Custom Layer / Lambda Execution**: Saved model formats containing serialized Python bytecode or custom code hooks (e.g., unsafe Keras `Lambda` layers or custom objects) introduce code-execution risk when auditing third-party models.
- **Oversized / Malformed Artifacts**: Malformed tensors, zip bombs, or unbounded model files can trigger memory exhaustion (DoS).

### Planned Controls (`metriva.security` & `metriva.adapters`)

1. **Format Risk Classification**: Distinguish inherently safer declarative/tensor formats (e.g., `ONNX`, `safetensors`) from code-executing formats (`pickle`, `joblib`).
2. **Explicit Opt-In for Unsafe Formats**: Loading `pickle`/`joblib` artifacts from untrusted sources will require explicit user confirmation (e.g., `--trust-model` / `trust_model=True`) with clear warnings; safer options like `weights_only=True` will be preferred where supported.
3. **Artifact Pre-Flight Checks**: Verify file existence, canonical path bounds, file size limits, and SHA-256 integrity hashes before loading.
4. **No Remote Auto-Fetch Without Consent**: Adapters must not silently download arbitrary remote model weights or code hubs during local audits unless explicitly instructed.

---

## 3. Execution Isolation Requirements

When evaluating or optimizing untrusted or experimental models:

1. **Subprocess Isolation**: Model loading and inference for risky or heavy frameworks should be isolated in dedicated worker subprocesses with bounded memory/CPU timeouts so crashes or OOM errors do not corrupt the orchestrator or Local Agent process.
2. **Optional Container / Sandbox Execution**: Future phases will support running untrusted model evaluations inside restricted OS sandboxes or containers with read-only dataset mounts and disabled outbound network access.
3. **Temporary Workspace Hygiene**: Intermediate optimization candidates and perturbed test datasets must be written to scoped temporary/run directories and cleaned up reliably across both Windows and Linux.

---

## 4. Browser-to-Local-Agent Security Requirements

Because the Web Platform runs in a browser and communicates with the **MetrivaAI Local Agent** (`metriva.local_agent`) on the user's machine, strict local-bridge defenses are mandatory to prevent Cross-Site Request Forgery (CSRF), DNS rebinding, and unauthorized local file access:

1. **Loopback-Only Binding**: Bind the Local Agent strictly to `127.0.0.1` / `localhost` by default—never `0.0.0.0` unless explicitly configured for a secured environment.
2. **Cryptographic Pairing / Session Authentication**: Require a short-lived, high-entropy bearer token generated at agent startup (or explicit pairing handshake) on every HTTP/WebSocket request.
3. **Strict CORS & `Origin` / `Host` Validation**: Reject requests whose `Origin` or `Host` headers do not match an explicit allowlist of trusted Web Platform origins (mitigating DNS rebinding and drive-by browser requests).
4. **Scoped Path Access (No Arbitrary Filesystem Browsing)**: The browser UI must never be allowed to pass arbitrary filesystem paths directly for unrestricted reading/writing; paths must be constrained to registered workspace roots and validated against symlink/path-traversal (`..`) escapes.
5. **Command Injection Prevention**: Local Agent job execution must invoke Core Engine APIs or parameterized subprocess arrays (`shell=False`)—never shell-interpolated command strings from browser inputs.
6. **Audit Trail**: Record local job submissions, model hashes, and termination status locally so users can inspect every action executed on their machine.
