# ADR-001: Three Product Interfaces Sharing One Core Engine

- **Status:** Accepted
- **Date:** 2026-11-30
- **Phase:** Phase 1 — Project Foundation & Architecture

---

## Context

MetrivaAI aims to serve three distinct developer workflows:

1. **CLI (`metriva`)**: Zero-code terminal auditing and optimization of saved model artifacts.
2. **Python SDK (`import metriva`)**: Programmatic integration inside Python training scripts, notebooks, and automated CI test suites.
3. **Web Platform (`web/frontend` + `web/backend`)**: Browser-based visual exploration of evaluation results, AI diagnoses, and optimization experiments, executed locally via the **MetrivaAI Local Agent**.

Implementing separate evaluation, robustness, drift, AI diagnosis, or optimization logic inside each interface would quickly lead to diverging metric definitions, inconsistent security checks, duplicated bugs, and incompatible report schemas.

---

## Decision

MetrivaAI will implement **one shared Core Engine (`metriva.core` plus domain engines)** that owns all canonical domain schemas, pipeline orchestration, security validation, model adapters, analytical checks, AI engines, reporting, and local storage.

All three interfaces act strictly as **thin adapters/presenters** over the Core Engine:

- **CLI** parses terminal arguments/config files -> invokes Core Engine -> formats terminal output.
- **Python SDK** normalizes in-memory or file-based Python inputs -> invokes Core Engine -> returns typed Python result objects.
- **Web Platform** submits requests through the Web Backend to an authenticated **MetrivaAI Local Agent** (`metriva.local_agent`) -> invokes Core Engine locally -> streams structured results back to the browser UI.

---

## Alternatives Considered

1. **Separate Backend Service Engine vs. Standalone CLI/SDK Libraries**: Maintaining an independent backend evaluator for the Web Platform while keeping a separate lightweight CLI/SDK library was rejected because metric calculations, optimization validation rules, and report schemas would drift apart over time.
2. **Cloud-First Server Execution for Web Platform**: Uploading user models and datasets directly to remote servers for evaluation was rejected because it violates MetrivaAI's **local-first** principle and introduces severe intellectual-property and data-privacy barriers.

---

## Consequences

### Positive
- **Behavioral Consistency**: A model audit run via CLI, Python SDK, or Web UI produces identical metrics, security checks, AI diagnoses, and report formats.
- **Reduced Maintenance & Higher Testability**: Core analytical and optimization logic is tested once in depth rather than three times across separate codebases.
- **Local-First Security Alignment**: Routing Web Platform jobs through the Local Agent into the same Core Engine keeps sensitive models and datasets on the user's hardware.

### Trade-Offs & Constraints
- **Strict Layering Discipline**: Interface layers (`cli`, `sdk`, `local_agent`, `web`) must not bypass Core Engine contracts or embed domain calculations.
- **Serializability of Core Contracts**: Core Engine inputs and outputs must be cleanly representable as structured schemas (serializable to JSON) so the Local Agent and Web Platform can exchange them seamlessly.
- **Lightweight Base Packaging**: Core Engine packages must avoid hard dependencies on heavy UI or ML frameworks so CLI/SDK installations stay lean.
