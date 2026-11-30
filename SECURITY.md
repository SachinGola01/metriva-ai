# Security Policy

## Overview

MetrivaAI is designed with a **local-first** architecture: model evaluation, dataset processing, and optimization experiments are intended to run on the user's own machine by default rather than uploading proprietary models or sensitive datasets to third-party servers.

Because machine learning toolkits frequently interact with serialized model files, arbitrary datasets, and local execution agents, security is a foundational architectural concern from Phase 1 onward.

## Reporting a Vulnerability

If you discover a security vulnerability in MetrivaAI:

1. **Do not** open a public GitHub issue with exploit details.
2. Report the issue privately to the repository maintainer via GitHub Security Advisories (once enabled) or direct contact with `@SachinGola01`.
3. Include a clear description of the vulnerability, affected component/version, reproduction steps, and potential impact.

## Supported Versions

MetrivaAI is currently in **Phase 1 (Pre-Alpha Foundation)**. No production releases have been published yet.

| Version | Status | Supported |
| --- | --- | --- |
| `0.1.0-dev` (Phase 1) | Foundation only | Active development (`main`) |

## Security Architecture Reference

For detailed threat models, model-file deserialization risks, execution isolation requirements, and browser-to-local-agent security controls, see [docs/security.md](docs/security.md).
