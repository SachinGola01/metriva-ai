"""Production-ready local-first CLI layer for MetrivaAI (`metriva`).

Provides terminal commands for environment diagnostics, configuration, data quality
and leakage auditing, safe model inspection, evaluation, robustness, perturbation,
drift detection, explainability, unified auditing, and report exporting.
"""

from __future__ import annotations

from metriva.cli.exit_codes import EXIT_CODE_DESCRIPTIONS, ExitCode, exit_code_for_exception
from metriva.cli.main import app

__all__ = [
    "EXIT_CODE_DESCRIPTIONS",
    "ExitCode",
    "app",
    "exit_code_for_exception",
]
