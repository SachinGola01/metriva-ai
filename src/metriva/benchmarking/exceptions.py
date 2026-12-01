"""Typed exceptions raised by the MetrivaAI Benchmarking Engine."""

from __future__ import annotations

from metriva.core.exceptions import MetrivaError


class BenchmarkError(MetrivaError):
    """Raised when computational performance benchmarking fails."""

    error_code = "METRIVA_BENCHMARK_ERROR"
