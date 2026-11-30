"""MetrivaAI: Local-first ML model evaluation, testing, recommendation, and optimization.

Phase 1 establishes the package layout and architectural boundaries across three
planned interfaces (CLI, Python SDK, and Web Platform) powered by a shared Core Engine.
Runtime evaluation, optimization, CLI, and Web features will be implemented in
subsequent development phases.
"""

from metriva._version import __version__, __version_info__

__all__ = ["__version__", "__version_info__"]
