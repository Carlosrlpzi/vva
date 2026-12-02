"""Configuration errors that must stop startup instead of degrading silently."""

from __future__ import annotations


class ConfigError(Exception):
    """Raised when a configuration file or cross-file invariant is invalid.

    Startup treats this as fatal: there is no warning-only path and no hot
    reload. A value that cannot be validated must not reach the pipeline.
    """
