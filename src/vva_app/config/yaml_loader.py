"""Strict YAML loading shared by every configuration file.

The project uses ``yaml.safe_load`` everywhere, but safe loading alone still
silently keeps the last value when a mapping repeats a key. A duplicated key is
exactly the kind of drift the startup validator exists to catch, so every config
read goes through :func:`load_yaml_mapping`, which rejects duplicates.
"""

from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path
from typing import Any, cast

import yaml

from vva_app.config.errors import ConfigError


class _DuplicateKeyError(ValueError):
    """Raised by :class:`_UniqueKeyLoader` when a mapping key repeats."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that rejects a repeated mapping key instead of keeping the last."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        """Build one mapping after rejecting any duplicate key it contains."""
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in seen
            except TypeError:
                # Let SafeConstructor report an unhashable key in its own words.
                return super().construct_mapping(node, deep=deep)
            if duplicate:
                raise _DuplicateKeyError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read one YAML file and require its top-level document to be a mapping.

    Args:
        path: File to read.

    Returns:
        The top-level mapping.

    Raises:
        ConfigError: If the file cannot be read, is not valid YAML, repeats a
            key, or its top-level document is not a mapping.

    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    try:
        document = yaml.load(raw, Loader=_UniqueKeyLoader)
    except _DuplicateKeyError as exc:
        raise ConfigError(f"invalid config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in config {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f"config {path} must contain a mapping, got {type(document).__name__}")
    return cast(dict[str, Any], document)
