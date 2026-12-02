"""Loader for the ``pixel_budget`` defaults block.

The pure calculator lives in :mod:`vva_app.tools.pixel_budget` and performs no
I/O. This module owns the YAML read, the strict shape check and the conversion
to the calculator's frozen :class:`~vva_app.tools.pixel_budget.PixelBudgetConfig`.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from vva_app.config.errors import ConfigError
from vva_app.config.models import PixelBudgetSettings
from vva_app.config.yaml_loader import load_yaml_mapping
from vva_app.tools.pixel_budget import PixelBudgetConfig


def load_pixel_budget_config(path: Path) -> PixelBudgetConfig:
    """Read ``pixel_budget.yaml`` and return the validated ``h_min_px`` threshold.

    Args:
        path: YAML file to read.

    Raises:
        ConfigError: If the file cannot be read, is not valid YAML, does not
            contain exactly one top-level ``pixel_budget`` mapping, or the block
            fails the typed schema.

    """
    document = load_yaml_mapping(path)
    if set(document) != {"pixel_budget"}:
        raise ConfigError(f"{path}: expected exactly one top-level 'pixel_budget' mapping")
    block = document["pixel_budget"]
    if not isinstance(block, dict):
        raise ConfigError(f"{path}: 'pixel_budget' must be a mapping")
    try:
        settings = PixelBudgetSettings.model_validate(block)
    except ValidationError as exc:
        raise ConfigError(f"{path}: invalid pixel budget config: {exc}") from exc
    return PixelBudgetConfig(h_min_px=settings.h_min_px)
