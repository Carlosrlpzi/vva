"""Startup validation of every YAML file and cross-file invariants (card C1)."""

from __future__ import annotations

from vva_app.config.errors import ConfigError
from vva_app.config.models import (
    AppConfig,
    CameraProfile,
    ConfigModel,
    DetectorConfig,
    EventsConfig,
    NotifyConfig,
    ObservabilityConfig,
    PixelBudgetSettings,
    SiteConfig,
    TrackerConfig,
)
from vva_app.config.pixel_budget import load_pixel_budget_config
from vva_app.config.site import (
    DEFAULT_CONFIGS_DIR,
    DEFAULT_SITE_DIR,
    ConfigHashes,
    StartupConfig,
    hash_config,
    hash_defaults,
    hash_site,
    load_config,
    load_defaults,
    load_site,
    load_startup_config,
    merge_overrides,
)
from vva_app.config.validate import (
    check_overrides,
    load_camera_profile,
    validate_config,
    validate_site,
)

__all__ = [
    "DEFAULT_CONFIGS_DIR",
    "DEFAULT_SITE_DIR",
    "AppConfig",
    "CameraProfile",
    "ConfigError",
    "ConfigHashes",
    "ConfigModel",
    "DetectorConfig",
    "EventsConfig",
    "NotifyConfig",
    "ObservabilityConfig",
    "PixelBudgetSettings",
    "SiteConfig",
    "StartupConfig",
    "TrackerConfig",
    "check_overrides",
    "hash_config",
    "hash_defaults",
    "hash_site",
    "load_camera_profile",
    "load_config",
    "load_defaults",
    "load_pixel_budget_config",
    "load_site",
    "load_startup_config",
    "merge_overrides",
    "validate_config",
    "validate_site",
]
