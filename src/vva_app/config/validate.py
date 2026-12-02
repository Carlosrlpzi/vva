"""Startup validation of the defaults and site layers (card C1, guide §1.18/§1.19).

The startup order is fixed:

1. :func:`validate_site` inspects the two raw layers, because only there can it
   tell what a site *asked* to change.
2. :func:`vva_app.config.site.load_config` merges the allowed overrides and
   validates the resulting typed models.
3. :func:`validate_config` checks the merged result, because that is what will
   actually run.

Every failure raises :class:`ConfigError`. There is no warning-only path and
no hot reload: a configuration change takes effect after a restart.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from vva_app.config.errors import ConfigError
from vva_app.config.models import AppConfig, CameraProfile
from vva_app.config.yaml_loader import load_yaml_mapping

SITE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,31}$")
CAMERA_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
PLACEHOLDER = re.compile(r"<[^>]+>")
ASPECT_CORRECTION = frozenset({"none", "square_pixels"})
# Values that start with "/" but are URL routes, not filesystem paths.
# Exempting by key keeps the rule fail-closed for any NEW absolute path.
NON_FS_KEYS = frozenset({"observability.metrics_endpoint"})


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    """Return ``value`` as a mapping or raise a named ``ConfigError``."""
    if not isinstance(value, Mapping):
        raise ConfigError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _iter_keys(mapping: Mapping[str, Any], prefix: str = "") -> Iterator[str]:
    """Yield leaf paths such as ``tracker.min_iou_match``."""
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _iter_keys(value, f"{path}.")
        else:
            yield path


def _iter_items(mapping: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, object]]:
    """Yield ``(leaf path, scalar)`` pairs; list elements share the list's path."""
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _iter_items(value, f"{path}.")
        elif isinstance(value, list):
            yield from ((path, item) for item in value if not isinstance(item, (dict, list)))
        else:
            yield path, value


def _leaf(mapping: Mapping[str, Any], dotted: str) -> object:
    """Return the value at a dotted path or raise a named ``ConfigError``."""
    current: object = mapping
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ConfigError(f"missing configuration key: {dotted}")
        current = current[part]
    return current


def _overridable(defaults: Mapping[str, Any]) -> set[str]:
    """Return the keys each defaults block declares as ``site_overridable``."""
    result: set[str] = set()
    for section, block in defaults.items():
        if not isinstance(block, Mapping):
            continue
        declared = block.get("site_overridable", [])
        if not isinstance(declared, list) or not all(isinstance(key, str) for key in declared):
            raise ConfigError(f"{section}.site_overridable must be a list of strings")
        for key in declared:
            if key not in block:
                raise ConfigError(f"{section}.site_overridable names unknown key {key!r}")
            result.add(f"{section}.{key}")
    return result


def _same_type(default: object, value: object) -> bool:
    """Return whether ``value`` has the same scalar type as ``default``."""
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return type(value) is type(default)


def _check_overrides(defaults: Mapping[str, Any], site: Mapping[str, Any]) -> list[str]:
    """Reject unknown, non-overridable and wrongly typed site overrides."""
    overrides = _require_mapping(site.get("overrides", {}), "site.overrides")
    requested = set(_iter_keys(overrides))
    unknown = sorted(requested - set(_iter_keys(defaults)))
    if unknown:
        raise ConfigError(f"site overrides unknown keys: {unknown}")
    locked = sorted(requested - _overridable(defaults))
    if locked:
        raise ConfigError(f"site overrides keys that are not site_overridable: {locked}")
    for key in sorted(requested):
        default, value = _leaf(defaults, key), _leaf(overrides, key)
        if not _same_type(default, value):
            raise ConfigError(f"site override {key}: expected {type(default).__name__}, got {type(value).__name__}")
    return sorted(requested)


def check_overrides(defaults: Mapping[str, Any], site: Mapping[str, Any]) -> list[str]:
    """Public alias used by the loader before it applies ``site.overrides``."""
    return _check_overrides(defaults, site)


def _check_no_absolute_paths(defaults: Mapping[str, Any]) -> None:
    """Reject absolute paths in defaults; only the site layer knows its disks."""
    bad = [
        f"{key}={value}"
        for key, value in _iter_items(defaults)
        if isinstance(value, str) and key not in NON_FS_KEYS and Path(value).is_absolute()
    ]
    if bad:
        raise ConfigError(f"absolute paths belong in site.yaml, not in configs/: {bad}")


def _check_no_placeholders(data: Mapping[str, Any], source: str) -> None:
    """Reject unresolved ``<...>`` placeholders anywhere in a configuration layer."""
    bad = sorted(key for key, value in _iter_items(data) if isinstance(value, str) and PLACEHOLDER.search(value))
    if bad:
        raise ConfigError(f"unfilled <...> placeholder in {source}: {bad}")


def _check_camera_ids(site: Mapping[str, Any]) -> None:
    """Reject empty, malformed, unsafe or duplicate camera ids."""
    ids = site.get("cameras")
    if not isinstance(ids, list) or not ids:
        raise ConfigError("site.cameras must be a non-empty list of camera ids")
    bad = sorted(
        str(camera_id) for camera_id in ids if not isinstance(camera_id, str) or not CAMERA_ID.match(camera_id)
    )
    if bad:
        raise ConfigError(f"camera ids must match {CAMERA_ID.pattern}: {bad}")
    duplicates = sorted({camera_id for camera_id in ids if ids.count(camera_id) > 1})
    if duplicates:
        raise ConfigError(f"duplicate camera ids: {duplicates}")


def _check_file_placeholders(path: Path) -> None:
    """Reject an unresolved placeholder anywhere in a site-bundle file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if PLACEHOLDER.search(text):
        raise ConfigError(f"unfilled <...> placeholder in {path}")


def load_camera_profile(path: Path, *, expected_camera_id: str | None = None) -> CameraProfile:
    """Read and validate one ``cameras/<camera_id>.yaml`` profile.

    Args:
        path: Profile file.
        expected_camera_id: When given, the profile's ``camera.camera_id`` must
            match it, so a copied profile cannot silently describe another camera.

    Raises:
        ConfigError: If the file is unreadable, malformed, contains a
            placeholder, has an unknown/missing top-level key, or fails the
            typed camera-profile schema.

    """
    _check_file_placeholders(path)
    document = load_yaml_mapping(path)
    if set(document) != {"camera"}:
        raise ConfigError(f"{path}: expected exactly one top-level 'camera' mapping")
    profile_data = document["camera"]
    if not isinstance(profile_data, Mapping):
        raise ConfigError(f"{path}: 'camera' must be a mapping")
    try:
        profile = CameraProfile.model_validate(profile_data)
    except ValidationError as exc:
        raise ConfigError(f"{path}: invalid camera profile: {exc}") from exc
    if expected_camera_id is not None and profile.camera_id != expected_camera_id:
        raise ConfigError(f"{path}: camera_id {profile.camera_id!r} does not match filename id {expected_camera_id!r}")
    return profile


def _check_sar(camera_id: str, profile: CameraProfile) -> None:
    """Require ``sample_aspect_ratio`` to agree with the declared stream sizes."""
    expected = (profile.substream.height / profile.mainstream.height) / (
        profile.substream.width / profile.mainstream.width
    )
    if abs(profile.sample_aspect_ratio - expected) >= 0.01:
        raise ConfigError(
            f"cameras/{camera_id}.yaml: sample_aspect_ratio {profile.sample_aspect_ratio} disagrees with the "
            f"streams (expected {expected:.4f}) — re-measure §0 or fix the resolutions"
        )


def _check_cameras(defaults: Mapping[str, Any], site: Mapping[str, Any], site_dir: Path) -> None:
    """Require a complete, placeholder-free and coherent bundle per camera."""
    events = _require_mapping(defaults.get("events"), "defaults.events")
    zone_rules = _require_mapping(events.get("zone_rules"), "defaults.events.zone_rules")
    zone_definitions = zone_rules.get("zone_definitions")
    if not isinstance(zone_definitions, str):
        raise ConfigError("defaults.events.zone_rules.zone_definitions must be a string path")
    zones_dir = Path(zone_definitions)
    camera_ids = _require_mapping(site, "site").get("cameras")
    if not isinstance(camera_ids, list):
        raise ConfigError("site.cameras must be a list")
    for camera_id in camera_ids:
        zone_path = site_dir / zones_dir / f"{camera_id}.json"
        if not zone_path.exists():
            raise ConfigError(f"missing zone polygon file for camera '{camera_id}': {zone_path}")
        _check_file_placeholders(zone_path)
        profile = load_camera_profile(
            site_dir / "cameras" / f"{camera_id}.yaml",
            expected_camera_id=camera_id,
        )
        if profile.aspect_correction not in ASPECT_CORRECTION:
            raise ConfigError(
                f"cameras/{camera_id}.yaml: aspect_correction must be one of "
                f"{sorted(ASPECT_CORRECTION)}, got {profile.aspect_correction!r} — decide it with "
                "DETECTION_EVAL at milestone 1 (§1.3)"
            )
        _check_sar(camera_id, profile)


def _required_str(mapping: Mapping[str, Any], key: str, name: str) -> str:
    """Return a required string or raise a named ``ConfigError``."""
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name}.{key} must be a non-empty string")
    return value


def _required_bool(mapping: Mapping[str, Any], key: str, name: str) -> bool:
    """Return a required boolean or raise a named ``ConfigError``."""
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise ConfigError(f"{name}.{key} must be a bool")
    return value


def _required_secrets(defaults: Mapping[str, Any], site: Mapping[str, Any]) -> dict[str, str]:
    """Map every env var the enabled configuration reads to the bundle file defining it."""
    need = {"VVA_API_TOKEN": "secrets.env"}
    notify = _require_mapping(defaults.get("notify"), "defaults.notify")
    camera_ids = _require_mapping(site, "site").get("cameras")
    if not isinstance(camera_ids, list):
        raise ConfigError("site.cameras must be a list")
    for camera_id in camera_ids:
        env_id = str(camera_id).upper().replace("-", "_")
        for suffix in ("SUB_URL", "MAIN_URL"):
            need[f"VVA_CAM_{env_id}_{suffix}"] = "secrets.env"
    if _required_bool(notify, "enabled", "defaults.notify"):
        need[_required_str(notify, "webhook_url_env", "defaults.notify")] = "notify.env"
        secondary = notify.get("secondary_provider")
        if secondary is not None:
            credentials = notify.get("secondary_credentials_env")
            if not isinstance(credentials, list) or not all(isinstance(item, str) for item in credentials):
                raise ConfigError("defaults.notify.secondary_credentials_env must be a list of strings")
            need.update(dict.fromkeys(credentials, "secrets.env"))
    dead_mans_switch = _require_mapping(notify.get("dead_mans_switch"), "defaults.notify.dead_mans_switch")
    if _required_bool(dead_mans_switch, "enabled", "defaults.notify.dead_mans_switch"):
        need[_required_str(dead_mans_switch, "ping_url_env", "defaults.notify.dead_mans_switch")] = "secrets.env"
    return need


def _check_secrets(defaults: Mapping[str, Any], site: Mapping[str, Any], site_dir: Path) -> None:
    """Report every missing secret NAME at once, never a value."""
    missing = sorted(
        f"{variable} (expected in {site_dir}/{filename})"
        for variable, filename in _required_secrets(defaults, site).items()
        if not os.environ.get(variable)
    )
    if missing:
        raise ConfigError(f"missing secrets: {missing}")


def _check_storage(site: Mapping[str, Any]) -> None:
    """Require the site's storage paths to be absolute."""
    storage = _require_mapping(site.get("storage"), "site.storage")
    for key in ("sqlite_db_path", "clips_dir"):
        value = storage.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ConfigError(f"storage.{key} must be an absolute path in site.yaml")


def validate_site(defaults: Mapping[str, Any], site: Mapping[str, Any], site_dir: Path) -> list[str]:
    """Validate the raw defaults and site layers; return the overridden keys.

    This function only inspects the two layers. It does not merge them: the
    merge happens in :func:`vva_app.config.site.load_config`, and the merged
    result is checked by :func:`validate_config`.
    """
    defaults_map = _require_mapping(defaults, "defaults")
    site_map = _require_mapping(site, "site")
    site_id = site_map.get("site_id")
    if not isinstance(site_id, str) or not SITE_ID.match(site_id):
        raise ConfigError("site_id must be a lowercase slug such as 'casa-roma'")
    _check_no_placeholders(site_map, "site.yaml")
    _check_camera_ids(site_map)
    overridden = _check_overrides(defaults_map, site_map)
    _check_no_absolute_paths(defaults_map)
    _check_no_placeholders(defaults_map, "configs/")
    _check_cameras(defaults_map, site_map, site_dir)
    _check_secrets(defaults_map, site_map, site_dir)
    _check_storage(site_map)
    return overridden


def validate_config(cfg: AppConfig) -> None:
    """Validate the merged configuration that will actually run.

    Args:
        cfg: A validated :class:`vva_app.config.models.AppConfig`.

    Raises:
        ConfigError: If the detector/tracker confidence tiers disagree, a zone
            file is missing, a camera profile is inconsistent, or a placeholder
            survived the merge.

    """
    if cfg.detector.confidence_threshold != cfg.tracker.low_confidence_threshold:
        raise ConfigError(
            f"detector.confidence_threshold ({cfg.detector.confidence_threshold}) must equal "
            f"tracker.low_confidence_threshold ({cfg.tracker.low_confidence_threshold}) — "
            "the two-tier association in §1.4 depends on the detector never discarding "
            "boxes below the tracker's low-confidence tier."
        )
    zones_dir = Path(cfg.events.zone_rules.zone_definitions)
    for camera_id in cfg.cameras:
        zone_path = cfg.site_dir / zones_dir / f"{camera_id}.json"
        if not zone_path.exists():
            raise ConfigError(f"missing zone polygon file for camera '{camera_id}': {zone_path}")
    if set(cfg.camera_profiles) != set(cfg.cameras):
        raise ConfigError("camera_profiles must contain exactly the configured cameras")
    for camera_id, profile in cfg.camera_profiles.items():
        if profile.camera_id != camera_id:
            raise ConfigError(f"camera profile key {camera_id!r} does not match camera_id {profile.camera_id!r}")
    _check_no_placeholders(cfg.model_dump(mode="json"), "merged configuration")
