"""Two-layer configuration loading: versioned defaults plus the site bundle.

The repository owns ``configs/*.yaml``; the installation owns
``$VVA_SITE_DIR`` (default ``/etc/vva/site``). The only permitted precedence is
defaults, then ``site.overrides``. There is no third environment layer for
configuration values: environment variables are reserved for secrets.

The three hashes answer different questions:

* ``defaults_hash`` changes with a code release (``configs/*.yaml``).
* ``site_hash`` changes with the installation bundle, excluding every ``*.env``
  file so rotating a secret does not change a published number.
* ``config_hash`` identifies the merged configuration that actually ran.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeVar

from pydantic import ValidationError

from vva_app.config.errors import ConfigError
from vva_app.config.models import (
    AppConfig,
    ConfigModel,
    DetectorConfig,
    EventsConfig,
    NotifyConfig,
    ObservabilityConfig,
    PixelBudgetSettings,
    SiteConfig,
    TrackerConfig,
)
from vva_app.config.validate import (
    check_overrides,
    load_camera_profile,
    validate_config,
    validate_site,
)
from vva_app.config.yaml_loader import load_yaml_mapping

DEFAULT_SITE_DIR: Final[Path] = Path("/etc/vva/site")
DEFAULT_CONFIGS_DIR: Final[Path] = Path(__file__).resolve().parents[3] / "configs"

# Filename -> the single top-level section it must contain. The mapping is
# explicit so a renamed or misspelled file fails instead of being ignored.
DEFAULTS_FILES: Final[dict[str, str]] = {
    "pixel_budget.yaml": "pixel_budget",
    "models.yaml": "detector",
    "tracker.yaml": "tracker",
    "events.yaml": "events",
    "notify.yaml": "notify",
    "observability.yaml": "observability",
}

_LOG = logging.getLogger(__name__)
_ModelT = TypeVar("_ModelT", bound=ConfigModel)


@dataclass(frozen=True)
class ConfigHashes:
    """The three provenance hashes reported by the startup loader."""

    config_hash: str
    defaults_hash: str
    site_hash: str


@dataclass(frozen=True)
class StartupConfig:
    """Everything startup needs after loading the two layers once."""

    cfg: AppConfig
    overridden: list[str]
    hashes: ConfigHashes


def _validate_model(model: type[_ModelT], data: object, source: str) -> _ModelT:
    """Validate one typed model, converting Pydantic errors to ``ConfigError``."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{source}: invalid configuration: {exc}") from exc


def _section(mapping: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """Return a required top-level section as a mapping."""
    value = mapping.get(name)
    if not isinstance(value, Mapping):
        raise ConfigError(f"missing or non-mapping configuration section: {name}")
    return value


def load_defaults(configs_dir: Path = DEFAULT_CONFIGS_DIR) -> dict[str, Any]:
    """Read every repository defaults YAML and merge their top-level sections.

    Args:
        configs_dir: Directory holding ``configs/*.yaml``.

    Returns:
        One mapping whose keys are the defaults top-level sections.

    Raises:
        ConfigError: If the directory is missing, a known file is absent, an
            unknown ``*.yaml`` file is present, a file repeats a key, or a file
            does not contain exactly its expected top-level section.

    """
    if not configs_dir.is_dir():
        raise ConfigError(f"defaults directory does not exist: {configs_dir}")
    files = sorted(configs_dir.glob("*.yaml"))
    if not files:
        raise ConfigError(f"no defaults YAML files in {configs_dir}")
    unknown = sorted(path.name for path in files if path.name not in DEFAULTS_FILES)
    if unknown:
        raise ConfigError(f"unknown defaults files in {configs_dir}: {unknown}")
    missing = sorted(set(DEFAULTS_FILES) - {path.name for path in files})
    if missing:
        raise ConfigError(f"missing defaults files in {configs_dir}: {missing}")
    merged: dict[str, Any] = {}
    for path in files:
        document = load_yaml_mapping(path)
        expected = DEFAULTS_FILES[path.name]
        if set(document) != {expected}:
            raise ConfigError(f"{path}: expected exactly one top-level '{expected}' mapping")
        if expected in merged:
            raise ConfigError(f"duplicate top-level section '{expected}' from {path}")
        merged[expected] = document[expected]
    return merged


def load_site(site_dir: Path = DEFAULT_SITE_DIR) -> dict[str, Any]:
    """Read ``site_dir/site.yaml`` and return its inner ``site`` mapping.

    Raises:
        ConfigError: If the file is missing or malformed, or does not contain
            exactly one top-level ``site`` mapping.

    """
    document = load_yaml_mapping(site_dir / "site.yaml")
    if set(document) != {"site"}:
        raise ConfigError(f"{site_dir / 'site.yaml'}: expected exactly one top-level 'site' mapping")
    site = document["site"]
    if not isinstance(site, Mapping):
        raise ConfigError(f"{site_dir / 'site.yaml'}: 'site' must be a mapping")
    return dict(site)


def _iter_override_paths(mapping: Mapping[str, Any], prefix: str = "") -> Iterator[str]:
    """Yield every leaf path in a site override mapping."""
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _iter_override_paths(value, f"{path}.")
        else:
            yield path


def _override_value(mapping: Mapping[str, Any], dotted: str) -> object:
    """Return an override leaf value, which the preceding check guarantees."""
    current: object = mapping
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ConfigError(f"missing override key: {dotted}")
        current = current[part]
    return current


def _set_override(mapping: dict[str, Any], dotted: str, value: object) -> None:
    """Set one leaf value in the merged defaults copy."""
    parts = dotted.split(".")
    current: dict[str, Any] = mapping
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            raise ConfigError(f"cannot apply override {dotted}: {part} is not a mapping")
        current = child
    current[parts[-1]] = value


def merge_overrides(defaults: Mapping[str, Any], site: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of defaults with every allowed site override applied.

    Dictionaries merge; scalars and lists are replaced. Only keys declared in a
    defaults block's ``site_overridable`` may be set.
    """
    check_overrides(defaults, site)
    merged = copy.deepcopy(dict(defaults))
    overrides = site.get("overrides", {})
    if not isinstance(overrides, Mapping):
        raise ConfigError("site.overrides must be a mapping")
    for dotted in sorted(_iter_override_paths(overrides)):
        _set_override(merged, dotted, _override_value(overrides, dotted))
    return merged


def load_config(defaults: Mapping[str, Any], site: Mapping[str, Any], site_dir: Path) -> AppConfig:
    """Merge the layers and validate them into the typed application snapshot.

    Raises:
        ConfigError: If an override is not allowed, a section is missing, a
            typed model rejects a value, or a camera profile is invalid.

    """
    merged = merge_overrides(defaults, site)
    site_model = _validate_model(SiteConfig, site, "site.yaml")
    camera_profiles = {
        camera_id: load_camera_profile(
            site_dir / "cameras" / f"{camera_id}.yaml",
            expected_camera_id=camera_id,
        )
        for camera_id in site_model.cameras
    }
    return AppConfig(
        detector=_validate_model(DetectorConfig, _section(merged, "detector"), "models.yaml"),
        tracker=_validate_model(TrackerConfig, _section(merged, "tracker"), "tracker.yaml"),
        events=_validate_model(EventsConfig, _section(merged, "events"), "events.yaml"),
        notify=_validate_model(NotifyConfig, _section(merged, "notify"), "notify.yaml"),
        observability=_validate_model(ObservabilityConfig, _section(merged, "observability"), "observability.yaml"),
        pixel_budget=_validate_model(PixelBudgetSettings, _section(merged, "pixel_budget"), "pixel_budget.yaml"),
        site=site_model,
        cameras=list(site_model.cameras),
        camera_profiles=camera_profiles,
        site_dir=site_dir,
    )


def _sha256_paths(root: Path, paths: list[Path]) -> str:
    """Hash sorted relative paths and their bytes; the root path itself is not hashed."""
    digest = hashlib.sha256()
    try:
        ordered = sorted(paths, key=lambda path: path.relative_to(root).as_posix())
    except ValueError as exc:
        raise ConfigError(f"{root}: cannot hash a path outside the bundle") from exc
    for path in ordered:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(path.read_bytes())
        except OSError as exc:
            raise ConfigError(f"cannot read {path} for hashing: {exc}") from exc
        digest.update(b"\0")
    return digest.hexdigest()


def hash_defaults(configs_dir: Path = DEFAULT_CONFIGS_DIR) -> str:
    """Hash every ``configs/*.yaml`` file (non-recursive), including its name."""
    if not configs_dir.is_dir():
        raise ConfigError(f"defaults directory does not exist: {configs_dir}")
    files = sorted(configs_dir.glob("*.yaml"))
    if not files:
        raise ConfigError(f"no defaults YAML files in {configs_dir}")
    return _sha256_paths(configs_dir, files)


def hash_site(site_dir: Path = DEFAULT_SITE_DIR) -> str:
    """Hash the site bundle, excluding every ``*.env`` file and every secret value."""
    if not site_dir.is_dir():
        raise ConfigError(f"site bundle does not exist: {site_dir}")
    files = [path for path in site_dir.rglob("*") if path.is_file() and not path.match("*.env")]
    if not files:
        raise ConfigError(f"site bundle has no files: {site_dir}")
    return _sha256_paths(site_dir, files)


def hash_config(cfg: AppConfig) -> str:
    """Hash the merged configuration, excluding the install path and raw overrides."""
    payload = cfg.model_dump(mode="json")
    payload.pop("site_dir", None)
    site_payload = payload.get("site")
    if isinstance(site_payload, dict):
        # The merged values already carry the effect of every override; hashing
        # the raw map too would make an equivalent configuration look different.
        site_payload.pop("overrides", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_startup_config(
    site_dir: Path | None = None,
    configs_dir: Path | None = None,
) -> StartupConfig:
    """Run the guide's startup order once and return the validated snapshot.

    ``validate_site`` sees the raw layers; ``load_config`` merges them; and
    ``validate_config`` inspects the merged result. The returned hashes identify
    the code defaults, the site bundle and the merged configuration.
    """
    resolved_site_dir = DEFAULT_SITE_DIR if site_dir is None else site_dir
    resolved_configs_dir = DEFAULT_CONFIGS_DIR if configs_dir is None else configs_dir
    defaults = load_defaults(resolved_configs_dir)
    site = load_site(resolved_site_dir)
    overridden = validate_site(defaults, site, resolved_site_dir)
    cfg = load_config(defaults, site, resolved_site_dir)
    validate_config(cfg)
    site_id = site.get("site_id")
    _LOG.info("site %s overrides %s", site_id, overridden)
    return StartupConfig(
        cfg=cfg,
        overridden=overridden,
        hashes=ConfigHashes(
            config_hash=hash_config(cfg),
            defaults_hash=hash_defaults(resolved_configs_dir),
            site_hash=hash_site(resolved_site_dir),
        ),
    )
