"""C1 tests for the two-layer loader, cross-file validation and provenance hashes."""

from __future__ import annotations

from pathlib import Path

import pytest
from config_helpers import (
    REQUIRED_SECRETS,
    copy_defaults,
    copy_site,
    load_example,
    replace_in_file,
    set_fake_secrets,
)

from vva_app.config import (
    ConfigError,
    hash_config,
    hash_site,
    load_defaults,
    load_site,
    load_startup_config,
    validate_site,
)


def test_example_bundle_loads_with_all_cross_file_invariants(tmp_path: Path, monkeypatch) -> None:
    startup = load_example(tmp_path, monkeypatch)
    cfg = startup.cfg
    assert cfg.site.site_id == "casa-ejemplo"
    assert cfg.cameras == ["front"]
    assert cfg.camera_profiles["front"].camera_id == "front"
    assert cfg.detector.confidence_threshold == cfg.tracker.low_confidence_threshold == 0.15
    assert cfg.pixel_budget.h_min_px == 40.0
    assert startup.overridden == [
        "pixel_budget.h_min_px",
        "tracker.kalman_sigma_accel_sq",
        "tracker.max_centroid_distance_px",
    ]


def test_site_override_changes_the_merged_value(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(site / "site.yaml", "h_min_px: 40.0", "h_min_px: 55.0")
    set_fake_secrets(monkeypatch)
    startup = load_startup_config(site_dir=site, configs_dir=defaults)
    assert startup.cfg.pixel_budget.h_min_px == 55.0
    assert "pixel_budget.h_min_px" in startup.overridden


def test_override_must_be_declared_site_overridable(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(
        site / "site.yaml",
        "    pixel_budget:\n      h_min_px: 40.0\n",
        "    events:\n      zone_rules:\n        entry_event_enabled: false\n    pixel_budget:\n      h_min_px: 40.0\n",
    )
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="not site_overridable"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_unknown_override_is_rejected(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(
        site / "site.yaml",
        "    tracker:\n",
        "    tracker:\n      min_confidance: 0.3\n",
    )
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="unknown keys"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_override_type_must_match_the_default(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(site / "site.yaml", "h_min_px: 40.0", 'h_min_px: "40"')
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="expected float, got str"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_absolute_path_in_defaults_is_rejected(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(defaults / "models.yaml", "hef_path: models/yolov8n_h10h.hef", "hef_path: /abs/model.hef")
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match=r"absolute paths belong in site\.yaml"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_metrics_endpoint_is_not_treated_as_a_filesystem_path(tmp_path: Path, monkeypatch) -> None:
    # The shipped example already contains observability.metrics_endpoint: /metrics.
    startup = load_example(tmp_path, monkeypatch)
    assert startup.cfg.observability.metrics_endpoint == "/metrics"


def test_missing_zone_file_is_rejected(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    (site / "zones" / "front.json").unlink()
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="missing zone polygon file"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_unresolved_placeholder_in_a_site_file_is_rejected(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    (site / "zones" / "front.json").write_text('{"zone": "<measured>"}', encoding="utf-8")
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="unfilled"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_malformed_camera_profile_is_rejected(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    (site / "cameras" / "front.yaml").write_text("camera: [\n", encoding="utf-8")
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_camera_profile_id_must_match_filename(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(site / "cameras" / "front.yaml", "camera_id: front", "camera_id: back")
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="does not match filename id"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_aspect_correction_must_be_decided(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(site / "cameras" / "front.yaml", "aspect_correction: none", "aspect_correction: undecided")
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="aspect_correction"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_sar_must_agree_with_the_stream_sizes(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(site / "cameras" / "front.yaml", "sample_aspect_ratio: 1.0", "sample_aspect_ratio: 1.1")
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="sample_aspect_ratio"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_guide_sar_example_720x576_over_2560x1440_passes(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    profile = site / "cameras" / "front.yaml"
    replace_in_file(
        profile,
        "  substream: {width: 640, height: 360, fps: 10, codec: h264}\n"
        "  mainstream: {width: 1280, height: 720, codec: h264}\n"
        "  sample_aspect_ratio: 1.0",
        "  substream: {width: 720, height: 576, fps: 10, codec: h264}\n"
        "  mainstream: {width: 2560, height: 1440, codec: h264}\n"
        "  sample_aspect_ratio: 1.42",
    )
    set_fake_secrets(monkeypatch)
    startup = load_startup_config(site_dir=site, configs_dir=defaults)
    assert startup.cfg.camera_profiles["front"].sample_aspect_ratio == 1.42


@pytest.mark.parametrize("cameras", ["[front, front]", "[../x]"])
def test_camera_ids_must_be_valid_and_unique(tmp_path: Path, monkeypatch, cameras: str) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(site / "site.yaml", "cameras: [front]", f"cameras: {cameras}")
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match=r"camera ids|duplicate camera ids"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_storage_paths_must_be_absolute(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(
        site / "site.yaml", "sqlite_db_path: /tmp/vva-example/camera_events.db", "sqlite_db_path: relative.db"
    )
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match=r"storage\.sqlite_db_path"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_missing_secrets_reports_every_name_without_values(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    for name in REQUIRED_SECRETS:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ConfigError) as excinfo:
        load_startup_config(site_dir=site, configs_dir=defaults)
    message = str(excinfo.value)
    for name in REQUIRED_SECRETS:
        assert name in message
    assert "fake-value" not in message


def test_site_hash_ignores_env_files(tmp_path: Path) -> None:
    site = copy_site(tmp_path)
    before = hash_site(site)
    (site / "secrets.env").write_text("VVA_API_TOKEN=not-a-real-secret\n", encoding="utf-8")
    (site / "notify.env").write_text("VVA_NOTIFY_WEBHOOK_URL=not-a-real-url\n", encoding="utf-8")
    assert hash_site(site) == before


def test_site_hash_changes_with_site_content(tmp_path: Path) -> None:
    site = copy_site(tmp_path)
    before = hash_site(site)
    replace_in_file(site / "site.yaml", "h_min_px: 40.0", "h_min_px: 41.0")
    assert hash_site(site) != before


def test_defaults_hash_changes_but_config_hash_can_stay_equal(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    set_fake_secrets(monkeypatch)
    before = load_startup_config(site_dir=site, configs_dir=defaults)
    replace_in_file(defaults / "pixel_budget.yaml", "h_min_px: 40.0", "h_min_px: 41.0")
    after = load_startup_config(site_dir=site, configs_dir=defaults)
    assert before.hashes.defaults_hash != after.hashes.defaults_hash
    assert before.hashes.site_hash == after.hashes.site_hash
    # The site override still forces 40.0, so the merged configuration is unchanged.
    assert before.hashes.config_hash == after.hashes.config_hash


def test_config_hash_does_not_depend_on_the_install_path(tmp_path: Path, monkeypatch) -> None:
    defaults = copy_defaults(tmp_path)
    root_one, root_two = tmp_path / "one", tmp_path / "two"
    root_one.mkdir()
    root_two.mkdir()
    site_one, site_two = copy_site(root_one), copy_site(root_two)
    set_fake_secrets(monkeypatch)
    first = load_startup_config(site_dir=site_one, configs_dir=defaults)
    second = load_startup_config(site_dir=site_two, configs_dir=defaults)
    assert first.hashes.config_hash == second.hashes.config_hash
    assert first.hashes.site_hash == second.hashes.site_hash


def test_config_hash_changes_when_the_merged_value_changes(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    set_fake_secrets(monkeypatch)
    before = load_startup_config(site_dir=site, configs_dir=defaults)
    replace_in_file(site / "site.yaml", "h_min_px: 40.0", "h_min_px: 55.0")
    after = load_startup_config(site_dir=site, configs_dir=defaults)
    assert before.hashes.config_hash != after.hashes.config_hash
    assert hash_config(before.cfg) == before.hashes.config_hash


def test_load_site_rejects_extra_top_level_keys(tmp_path: Path) -> None:
    site = copy_site(tmp_path)
    (site / "site.yaml").write_text("site: {}\nextra: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="exactly one top-level 'site'"):
        load_site(site)


def test_load_defaults_rejects_unknown_files(tmp_path: Path) -> None:
    defaults = copy_defaults(tmp_path)
    (defaults / "unknown.yaml").write_text("unknown: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown defaults files"):
        load_defaults(defaults)


def test_load_defaults_rejects_missing_files(tmp_path: Path) -> None:
    defaults = copy_defaults(tmp_path)
    (defaults / "events.yaml").unlink()
    with pytest.raises(ConfigError, match="missing defaults files"):
        load_defaults(defaults)


def test_load_defaults_rejects_a_wrong_top_level_section(tmp_path: Path) -> None:
    defaults = copy_defaults(tmp_path)
    replace_in_file(defaults / "models.yaml", "detector:\n", "model:\n")
    with pytest.raises(ConfigError, match="exactly one top-level 'detector'"):
        load_defaults(defaults)


def test_unknown_default_key_is_rejected_by_the_typed_model(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(
        defaults / "tracker.yaml",
        "  max_centroid_distance_px: 120\n",
        "  max_centroid_distance_px: 120\n  unknown: 1\n",
    )
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="unknown"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_notification_throttle_is_rejected_in_events_yaml(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(
        defaults / "events.yaml",
        "    rearm_after_track_lost_seconds: 5\n",
        "    rearm_after_track_lost_seconds: 5\n    same_camera_same_event_seconds: 10\n",
    )
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="same_camera_same_event_seconds"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_detector_and_tracker_confidence_thresholds_must_match(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    replace_in_file(
        defaults / "tracker.yaml", "  low_confidence_threshold: 0.15\n", "  low_confidence_threshold: 0.2\n"
    )
    set_fake_secrets(monkeypatch)
    with pytest.raises(ConfigError, match="confidence_threshold"):
        load_startup_config(site_dir=site, configs_dir=defaults)


def test_validate_site_returns_the_overridden_keys(tmp_path: Path, monkeypatch) -> None:
    defaults, site = copy_defaults(tmp_path), copy_site(tmp_path)
    set_fake_secrets(monkeypatch)
    overridden = validate_site(load_defaults(defaults), load_site(site), site)
    assert overridden == [
        "pixel_budget.h_min_px",
        "tracker.kalman_sigma_accel_sq",
        "tracker.max_centroid_distance_px",
    ]
