"""Typed configuration models for the YAML files present at this milestone.

Every model forbids unknown keys and rejects coerced scalar types: a typo or a
quoted number must fail at startup instead of silently leaving a default in
force. Integer values are accepted for float fields (``40`` for ``40.0``), but
booleans and strings are not.

Only the YAMLs whose consumers exist in the current slice are modelled here:
``pixel_budget.yaml``, ``models.yaml``, ``tracker.yaml``, ``events.yaml``,
``notify.yaml`` and ``observability.yaml``. Later milestones add their own
models and register their files in ``site.DEFAULTS_FILES``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ConfigModel(BaseModel):
    """Base for every defaults/site model: unknown keys and coercion are errors."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class PixelBudgetSettings(ConfigModel):
    """The ``pixel_budget`` defaults block.

    ``site_overridable`` is metadata read by the startup validator; it is part
    of the defaults layer so a site may override only what the block permits.
    """

    h_min_px: float = Field(gt=0.0)
    site_overridable: list[str] = Field(default_factory=list)


class DetectorConfig(ConfigModel):
    """The ``detector`` block of ``models.yaml``."""

    name: str
    hef_path: str
    input_size: list[int] = Field(min_length=2, max_length=2)
    preprocessing: Literal["letterbox"]
    pad_value: list[int] = Field(min_length=3, max_length=3)
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    nms_iou_threshold: float = Field(ge=0.0, le=1.0)
    classes: list[str] = Field(min_length=1)
    on_device_nms: str
    failure_policy: Literal["fail_loud"]


class TrackerConfig(ConfigModel):
    """The ``tracker`` block of ``tracker.yaml``."""

    algorithm: Literal["kalman_iou"]
    min_iou_match: float = Field(ge=0.0, le=1.0)
    max_centroid_distance_px: float = Field(gt=0.0)
    min_confirmed_hits: int = Field(ge=1)
    max_missed_seconds: float = Field(gt=0.0)
    max_track_age_seconds: float = Field(gt=0.0)
    kalman_time_parameterized: bool
    kalman_q_model: Literal["continuous_white_noise"]
    kalman_sigma_accel_sq: float = Field(gt=0.0)
    low_confidence_threshold: float = Field(ge=0.0, le=1.0)
    high_confidence_threshold: float = Field(ge=0.0, le=1.0)
    class_aware_matching: bool
    tracked_classes: list[str] = Field(min_length=1)
    site_overridable: list[str] = Field(default_factory=list)


class ConfirmationConfig(ConfigModel):
    """The ``events.confirmation`` block."""

    minimum_track_age_seconds: float = Field(ge=0.0)
    minimum_mean_confidence: float = Field(ge=0.0, le=1.0)


class ZoneRulesConfig(ConfigModel):
    """The ``events.zone_rules`` block."""

    zone_definitions: str
    require_confirmed_track: bool
    entry_event_enabled: bool
    crossing_event_enabled: bool
    dwell_event_enabled: bool
    dwell_seconds: float = Field(ge=0.0)


class EventCooldownsConfig(ConfigModel):
    """The ``events.cooldowns`` block; notification throttling is not here."""

    same_track_same_zone_seconds: float = Field(ge=0.0)
    rearm_after_track_lost_seconds: float = Field(ge=0.0)


class EventsConfig(ConfigModel):
    """The ``events`` block of ``events.yaml``."""

    confirmation: ConfirmationConfig
    zone_rules: ZoneRulesConfig
    cooldowns: EventCooldownsConfig


class NotifyThrottleConfig(ConfigModel):
    """The ``notify.throttle`` block (notification throttling, never events)."""

    same_camera_same_event_seconds: float = Field(ge=0.0)
    record_suppressed: bool


class DeadMansSwitchConfig(ConfigModel):
    """The ``notify.dead_mans_switch`` block."""

    enabled: bool
    ping_url_env: str
    interval_seconds: float = Field(gt=0.0)
    grace_period_seconds: float = Field(gt=0.0)


class NotifyConfig(ConfigModel):
    """The ``notify`` block of ``notify.yaml``."""

    enabled: bool
    provider: str
    webhook_url_env: str
    secondary_provider: str | None = None
    secondary_credentials_env: list[str] = Field(default_factory=list)
    throttle: NotifyThrottleConfig
    include_enrichment_summary: bool
    queue_max_size: int = Field(ge=1)
    queue_overflow_policy: str
    min_severity: str
    health_severity_tiers: list[str] = Field(default_factory=list)
    watch_health_endpoint: bool
    dead_mans_switch: DeadMansSwitchConfig


class StageBudgetConfig(ConfigModel):
    """The ``observability.stage_budget_ms`` block."""

    decode: float = Field(ge=0.0)
    motion_gate: float = Field(ge=0.0)
    npu_inference: float = Field(ge=0.0)
    tracker_update: float = Field(ge=0.0)


class EndToEndLatencyConfig(ConfigModel):
    """The ``observability.end_to_end_latency_ms`` block."""

    target_p50: float = Field(gt=0.0)
    alarm_p95: float = Field(gt=0.0)


class StalenessConfig(ConfigModel):
    """The ``observability.staleness`` block."""

    frame_stale_after_seconds: float = Field(gt=0.0)


class ObservabilityConfig(ConfigModel):
    """The ``observability`` block of ``observability.yaml``."""

    metrics_endpoint: str
    frame_period_ms: float = Field(gt=0.0)
    throughput_target_utilization: float = Field(ge=0.0, le=1.0)
    stage_budget_ms: StageBudgetConfig
    end_to_end_latency_ms: EndToEndLatencyConfig
    staleness: StalenessConfig
    counters: list[str] = Field(min_length=1)
    alert_on_budget_overrun: bool
    overrun_log_level: str


class StreamSpec(ConfigModel):
    """One stream's dimensions and optional encoding details."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float | None = Field(default=None, gt=0.0)
    codec: str | None = None


class PixelBudgetMeasurement(ConfigModel):
    """Measured person height at a camera's zone boundary."""

    distance_m: float = Field(gt=0.0)
    person_height_px: float = Field(gt=0.0)


class PixelBudgetProfile(ConfigModel):
    """The camera profile's day/night pixel-budget measurements."""

    day: PixelBudgetMeasurement
    night: PixelBudgetMeasurement


class CameraProfile(ConfigModel):
    """One ``<VVA_SITE_DIR>/cameras/<camera_id>.yaml`` profile.

    ``aspect_correction`` is the guide's enum, not a free string:
    ``undecided`` must fail at startup because the inverse box transform would
    otherwise run with an undefined step.
    """

    camera_id: str
    model: str
    lens_mm: float = Field(gt=0.0)
    sensor_height_mm: float = Field(gt=0.0)
    mount_height_m: float = Field(gt=0.0)
    substream: StreamSpec
    mainstream: StreamSpec
    sample_aspect_ratio: float = Field(gt=0.0)
    aspect_correction: Literal["none", "square_pixels"]
    gop_seconds: float = Field(gt=0.0)
    ir_range_m: float | None = Field(default=None, gt=0.0)
    pixel_budget: PixelBudgetProfile


class StorageConfig(ConfigModel):
    """The site's storage paths; ``validate_site`` requires both to be absolute."""

    sqlite_db_path: str
    clips_dir: str


class SiteConfig(ConfigModel):
    """The inner ``site`` mapping of ``<VVA_SITE_DIR>/site.yaml``."""

    site_id: str
    timezone: str
    cameras: list[str] = Field(min_length=1)
    storage: StorageConfig
    overrides: dict[str, Any] = Field(default_factory=dict)


class AppConfig(ConfigModel):
    """The merged configuration actually consumed by the application.

    ``site_dir`` is injected at load time, not read from YAML. ``cameras`` and
    ``camera_profiles`` are the validated site cameras and their profiles, so
    downstream modules cannot silently re-read the bundle and drift from the
    startup snapshot.
    """

    detector: DetectorConfig
    tracker: TrackerConfig
    events: EventsConfig
    notify: NotifyConfig
    observability: ObservabilityConfig
    pixel_budget: PixelBudgetSettings
    site: SiteConfig
    cameras: list[str] = Field(min_length=1)
    camera_profiles: dict[str, CameraProfile]
    site_dir: Path
