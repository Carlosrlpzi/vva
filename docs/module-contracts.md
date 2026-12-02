# VVA module contracts (MVP v11.1)

One card per module. A card is the contract the builder implements and the reviewer
checks. Section numbers refer to `docs/mvp-guide.md` (v11.2). Application code lives in
`src/vva_app/`; every guide path `src/<x>/...` maps to `src/vva_app/<x>/...`. "Tier" says who does the work:
Flash = vva-builder alone; Pro = escalate per `dev-escalate-pro` for the marked parts.
"Verified by" names the measurement that proves the module on real data.

Shared types (create once, in `src/vva_app/common/types.py`, before M1):

| Type | Fields | Notes |
|---|---|---|
| `FramePacket` | `camera_id`, `frame_idx`, `capture_mono_ns` (int, ns), `capture_utc` (datetime, UTC), `image` (ndarray) | Both clocks read at ingest (D2); `is_new`/`is_stale` are delivery signals of `get_latest()`, not frame fields (M2/§1.10) |
| `Detection` | `class_name`, `confidence`, `box_xyxyn` | Original-frame normalised xyxy, letterbox undone; no per-detection timing (the frame carries it) |
| `Track` | `track_id`, `class_name`, `box_xyxyn`, `hits`, `is_confirmed`, `last_seen_mono` (int, ns), `mean_confidence`, `age_seconds` | `is_confirmed` is the only confirmation signal downstream; `age_seconds` per D6; no `expiration_reason` (deferred to M5, P2) |
| `Event` | `event_id`, `camera_id`, `zone_id`, `track_id`, `kind`, `capture_mono_ns` (int, ns), `capture_utc` (datetime, UTC) | MVP `kind` = `entry` only; the stamps are the observation time of the emission-condition frame (D5/P1) |

The field list above is the final contract as implemented in `src/vva_app/common/types.py`
(2026-10-09): `capture_mono_ns` / `capture_utc` replace the earlier `ts_mono` / `ts_utc` (D2), and
`Track` gains `mean_confidence` / `age_seconds` because the M6 eligibility test reads them. The
representation is plain frozen dataclasses (the project's choice for the shared types); freezing the
dataclass does not freeze the NumPy `image` buffer, so consumers treat it as read-only.

## Design decisions (approved 2026-10-09)
Cross-cutting decisions taken in review. The field names in the Shared types table above already
constitute the contract implemented in `src/vva_app/common/types.py`. The decisions below are
approved, but every item they explicitly defer to C1, M5 or M6 remains pending: implementing the
types does not approve configuration parameters or policies that those cards still own.
D1 (M3 traces) is recorded in its own card; D2-D4 follow.

### D2 Capture clock semantics
- Decision: every frame carries two stamps taken together at ingest (the reader): `capture_mono_ns`
  (monotonic nanoseconds) for ALL internal intervals - tracker Δt, frame age, timeouts, latencies; it
  never goes backwards and its origin is undefined, so it is never used as a date - and `capture_utc`
  (readable UTC) for history, the API and correlation with evidence and recordings.
- Documented semantics: it is the "instant the decoded frame is read on the Pi", NOT the sensor
  exposure timestamp (the Pi does not know it; decoder buffering can delay delivery).
- Clock domains, never mixed (subtracting a UTC value from a monotonic one is forbidden):
  - video rules, zone dwell, matching against ground truth -> observation time (`capture_utc` /
    `capture_mono_ns` of the frame);
  - notification throttling, NPU timeouts, camera staleness, watchdogs, pipeline latencies -> the real
    monotonic execution clock.
- Type fields (proposed): `FramePacket.capture_mono_ns`, `FramePacket.capture_utc`;
  `Event.capture_mono_ns`, `Event.capture_utc` (refining the `ts_mono` / `ts_utc` minimum).
- Affects: M2 (produces both stamps at read time), M5 and M6 (consume the monotonic one for Δt / age
  and the UTC one for history).

### D3 Out-of-order async results: drop by age
- Decision: live production NEVER reorders; late results are DISCARDED, under three rules:
  1. every drop is logged with `frame_id` and age, and counted in the `frames_dropped_stale_total`
     metric - systematic loss must be visible;
  2. "late" is defined by AGE, not only by order: a frame older than a config value (start ~1-2 s,
     tuned against the §1.10 latency budget; formal name fixed at C1) is dropped even when it arrives
     "in order";
  3. reordering is reserved for the offline M3/replay context, which reconstructs history and makes no
     live decision.
- Invariant for M5: after a drop the tracker receives the REAL Δt between effective observations,
  never a false one-frame Δt.
- Motivation: injecting a late observation into the tracker is mathematically false (the state has
  already advanced); it can confirm a track twice or associate an old detection with the current
  position. In a security system an explicit gap is preferable to a false positive.
- Type fields (proposed): `FramePacket.capture_mono_ns` (age source); `frames_dropped_stale_total`
  counter (observability). Offline only: M3 may reorder.
- Affects: M2 (the reader applies drop-by-age before handing a frame on), M5 (real Δt after a drop).

### D4 Gap policy (outside the Kalman filter)
- Decision: the Kalman filter covers the GEOMETRY of a gap - `Q(Δt)` inflates the covariance and
  widens the association gate when the observation returns (already specified in §1.4/§4.1, not
  redefined here). What the filter does NOT decide is explicit configuration policy:
  - Track expiry uses the guide's existing `max_missed_seconds` (maximum seconds without a match
    before the track expires; a single monotonic clock). The earlier proposed name `track_max_age_s`
    is DROPPED: it described this same concept and would have been a duplicate. The guide's separate
    `max_track_age_seconds` (a total-lifetime cap listed in `tracker.yaml` with no explanatory text)
    stays a distinct config concept whose exact meaning is pinned at C1/M5. No third parameter, no alias.
  - `dwell_continuity`, a field of the ZONE RULE (not of the track): `observed_only` counts only time
    with observation (a gap breaks the streak), `bracketed` counts if there was observation before AND
    after (the hole sums). Recommended default: `observed_only`. The threshold that separates a normal
    inter-frame interval from a continuity-breaking gap is NOT defined by the guide; it is an open M6
    decision, not a shared-type field.
  - `expiration_reason`: DEFERRED to M5's design (P2, approved 2026-10-09). Shared types does not
    carry it, neither as a `Literal` nor as `str | None`. M5 must define the relevant expiry/
    disappearance reasons, their representation and producer, and how (whether) M6 consumes them.
- Note: a large gap never demonstrates continuous presence; event machines must not invent presence
  inside observation gaps. Deferring `expiration_reason` does NOT relax this policy or any other part
  of D4.
- Affects: M5 (expiry), M6 (`dwell_continuity`, gap policy).

### D5 Event timestamp semantics (P1, approved 2026-10-09)
- Decision: the primary stamps of `Event` (`capture_mono_ns`, `capture_utc`) are the observation time
  of the frame at which M6 determines the emission conditions hold. They are copied from that frame's
  `FramePacket` stamps and therefore follow D2.
- They are NOT: the real execution instant when the event object is built or published; nor the first
  observed entry into the zone if that happened earlier.
- If a future contract adds `observed_at` / `emitted_at`, the meanings stay separate: `observed_at` is
  the observation time of the frame satisfying the condition, `emitted_at` the real emission instant.
  This decision adds no `emitted_at` and no first-entry field; M6 emission logic is out of scope.
- Affects: M6 (produces it); M7/M8 (persistence and throttling use the execution clock, not this).

### D6 Track age and last-seen semantics (approved 2026-10-09)
- `Track.age_seconds` (option a): monotonic seconds from the first observation that created the track up
  to the logical time of the observation/update the snapshot represents. Computed from marks of the same
  temporal domain; in replay it uses the replayed logical time, not real execution duration. It does NOT
  reset when `is_confirmed` becomes true, and it is NOT time-without-observation nor zone dwell. It can
  grow during a gap while the track stays alive; that growth does not attest continuous presence. M5
  computes it.
- `Track.last_seen_mono`: nanoseconds, same domain as `FramePacket.capture_mono_ns`, of the observation
  time of the last SUCCESSFULLY ASSOCIATED frame. It is neither the execution instant of the match nor
  the time of a Kalman prediction. Name unchanged.
- Runtime validation: `age_seconds` must be finite and `>= 0`; `Detection.box_xyxyn` must be finite,
  ordered and inside `[0, 1]`; `Track.box_xyxyn` must be finite and ordered (no `[0, 1]` range).
- Open (M5): how a predicted box that leaves the frame is represented. The card does not define it, so
  the shared type imposes no `[0, 1]` range and no clipping on `Track.box_xyxyn`; pinning that
  representation is M5's decision.
- Affects: M5 (computes age/last-seen), M6 (eligibility reads `age_seconds`).

---

## C1 Config validation (§1.18) - cross-cutting, start at M1
- Path: `src/vva_app/config/validate.py`. Each milestone adds the schema of the YAML it introduces.
- Invariants: Pydantic models (extra="forbid") per YAML; cross-file checks (`detector.confidence_threshold == tracker.low_confidence_threshold`, zone files exist, no unresolved `<...>` placeholders); `same_camera_same_event_seconds` exists only in `notify.yaml` (rejected in `events.yaml`); runs once at startup, config changes need a restart.
- Required tests: each cross-file rule rejects a broken synthetic config.
- Tier: Flash.
- Increment implemented 2026-12-01 (Flash): the two-layer loader and startup validator.
  - `src/vva_app/config/{errors,yaml_loader,models,site,validate,pixel_budget}.py`.
  - Defaults added for the YAMLs whose consumers exist in this slice: `pixel_budget.yaml`,
    `models.yaml`, `tracker.yaml`, `events.yaml`, `notify.yaml`, `observability.yaml`.
    Later milestones add their own models and register their files in `DEFAULTS_FILES`.
  - `validate_site()` checks the raw layers; `load_config()` merges and validates the typed
    models; `validate_config()` checks the merged result. Unknown keys, non-overridable
    overrides, type mismatches, absolute paths in defaults, malformed camera profiles,
    placeholders, missing zones, missing secrets and the detector/tracker confidence
    equality all raise `ConfigError`.
  - `configs/site.example/` is a synthetic bundle (`front`, `/tmp` paths, no real secrets)
    used by the tests. Hashes: `defaults_hash` over `configs/*.yaml`, `site_hash` over the
    bundle excluding every `*.env`, and `config_hash` over the merged configuration
    excluding the install path and the raw override map.
  - `pixel_budget.yaml` is wrapped under a `pixel_budget` block and declares
    `site_overridable: [h_min_px]`; `load_pixel_budget_config` moved to
    `vva_app.config.pixel_budget`. The pure calculator in `vva_app.tools.pixel_budget`
    no longer imports YAML.
  - Tests: `tests/test_config_site.py`, plus the loader migration in
    `tests/test_pixel_budget.py`.

Log rows written to JSONL are NOT redefined: import them from
`vva_contracts.contracts.logs` (see skill `dev-emit-evidence-logs`).

---

## M0 Pixel budget (§0) - milestone 0
- Path: `src/vva_app/tools/pixel_budget.py` + config owner `configs/pixel_budget.yaml` + values recorded in `<VVA_SITE_DIR>/cameras/<id>.yaml` (guide §1.19).
- Consumes: frame width/height of the array fed to letterbox, vertical FOV, target height H, zone distance D, h_min_px, IR range.
- Produces, per zone: model-input h_px at the zone boundary (day); the optical floor
  distance for a given h_min_px; a day verdict `day_covered = zone_distance_m <=
  night.optical_floor_m` (the same float comparison the night side uses; mathematically
  equivalent to `model_height_px >= h_min_px`, chosen to avoid a 1-ulp disagreement at the
  boundary) with the threshold echoed in the result; and a night boundary = min(optical
  floor, IR range) with its limiting factor (optical | ir_range). Night coverage is not
  evaluated (all night fields null) when IR range is not provided. Frame dimensions are
  those of the array fed to letterbox; focal length uses vertical FOV. All distances are
  slant (line-of-sight) distances — PROVISIONAL convention pending field validation.
- Invariants: same length units for H and D; letterbox scale = input_size_px / max(W, H); focal length from vertical FOV; day and night use the same inclusive distance comparison.
- Config owner: `configs/pixel_budget.yaml` (owner of `h_min_px`; initial repository value 40,
  guide §0 "roughly 30-40 px", chosen by the user on 2026-11-25). Decision (user, 2026-11-25):
  `h_min_px` lives in `configs/pixel_budget.yaml`. `load_pixel_budget_config` is the loader for
  it; no production caller exists yet, and no Python source carries the number as a default.
- Required tests:
  - the hand-computable M0 fixture (720x576 frame, vfov = 2*atan(0.5), 640 px input, 1.7 m target, h_min 32 px) reproduced within rounding;
  - the guide's worked table (4.0 mm, 5 m, 1/3", 640x360 -> ~163 px) reproduced within rounding, with the optics expressed as vertical FOV.
- Verified by: measured pixel height of a person at the zone boundary (manual), DATASET_AUDIT `box_sizes`.
- Tier: Flash.
- Increment implemented 2026-10-13 (Flash): geometric core only, in `src/vva_app/tools/pixel_budget.py`
  and `tests/test_pixel_budget.py`. The card is NOT complete or validated on hardware.
  - The "frame" behind the letterbox input is the image that ENTERS the letterbox
    (the frame the model receives), not the sensor or main-stream resolution. When the detector
    runs on a substream, pass the substream dimensions as `frame_width_px`/`frame_height_px`.
  - The 640x640 input size is the single constant `MODEL_INPUT_SIZE_PX`, exposed as an
    overridable keyword; the formula is unchanged.
- Increment implemented 2026-11-25 (Flash): canonical optics and target reference height.
  - The camera profile supplies `lens_mm` + `sensor_height_mm` (guide §0/§1.19) and
    `vfov_from_lens_deg(lens_mm, sensor_height_mm)` is the SINGLE lens-to-FOV conversion;
    `vfov_from_hfov_deg(hfov_deg, aspect_w, aspect_h)` converts a horizontal FOV using the
    SCENE aspect (16:9), never the delivered array's pixel dimensions (720x576 is
    anamorphic, SAR 64:45).
  - `slant_distance_m` now accepts `target_ref_height_m == 0.0` (a target reference at
    ground level); `ground_distance_m` and `camera_height_m` stay strictly > 0. Negative
    and non-finite values are still rejected.
  - Decision (user, 2026-11-25, audit of 84b830f..f6cc376): `target_ref_height_m = 0` is
    valid; the 0.0 case left the old parametrized rejection and the remaining invalid
    values moved to `test_slant_distance_rejects_invalid_target_ref_height`.
- Increment implemented 2026-11-25 (Flash): day verdict and single `h_min_px` owner.
  - `configs/pixel_budget.yaml` owns `h_min_px` (initial 40, guide §0 "roughly 30-40 px",
    chosen by the user on 2026-11-25); no Python source carries it as a default.
  - `load_pixel_budget_config(path)` requires an explicit path, reads only `h_min_px`, and
    fails loud on unknown or missing keys, non-mapping documents, unreadable or invalid YAML,
    duplicate keys and invalid values.
  - `PixelBudget` carries `h_min_px` and `day_covered`; `compute_pixel_budget` sets
    `day_covered = zone_distance_m <= night.optical_floor_m`, the same float comparison the
    night side uses (equivalent to `model_height_px >= h_min_px`, chosen to avoid a 1-ulp
    disagreement at the boundary), and echoes the threshold for traceability.
  - `PixelBudget.__post_init__` rejects a night computed with a different threshold (the
    implied `h_min_px` from `model_height_px * zone_distance_m / night.optical_floor_m` must
    match within `rel_tol=1e-9`), a day verdict that disagrees with the distance comparison,
    and a covered night paired with an uncovered day.
- Increment implemented 2026-11-25 (Flash): night-derived consistency checks.
  - `PixelBudget.__post_init__` also rejects a night computed for another zone distance:
    `night.zone_covered` must equal `zone_distance_m <= night.boundary_m`, and a covered
    night's `night_h_px` must match `model_height_px` within `rel_tol=1e-9`.
  - The implied-threshold error now says "different threshold or geometry" and covers a
    non-finite (overflowed) implied value.
  - `day_covered` is documented as the canonical verdict; `model_height_px` is the reported
    figure and may disagree with `h_min_px` by one ulp exactly at the boundary.
- Pending before M0 can be declared complete (out of this increment):
  - YAML integration and recording measured values in `<VVA_SITE_DIR>/cameras/<id>.yaml`
    (guide §1.19). C1 validates the profile schema but cannot fill the measurements.
  - Normalise `zone_distance_m` and `letterbox_scale` to float in `PixelBudget`.
  - YAML merge keys (`<<:`) are not supported by the duplicate-key loader; C1 keeps the
    rejection, so merge keys remain unsupported.
  - Completing the manual measurement context: vertical FOV of the array fed to letterbox
    (measured, or converted from the datasheet's horizontal/diagonal value), laser error
    margin, and measurements at several frame positions (centre and periphery).
  - Field validation of the PROVISIONAL slant-distance convention: ground distance plus
    mounting height -> camera distance, via `slant_distance_m`.
  - Documented evidence that the substream is the main stream stretched, not a crop (today a
    reported datum only).
  - Confirming the compiled model's input size.
  - Night verification.
  - The audit indicated by the card.

## M1 Detector on Hailo-10H (§1.3) - milestone 1
- Path: `src/vva_app/inference/detector.py`, config `configs/models.yaml` (owner of `confidence_threshold`, `nms_iou_threshold`, `input_size`, `hef_path`).
- Consumes: BGR frame. Produces: list[`Detection`].
- Invariants: letterbox with pad 114, never stretch; inverse affine applied to boxes; `confidence_threshold == tracker.low_confidence_threshold` (0.15); failure policy fail-loud (startup identify + HEF load; mid-run failure marks `/health` degraded, never silent).
- Required tests: letterbox forward/inverse round trip on synthetic boxes; fake NPU raising mid-run -> health degraded.
- Verified by: QUANT_PARITY (FP32 ONNX vs INT8 HEF, same split), DETECTION_EVAL per condition (day / night_ir), PIPELINE_BENCH (inference latency).
- Tier: Flash; Pro for performance (T4).

## M2 RTSP/ONVIF ingest (§1.1, §1.10) - milestone 2
- Path: `src/vva_app/ingest/rtsp_reader.py`, `src/vva_app/ingest/onvif_client.py`.
- Consumes: env var names only: `VVA_CAM_<ID>_<SUB|MAIN>_URL`, `VVA_CAM_<ID>_ONVIF_HOST`, `VVA_CAM_<ID>_ONVIF_USER`, `VVA_CAM_<ID>_ONVIF_PASSWORD`. Produces: `FramePacket` through a single-slot mailbox.
- Invariants: newest frame overwrites the slot (no queue growth); exponential-backoff reconnect; stale-data signal after `frame_stale_after_seconds`; monotonic + UTC stamps at read time; credentials never logged (redact `user:pass@`).
- Required tests: mailbox drops old frames under a slow consumer (fake source); backoff sequence; redaction of URLs in log messages.
- Verified by: STREAM_PROBE on substream and main stream separately (fps ratio, keyframe interval ~1 s, gaps); PIPELINE_BENCH drop rate.
- Design decisions: D2 (the reader takes `capture_mono_ns` and `capture_utc` together at read time), D3 (drop by age before handing the frame on).
- Tier: Flash.

## M3 Zones, labelling and replay harness (§1.5 zones, §1.11) - milestone 3
- Path: `<VVA_SITE_DIR>/zones/<camera_id>.json` (site bundle, guide §1.19 — never inside the repository), `src/vva_app/eval/replay_runner.py`, config `configs/eval.yaml`.
- Consumes: recordings, ground-truth CSV with `condition` (`day` / `night_ir`). Produces: precision/recall/F1 per condition with Wilson intervals, and per-stage traces as in-process Python objects (D1). Every report carries `site_id`, `config_hash`, `defaults_hash` and `site_hash` (guide §1.11, §1.19) so a number can be traced to the house and to the config layer that produced it.
- Role (decided 2026-10-02): this harness is the authority for PRODUCTION event validation. It runs the real M6 state machine (and the M8 throttle decision, without sending) over recordings with a fake clock. RULE_REPLAY only compares frame-level detection policies.
- Traces (D1, decided 2026-10-09): consumed IN PROCESS. The harness imports the real M6 module and reads confirmed tracks and emitted events as Python objects; it serialises no JSONL and creates no `TraceRow`. Discrepancy (M3 per-stage traces) RESOLVED 2026-10-09 by D1: a JSONL trace contract is deferred until the M5/M6 interfaces are implemented and stable; when added it must be a `StrictModel` consistent with `contracts/base.py`. Traceability meanwhile: the report emits the merged-config hash and `n_labeled_events` (§1.11).
- Invariants: fake clock; matching rule explicit (`one_to_one_greedy_nearest`, window 5 s); held-out days never used for tuning; fail fast on unresolved `<...>` placeholders; `night_ir_insect_activity` must emit zero events.
- Required tests: Wilson interval against closed-form values; matching rule on a synthetic timeline with known TP/FP/FN; the harness imports `vva_app.events.state_machine` (no re-implementation).
- Verified by: RULE_REPLAY (alert load vs recall per policy), DATASET_AUDIT before any evaluation.
- Design decisions: D1 (traces in process), D3 rule 3 (reordering only offline, in replay).
- Tier: Flash for I/O; Pro for the matching rule and Wilson implementation (T3).

## M4 Motion gate (§1.2) - milestone 4
- Path: `src/vva_app/ingest/motion_gate.py`, config `configs/motion_gate.yaml`.
- Consumes: `FramePacket`, zone polygons. Produces: pass/drop decision + motion ratio.
- Invariants: MOG2 foreground test is `== 255` (127 = shadow), never `> 0`; `learningRate = dt / background_adaptation_seconds`; ratio computed only inside zone+margin mask; forced inference after `maximum_idle_inference_interval_seconds`.
- Required tests: synthetic mask with shadow pixels counts only 255; learning rate scales with dt.
- Verified by: replay harness (thresholds tuned by re-running, not by eye); PIPELINE_BENCH.
- Tier: Flash.

## M5 Tracker Kalman + IoU (§1.4, §4.1) - milestone 5
- Path: `src/vva_app/inference/tracker.py`, config `configs/tracker.yaml` (sole owner of `min_confirmed_hits`).
- Consumes: list[`Detection`] + dt. Produces: list[`Track`].
- Invariants: F(dt) rebuilt every predict; Q(dt) continuous white-noise block (1/3 dt^3, 1/2 dt^2, dt) times `sigma_accel_sq` (units px^2/s^4); expiry in seconds (`max_missed_seconds`); two-tier association (high 0.45, low 0.15).
- Required tests: Q(dt) against closed-form values; IoU against hand-computed boxes; identity kept through a short synthetic gap.
- Verified by: replay harness per-stage traces (confirmed-track stage).
- Design decisions: D2 (Δt from `capture_mono_ns`), D3 (real Δt between effective observations after a drop), D4 (`max_missed_seconds` expiry; gap geometry stays in `Q(Δt)`), P2 (M5 must define the expiry reasons, their representation and producer, and how M6 consumes them), D6 (age/last-seen semantics; open: representation of predicted boxes outside the frame - no clipping imposed).
- Tier: Pro (T3) for F/Q/association; Flash for wiring and config.

## M6 Event state machine, entry only (§1.5, v11.2) - milestone 6
- Path: `src/vva_app/events/state_machine.py`, config `configs/events.yaml` (owner of `cooldowns.same_track_same_zone_seconds: 30`, `cooldowns.rearm_after_track_lost_seconds: 5`).
- Consumes: confirmed `Track`s + zone polygons + monotonic time. Produces: `Event` (`kind = entry`).
- Invariants:
  - Reads `track.is_confirmed`, never re-counts hits; anchor = bottom-centre of the box; only `entry_event_enabled` is true.
  - Eligibility (guide §1.5): confirmed AND `mean_confidence >= minimum_mean_confidence` AND `age_seconds >= minimum_track_age_seconds` AND anchor enters the zone AND not in the (track_id, zone_id) cooldown.
  - (track_id, zone_id) cooldown: a second entry of the SAME track into the SAME zone is suppressed while `now - last_entry < 30 s`; allowed at `>= 30 s` (compare with a 1 us epsilon, like `TIME_EPSILON_S`).
  - Re-arm: the cooldown state of a track is kept until 5 s after the track is LOST and then released (bounded memory); a track the tracker recovers within that window keeps its cooldown. (Interpretation to confirm, see manual.)
  - Distinct people: different confirmed `track_id`s entering the same zone produce distinct entry events, however close in time. There is NO per-camera/event-type limit here.
  - Every emitted event is persisted (M7) before any notification decision (M8).
- Required tests (boundaries):
  - Same track re-enters at +29.999 s -> suppressed; at +30.000 s -> new event.
  - Two distinct confirmed tracks enter the same zone 0.1 s apart -> two events.
  - Unconfirmed track inside the zone -> no event; it becomes confirmed -> one event.
  - Track lost, recovered at +4.9 s -> still in cooldown; state released at +5.0 s after loss.
  - Point-in-polygon on a known shape (vertex, edge and outside cases).
- Verified by: M3 replay harness on the held-out day (real M6 code). NOT by RULE_REPLAY.
- Design decisions: D2 (dwell and matching use the frame observation time; never a UTC-minus-monotonic difference), D4 (`dwell_continuity` is a zone-rule field, not a track field; gaps never count as presence), D5 (event stamps are the observation time of the emission-condition frame), D6 (`age_seconds` option a, not reset on confirmation).
- Tier: Flash; Pro if the cooldown design changes.

## M7 Persistence, API, metrics (§1.6, §1.7, §1.10) - milestone 7
- Path: `src/vva_app/events/store.py`, `src/vva_app/api/`, `src/vva_app/observability/metrics.py`, config `configs/observability.yaml`.
- Invariants: SQLite writes on a dedicated writer thread (never on the frame path); both timestamps persisted; `/health` has three states; `/metrics` reports per-stage throughput AND end-to-end latency separately; Uvicorn bound to a specific interface; bearer token on every route except `/health`.
- Required tests: writer thread drains a queue without blocking the producer; auth rejects missing token.
- Verified by: PIPELINE_BENCH from TimingRow logs (default budget 400 ms = end-to-end p95 alarm).
- Tier: Flash.

## M8 Alerts and notification (§1.14, v11.2) - milestone 8
- Path: `src/vva_app/notify/`, config `configs/notify.yaml` (owner of `throttle.same_camera_same_event_seconds: 10`, moved from `events.yaml`).
- Consumes: committed event IDs from the dedicated post-commit queue. Produces: delivered notifications and throttle records.
- Invariants:
  - Dedicated post-commit queue fed by the writer (never a second consumer of the writer's input queue); webhook first, Telegram second; retries with backoff never block ingest; dead-man's switch URL from env or 0600 file.
  - Throttle per (camera_id, event_type): a notification is suppressed while `now - last_sent < 10 s`; sent at `>= 10 s`. The window starts at the last SENT notification, not at the suppressed one.
  - Throttling never deletes or alters events: every suppression is recorded (row with event_id, camera_id, event_type, ts, reason `throttled`) and counted in `notifications_throttled_total` on `/metrics`.
  - Different cameras or event types never throttle each other.
- Required tests (boundaries):
  - Two events, same camera/type, +9.999 s -> second suppressed and recorded; +10.000 s -> sent.
  - Three events at 0, 6, 11 s -> sent, suppressed, sent (window measured from the last sent).
  - Same time, different cameras -> both sent.
  - Two distinct people (M6 emits two events) within 10 s -> two event rows, one notification, one suppression record.
  - Failing webhook retries without blocking; synthetic event delivered end to end through a fake transport.
- Verified by: M3 harness (throttle decision replayed), synthetic end-to-end event on the Pi (manual).
- Tier: Flash.

## M9 Pre-roll evidence buffer (§1.12) - milestone 9
- Path: `src/vva_app/ingest/ring_buffer.py`, config `configs/pre_roll.yaml`.
- Invariants: PyAV encoded packets from the main stream; cut on the preceding keyframe; record achieved pre-roll; own RTSP connection with its own reconnect and counters.
- Required tests: synthetic packet sequence -> cut starts at the nearest preceding keyframe.
- Verified by: STREAM_PROBE on the main stream (keyframe interval).
- Tier: Flash; Pro for timing edge cases (T2/T3).

## M10 Local enrichment (§1.9) - milestone 10
- Path: `src/vva_app/enrichment/`, config `configs/enrichment.yaml`.
- Invariants: asynchronous, bounded queue, drop oldest; consumes persisted event metadata only (text); localhost only; no external network calls; never influences whether an alert fires.
- Required tests: full queue drops oldest; enrichment failure does not affect the event row.
- Verified by: PIPELINE_BENCH with the LLM resident (detector latency re-measured).
- Tier: Flash; Pro for the boundary design (T1).

## M11 Hardening, soak, demo (§1.13) - milestone 11
- Path: systemd units, `configs/hardening.yaml` (C1 validator complete by now).
- Invariants: startup checks (Hailo identify, HEF load, RTC plausible, storage writable) fail fast; `Restart=on-failure`, watchdog, `OnFailure=` unit; retention purge independent of disk-full eviction.
- Required tests: startup checks fail fast with fakes; retention purge and disk-full eviction tested separately.
- Verified by: 24 h soak with PIPELINE_BENCH (drops, latency, thermal) on Pi-side logs.
- Tier: Flash.
