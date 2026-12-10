# Manual de pruebas de `vva`

Estado revisado el 2026-12-01 sobre `main` en `74d49ac` (después del último pull).
Este documento explica qué hace cada prueba, qué protege y si es necesaria o sobra.
No modifica ningún test: las propuestas de eliminar o fusionar son solo recomendaciones.

---

## 1. Resumen

| Suite | Archivo | Funciones | Casos ejecutados | Resultado (2026-12-01) |
|---|---|---:|---:|---|
| pytest | `tests/test_pixel_budget.py` | 64 | 192 | ✅ 192 pasan |
| pytest | `tests/test_audit_tools.py` | 34 | 90 | ✅ 90 pasan |
| pytest | `tests/test_skills_consistency.py` | 9 | 45 | ✅ 45 pasan |
| pytest | `tests/test_common_types.py` | 22 | 31 | ✅ 31 pasan |
| pytest | `tests/test_tasks_e2e.py` | 15 | 15 | ⚠️ 14 pasan, **1 falla** (`ffmpeg` no instalado) |
| pytest | `tests/test_core.py` | 13 | 13 | ✅ 13 pasan |
| pytest | `tests/test_ap_crosscheck.py` | 1 | 8 | ✅ 8 pasan (con el extra `crosscheck`) |
| pytest | `tests/test_schemas_in_sync.py` | 1 | 1 | ✅ 1 pasa |
| node:test | `.opencode/tests/vva_bridge.test.ts` | 8 | 8 | ✅ 8 pasan |
| **Total** | | **167** | **403** | **402 pasan, 1 falla** |

En la tabla, «funciones» son las `def test_…` del código y «casos» lo que ejecuta pytest
después de expandir `@pytest.mark.parametrize`. Por eso hay muchos más casos que funciones.

La suite pytest completa tarda unos 11 s. El caso más lento es
`test_private_copy_stops_a_fifo_with_no_writer`, con aproximadamente 1 s debido a un
timeout intencionado. La suite TypeScript tarda unos 2 s.

### Mapa: qué protege cada archivo

```
src/vva_contracts/core/*        <- test_core.py (unitario)  +  test_ap_crosscheck.py (contra pycocotools)
src/vva_contracts/cli + tasks/* <- test_tasks_e2e.py (CLI real, de extremo a extremo, datos sintéticos)
src/vva_contracts/contracts/*   <- test_schemas_in_sync.py (schemas/*.json == modelos Pydantic)
src/vva_app/common/types.py     <- test_common_types.py
src/vva_app/tools/pixel_budget  <- test_pixel_budget.py
.opencode/skills + opencode.json<- test_skills_consistency.py
.opencode/lib/vva_bridge.ts     <- vva_bridge.test.ts (incluye ida y vuelta real a Python)
.githooks/pre-push, install/*   <- test_audit_tools.py (hook de auditoría, wrapper y script de revisión)
```

---

## 2. Cómo ejecutarlas

```bash
# Python (desde vva/). La primera vez uv crea .venv/ (está en .gitignore)
uv run --extra dev --extra crosscheck pytest -q          # todo
uv run --extra dev pytest -q tests/test_core.py          # un archivo
uv run --extra dev pytest -q -k "pixel_budget and night" # por nombre

# TypeScript (desde vva/.opencode). Necesita .venv con el paquete instalado en vva/
npm ci && npm test
```

Dependencias externas que afectan a los resultados:

| Dependencia | La usa | Qué pasa si falta |
|---|---|---|
| `ffmpeg` / `ffprobe` | `test_stream_probe_on_file`, `test_stream_probe_never_leaks_credentials` | El primero **falla** (no se salta). El segundo **pasa sin comprobar nada real** (ver §5). |
| `pycocotools` (extra `crosscheck`) | `test_ap_crosscheck.py` | Los 8 casos se **saltan** en silencio (`importorskip`). |
| `git` y `bash` | `test_audit_tools.py` | Todo el archivo se salta. |
| `.venv` con el paquete | `vva_bridge.test.ts` | Los tests de ida y vuelta fallan o usan el `python3` del sistema. |

**Importante: nada ejecuta estas pruebas de forma automática.** No hay CI (`.github/` no
existe) y el hook `pre-push` no las ejecuta: lanza un auditor LLM estático cuya
configuración prohíbe ejecutar tests. La única regla está en `AGENTS.md`/`README.md`:
«`pytest -q` must pass», y se cumple a mano.

---

## 3. Infraestructura compartida

### `tests/conftest.py`
- Fixture **`run_cli`**: ejecuta en el mismo proceso el entry point real
  `vva run --workspace <ws>`. Le pasa la petición JSON por stdin, exige que imprima
  **exactamente un** documento JSON y devuelve `(exit_code, json)`. Todos los tests e2e
  dependen de ella. **Necesaria.**

### `tests/builders.py`
Generadores deterministas, con semilla fija, de datos sintéticos. Los usan los tests e2e y
también sirven para regenerar `examples/` (`python tests/builders.py examples`), que es el
workspace que usa el test del bridge TS.

| Builder | Qué genera |
|---|---|
| `make_dataset` | Dataset YOLO con 6 imágenes de train y 4 de val. `leak=True` copia un frame de train en val (fuga); `bad_label=True` escribe una clase fuera de rango. |
| `gt_predictions` | Predicciones iguales al ground truth, con un jitter opcional. |
| `frames_log` / `events_log` | 10 min de detecciones a 10 fps en dos cámaras: un evento real en *front* (100–130 s), falsos positivos aislados y un arbusto en *yard* que parpadea como «person». |
| `timing_log` | Tiempos por frame (inferencia de ~40 ms, ~80 ms de extremo a extremo), con drops opcionales. |
| `make_video` | Clip H.264 de prueba con `ffmpeg` (keyframe cada 20 frames). |

**Necesario.**

---

## 4. Detalle por archivo

Veredictos: **Mantener** · **Fusionar** (con cuál) · **Eliminar** (candidato) · **Mejorar**
(es necesario, pero tal como está no prueba bien lo que pretende).

### 4.1 `tests/test_core.py`: algoritmos puros (13)

Pruebas unitarias de `vva_contracts.core`: geometría, AP, hash perceptual y máquina de
estados de eventos. Son la base de todas las métricas que certifica el proyecto.

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_iou_known_values` | IoU de cajas idénticas = 1, con solape parcial = 1/3 y disjuntas = 0. | Mantener |
| `test_iou_is_invariant_to_anisotropic_scaling` | La IoU no cambia al pasar de coordenadas normalizadas a píxeles (1920×1080). Justifica trabajar en coordenadas normalizadas. | Mantener |
| `test_xywhn_conversion` | Conversión de formato YOLO (cx, cy, w, h) a (x1, y1, x2, y2). | Mantener |
| `test_point_in_polygon_concave` | Punto en polígono con una zona cóncava en forma de «U» (el hueco cuenta como fuera). | Mantener |
| `test_ap_perfect_duplicate_and_missing` | AP = 1 con predicciones perfectas; un duplicado cuenta como FP y no como un segundo TP; sin predicciones, AP = 0 (no indefinido). | Mantener. Se solapa con `test_ap_crosscheck`, pero este siempre se ejecuta y aquel es opcional. |
| `test_banded_search_equals_brute_force` | La búsqueda de casi duplicados por bandas (pHash) da exactamente lo mismo que la fuerza bruta para distancias 0, 3 y 7. | Mantener |
| `test_banded_search_refuses_unguaranteed_distance` | Rechaza una distancia de 8, para la que el algoritmo de bandas no garantiza un resultado exacto. | Mantener |
| `test_streak_needs_k_consecutive_positive_frames` | La alerta solo salta con k = 3 frames positivos consecutivos; un hueco reinicia la racha. | Mantener |
| `test_low_confidence_does_not_count` | Con una confianza de 0,59 (umbral 0,6) nunca hay alerta. | Mantener |
| `test_cooldown_deduplicates_continuous_presence` | Con presencia continua de 12 s y cooldown de 5 s salen alertas en 0,2 s, 5,2 s y 10,2 s. | Mantener |
| `test_time_gap_restarts_the_streak` | Un hueco temporal mayor que `max_gap_s` reinicia la racha. | Mantener |
| `test_zone_uses_bottom_centre` | La pertenencia a una zona se decide por el punto inferior central de la caja («los pies»). | Mantener |
| `test_backwards_time_fails_fast` | Si el tiempo retrocede se lanza `ValueError` en lugar de producir resultados absurdos. | Mantener |

**Conclusión:** no sobra nada. Es un archivo compacto y cada test cubre una regla distinta.

### 4.2 `tests/test_ap_crosscheck.py`: AP frente a pycocotools (1 función, 8 casos)

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_ap_matches_pycocotools[seed 0–7]` | Genera 8 escenas aleatorias (25 imágenes con ruido, duplicados y FP puros) y exige que nuestro AP coincida con el de la implementación oficial de COCO con una tolerancia de `1e-9` en los 10 umbrales de IoU. | **Mantener.** Es la prueba de que «nuestro mAP» significa lo mismo que el mAP de COCO. |

Si `pycocotools` no está instalado se salta en silencio. Ejecuta siempre la suite con
`--extra crosscheck` para no perder esta garantía sin darte cuenta.

### 4.3 `tests/test_schemas_in_sync.py`: schemas versionados (1)

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_versioned_schemas_match_models` | Regenera los JSON Schema a partir de los modelos Pydantic y exige que coincidan byte a byte con `schemas/*.json`: ni archivos que falten, ni sobrantes, ni desactualizados. | **Mantener.** Las skills `vva-*` leen esos schemas; sin este test podrían quedarse desactualizados sin que nada fallara. Si falla, la solución es `vva schemas --output schemas`. |

### 4.4 `tests/test_skills_consistency.py`: skills de OpenCode (9 funciones, 45 casos)

Comprueba que las skills (instrucciones para un modelo pequeño) no contradicen al código.
Hay 12 skills en total, de las cuales 6 son de certificación (`vva-*`).

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_skills_exist` | Existe al menos una skill. Evita que los tests parametrizados pasen «en vacío» si cambia la ruta. | Mantener. Parece trivial, pero es una protección útil. |
| `test_1_frontmatter_and_length` (×12) | El frontmatter es válido, `name` coincide con el directorio, la descripción mide entre 1 y 1024 caracteres, el cuerpo tiene 150 líneas o menos, el prefijo es `vva-` o `dev-` y las `dev-*` no declaran `task`. | Mantener |
| `test_2_registry_coverage` | Cada tarea del registro tiene exactamente una skill `vva-*` y cada skill apunta a una tarea que existe. | Mantener |
| `test_3_tools_subset` (×6) | Las herramientas que nombra la skill están permitidas al agente certificador en `opencode.json`. | Mantener |
| `test_4_forbidden_strings` (×6) | Las skills certificadoras no contienen palabras prohibidas (`bash`, `exec`, `openclaw`, `deepseek`, `offline`…). | Mantener |
| `test_5_examples_validate` (×6) | Cada skill tiene un ejemplo JSON `{task, params}` que valida contra el modelo real de petición (en modo JSON, igual que el bridge). | Mantener. Es el más valioso del archivo. |
| `test_6_schema_paths_exist` (×6) | Los `schemas/…json` que cita la skill existen. | Mantener |
| `test_7_output_rule` (×6) | Cada skill incluye la regla literal «The final answer is the raw JSON document only…». | Mantener |
| `test_8_certifier_is_read_only` | El agente `vva-contracts` deniega todo por defecto y no tiene `edit`, `bash`, `task`, `webfetch` ni `websearch`. | Mantener. Es una garantía de seguridad. |

**Conclusión:** no sobra nada. Puede parecer mucho, pero todas son comprobaciones baratas
sobre texto y cada una evita una forma distinta de que el agente falle en tiempo de
ejecución.

### 4.5 `tests/test_tasks_e2e.py`: de extremo a extremo por la CLI (15)

Cada tarea del registro se ejecuta con datos sintéticos a través del entry point real.

| Test | Tarea | Qué comprueba | Veredicto |
|---|---|---|---|
| `test_dataset_audit_clean_dataset` | DATASET_AUDIT | Un dataset limpio da PASS o WARN, sin fugas y con los conteos de clases correctos. | Mantener |
| `test_dataset_audit_detects_leakage_and_bad_labels` | DATASET_AUDIT | Detecta el casi duplicado entre splits, la fuga por grupo de cámara y la etiqueta fuera de rango, y devuelve FAIL con exit 0 (un FAIL es un informe válido). | Mantener |
| `test_dataset_audit_letterbox_sizes` | DATASET_AUDIT | El tamaño de las cajas se calcula después del letterbox (320×240 → 640). | Mantener. La aserción solo comprueba un límite inferior (≥ 32); podría ser exacta. |
| `test_detection_eval_perfect_predictions` | DETECTION_EVAL | Con predicciones perfectas, mAP50 = mAP50-95 = 1 y P = R = 1. | Mantener |
| `test_detection_eval_refuses_broken_ground_truth` | DETECTION_EVAL | Con un GT roto se niega a evaluar (exit 3) y pide ejecutar antes DATASET_AUDIT. | Mantener |
| `test_detection_eval_rejects_unknown_image` | DETECTION_EVAL | Una predicción de una imagen inexistente da exit 3 e indica `archivo:línea`. | Mantener |
| `test_quant_parity_pass_and_fail` | QUANT_PARITY | Un INT8 con poco jitter da PASS y con mucho jitter da FAIL por `map50_95_drop`. | Mantener |
| `test_rule_replay_tradeoff` | RULE_REPLAY | Política laxa frente a la política por defecto. Fija **a propósito** una limitación conocida: la laxa pierde el evento real por el cooldown. | Mantener. Es un test de regresión documentado (decisión del 2026-10-02). |
| `test_rule_replay_zone_for_unknown_camera_is_rejected` | RULE_REPLAY | Una zona definida para una cámara que no existe (`frnot`) da exit 3. | Mantener |
| `test_stream_probe_on_file` | STREAM_PROBE | Con un clip real: 320×240, h264, 10 fps declarados y medidos, y keyframe cada 20 frames. | **Mejorar.** Necesita `ffmpeg`; hoy **falla** en esta máquina en vez de saltarse (ver §5). |
| `test_stream_probe_env_value_must_be_rtsp` | STREAM_PROBE | Si la variable de entorno no es `rtsp://` (p. ej. `/etc/passwd`), la petición se bloquea por política (exit 4). | Mantener. Es una garantía de seguridad. |
| `test_stream_probe_never_leaks_credentials` | STREAM_PROBE | Con una URL con usuario y contraseña inalcanzable, el informe nunca contiene `admin` ni `S3cr3t`. | **Mejorar.** Sin `ffprobe` pasa sin probar nada (ver §5). |
| `test_pipeline_bench_pass_and_drop_failure` | PIPELINE_BENCH | Los tiempos sanos dan PASS. Con un 5 % de drops y temperatura alta da FAIL con `drop_rate_high` y `thermal_throttle_risk`. | Mantener |
| `test_pipeline_bench_default_budget_is_guide_alarm` | PIPELINE_BENCH | El presupuesto por defecto es 400 ms en p95. Si el presupuesto es justo por debajo del p95 falla; si es exactamente igual, no (comparación estricta `>`). | Mantener. Se solapa un poco con el anterior (el PASS), pero lo que prueba es el límite exacto. |
| `test_timing_rows_must_be_causal` | PIPELINE_BENCH | Si un `t_infer_start` es anterior a `t_capture`, la fila se rechaza con `archivo:línea`. | Mantener |

**Conclusión:** no sobra ninguno. Los dos de STREAM_PROBE hay que arreglarlos, no quitarlos.

### 4.6 `tests/test_common_types.py`: tipos compartidos de la app (22 funciones, 31 casos)

Prueban `FramePacket`, `Detection`, `Track` y `Event`: construcción, validaciones,
inmutabilidad y que no tengan relojes implícitos.

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_frame_packet_valid_construction` | Construcción válida; la imagen se pasa por referencia, sin copia. | Mantener |
| `test_frame_packet_rejects_naive_utc` | Rechaza un `datetime` sin zona horaria. | Mantener |
| `test_frame_packet_rejects_non_utc_offset` | Rechaza un `datetime` con zona horaria que no sea UTC. | Mantener |
| `test_frame_packet_rejects_negative_counters` | Rechaza `frame_idx < 0` y `capture_mono_ns < 0`. | Mantener |
| `test_temporal_fields_have_no_clock_default` | Los campos de tiempo de `FramePacket` y `Event` no tienen valor por defecto: los tipos nunca generan «ahora» por su cuenta. | Mantener. Es una regla de diseño (D5/P1). |
| `test_frame_packet_is_frozen_but_buffer_is_shared` | El dataclass es `frozen` y el buffer se comparte. | **Fusionar** con el siguiente. La parte del buffer repite `packet.image is IMAGE`, que ya comprueba `valid_construction`. |
| `test_frame_packet_does_not_shield_the_image_buffer` | Documenta que `frozen` no impide mutar el array de numpy. | **Fusionar** con el anterior en un solo test: «frozen sí, el buffer no». No prueba un comportamiento deseado, sino una limitación. |
| `test_detection_valid_coordinates` | Detección válida. | Mantener |
| `test_detection_rejects_confidence_out_of_range` (×2) | Rechaza una confianza menor que 0 o mayor que 1. | Mantener |
| `test_detection_rejects_unordered_box` (×2) | Rechaza x2 < x1 o y2 < y1. | Mantener |
| `test_detection_rejects_out_of_range_box` (×3) | Rechaza coordenadas fuera de [0, 1]. | Mantener |
| `test_detection_rejects_non_finite_box` (×3) | Rechaza NaN y ±inf. | Mantener |
| `test_detection_allows_zero_area_box` | Acepta una caja de área 0 (política actual explícita). | Mantener |
| `test_track_valid_construction` | Track válido. | Mantener |
| `test_track_rejects_invalid_state` | Rechaza valores inválidos en cada campo de Track. | Mantener. La comprobación de `age_seconds=-1.0` se repite en el test siguiente, pero el coste es mínimo. |
| `test_track_rejects_non_finite_or_negative_age` (×3) | Rechaza una edad negativa, NaN o inf. | Mantener |
| `test_track_rejects_non_finite_box` (×2) | Rechaza una caja con NaN o inf. | Mantener |
| `test_track_allows_a_predicted_box_outside_the_frame` | Un track sí puede tener una caja fuera de [0, 1] (predicción de M5). | Mantener |
| `test_track_has_no_deferred_expiration_reason` | El campo `expiration_reason` todavía **no** existe. | **Temporal.** Hay que eliminarlo o invertirlo cuando se implemente M5. |
| `test_event_keeps_the_observation_time_verbatim` | `Event` guarda los timestamps que recibe, sin releer un reloj. | Mantener |
| `test_event_rejects_naive_or_unknown_kind` | Rechaza una fecha sin zona horaria y un `kind` desconocido. | Mantener |
| `test_import_does_not_load_hardware_runtime` | Importar los tipos no carga `hailo_platform`. | **Mejorar.** Tal como está casi no prueba nada (ver §5). |

### 4.7 `tests/test_pixel_budget.py`: presupuesto de píxeles (64 funciones, 192 casos)

Es el archivo más grande. Calcula cuántos píxeles mide una persona en la entrada del modelo
según la óptica, la distancia y el letterbox, y si la zona queda cubierta de día y de noche
(alcance IR). Los valores de referencia usan la fixture del spec M0: frame de 720×576,
`f_px_v = 576`, entrada de 640 px, persona de 1,7 m y `h_min = 32 px`.

**a) Valores cerrados y óptica (13 tests).** Todos se pueden comprobar a mano.

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_model_height_at_ten_metres` | A 10 m la persona mide 87,04 px. | Mantener |
| `test_optical_floor_for_thirty_two_pixels` | El suelo óptico para 32 px está a 27,2 m. | Mantener |
| `test_vertical_fov_produces_the_expected_focal_length` | La función **privada** `_vertical_focal_px` da 576. | Opcional o candidato a eliminar: está acoplado a la implementación y ya lo cubre el valor 87,04. |
| `test_vfov_from_lens_is_the_closed_form` | Calcula el vFOV a partir de la lente y del sensor. | Mantener |
| `test_vfov_from_lens_rejects_invalid_inputs` (×20) | Rechaza valores 0, negativos, booleanos, NaN, inf, texto y `None`. | Mantener |
| `test_vfov_from_hfov_is_the_closed_form_for_16_by_9` | Calcula el vFOV a partir del hFOV con aspecto 16:9. | Mantener |
| `test_vfov_from_hfov_requires_the_scene_aspect_not_array_pixels` | Usar 720×576 en vez de 16:9 se equivoca por un factor SAR de 64/45. Documenta un error fácil de cometer. | Mantener |
| `test_vfov_from_hfov_rejects_invalid_hfov` (×9) | Rechaza valores no válidos de hFOV. | Mantener |
| `test_vfov_from_hfov_rejects_invalid_aspects` (×18) | Rechaza valores no válidos de aspecto. | Mantener |
| `test_guide_worked_table_is_reproduced_with_vertical_fov` (×2) | Reproduce la tabla de la guía: 163,2 px a 5 m, igual a 640×360 que a 1280×720. | Mantener |
| `test_sar_corrected_frame_lowers_the_model_height` | Con un frame corregido por SAR (1024×576) da 61,2 px, que es la relación 45/64. | Mantener |
| `test_doubling_distance_halves_model_height` | Propiedad 1/d: al doblar la distancia, la altura se reduce a la mitad. | Mantener. Es barato y documenta la relación. |
| `test_model_height_follows_the_dominant_frame_side` | El lado dominante del frame determina la escala. | Mantener. Se solapa en parte con `letterbox_scale_uses_the_dominant_frame_side`, pero va a otro nivel. |

**b) Letterbox (3).** `test_letterbox_scale_uses_the_dominant_frame_side`,
`test_letterbox_scale_allows_upscale_below_the_model_input` y
`test_model_input_size_is_a_named_constant_and_overridable`. Los tres prueban casos
distintos (lado dominante, upscale y constante sobrescribible). **Mantener.**

**c) Frontera nocturna (6).** Los tests `ir_beyond…`, `ir_below…`, `ir_equal…wins_the_tie`,
`zone_at_the_inclusive_boundary…`, `zone_beyond…` y `unknown_ir_range…` cubren las seis
ramas de la lógica nocturna: límite óptico, límite IR, empate, frontera inclusiva, zona fuera
de cobertura e IR desconocido (que no se calcula sin dato). **Mantener todos.**

**d) Veredicto diurno (3).** `day_covered_is_true…`, `…is_false…` e
`…is_inclusive_at_the_exact_optical_floor`. Cubren por encima, por debajo y en el límite
exacto. **Mantener.**

**e) Distancia oblicua (4 + 2 de validación).** Hipotenusa 3-4-5, diferencia de altura 0,
objetivo por encima de la cámara y objetivo a nivel del suelo. **Mantener.** El último
también usa 3-4-5, pero prueba que `target_ref_height_m = 0` se acepta mientras que en
otros campos el 0 se rechaza.

**f) Validación de entradas (≈ 140 casos).** Hay matrices de valores no válidos
(0, negativo, `True`/`False`, NaN, ±inf, texto, `None`) para cada parámetro. Cada una
verifica además que el mensaje nombre el campo (`match=field`).

| Test | Veredicto |
|---|---|
| `test_invalid_inputs_raise_value_error` (×4: `ir_range_zero`, `h_min_zero`, `vfov_180`, `distance_nan`) | **Eliminar.** Los cuatro casos ya están en tests más estrictos: `test_ir_range_rejects_invalid_values` (0.0), `test_h_min_rejects_invalid_values` (0.0), `test_vfov_rejects_values_outside_the_open_interval` (180.0) y `test_magnitudes_reject_…[distance_m-nan]`. Además, este no comprueba el mensaje. |
| `test_dimensions_reject_zero_negative_fractional_and_boolean` (×6) | Mantener |
| `test_input_size_rejects_zero_negative_fractional_and_boolean` (×5) | Mantener |
| `test_model_height_rejects_invalid_frame_height` (×5) | Mantener. Se parece al de dimensiones, pero entra por `model_height_px`, que también usa la altura para la focal. |
| `test_magnitudes_reject_…` (×20), `test_h_min_rejects_invalid_values` (×9), `test_vfov_rejects_values_outside_the_open_interval` (×9), `test_slant_distance_rejects_invalid_arguments` (×14), `test_slant_distance_rejects_invalid_target_ref_height` (×8), `test_ir_range_rejects_invalid_values_but_accepts_none` | Mantener |
| `test_overflow_to_non_finite_is_rejected`, `test_extreme_vertical_fov_overflow_is_rejected` | Mantener. Cubren desbordamientos numéricos reales. |

**g) Invariantes de `NightBudget` y `PixelBudget` (10 funciones).** Comprueban que no se
pueda construir un resultado incoherente: frontera ≠ mín(suelo, IR), NOT_EVALUATED con
frontera, `h_min` o distancia distintos entre día y noche, `night_h_px` incoherente,
veredicto diurno no booleano o incoherente.

| Test | Veredicto |
|---|---|
| `test_pixel_budget_rejects_a_covered_night_with_an_uncovered_day` | **Fusionar** con `test_pixel_budget_rejects_an_inconsistent_day_verdict[10.0-False]`: es el mismo escenario (zona a 10 m cubierta de noche y `day_covered=False`), solo cambia el alcance IR (30 frente a 100 m). |
| Resto (`boundary_must_be_the_minimum…`, `not_evaluated…stray_boundary`, `rejects_non_positive…`, `rejects_invalid_h_min_px` ×8, `non_bool_day_verdict`, `night_computed_with_another_threshold`, `night_for_another_zone_distance`, `mismatched_night_h_px`, `inconsistent_day_verdict[30.0-True]`) | Mantener |

**h) Cargador de configuración (9 funciones, 13 casos).** Lee el umbral, rechaza un
archivo inexistente, YAML no válido, claves duplicadas (con un mensaje que incluye clave
y ruta), claves que faltan o desconocidas, un documento que no es un mapa y valores no
válidos; además carga el `configs/pixel_budget.yaml` real. **Mantener todos.** Cada uno
cubre un error distinto del cargador.

**i) Composición y pureza (4).**

| Test | Veredicto |
|---|---|
| `test_compute_pixel_budget_nests_the_night_budget` | Mantener |
| `test_ir_range_does_not_change_the_day_geometry` | Mantener |
| `test_repeated_inputs_produce_identical_results` | **Candidato a eliminar.** Las funciones son puras y sin estado, así que llamar dos veces y comparar casi no puede fallar. Aporta poco. |
| `test_module_import_does_not_load_hardware_or_pipeline_runtime` | **Mejorar.** Tiene el mismo problema que en `common_types` (ver §5). |

### 4.8 `tests/test_audit_tools.py`: herramientas de auditoría (34 funciones, 90 casos)

Es nuevo en este pull. Fija el comportamiento de la parte determinista de la auditoría A6
(`.githooks/pre-push`, `install/vva-audit-run` e `install/vva-review-bundle`) sin root,
sin el usuario `vva-audit` y sin red: repos git sintéticos en `tmp_path` y un `sudo` falso
en el `PATH`.
**Es un archivo exclusivo del propietario:** el builder no debe tocarlo y
`vva-review-bundle` marca cualquier cambio en él.

**Hook `pre-push` (11 funciones, 39 casos)**

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_fast_forward_audits_remote_to_local` | En un push fast-forward se audita exactamente el rango `remote..local`. | Mantener |
| `test_verdict_and_blocking_severities` (×16) | Tabla de informes: APPROVE con FINDINGS a cero pasa; HIGH o CRITICAL, REQUEST_CHANGES, sin veredicto, con texto después del veredicto, sin línea FINDINGS o con una mal formada bloquean; los conteos enormes no desbordan a cero; `00` cuenta como cero; y la regex de etiquetas actúa como red de seguridad si FINDINGS cuenta de menos. | Mantener |
| `test_markdown_wrapped_blocking_severities_still_block` (×13) | `[HIGH]` envuelto en negrita, encabezado, lista, cita, tabla, numeración, mayúsculas mezcladas o en español (`[ALTA]`, `[CRÍTICO]`) también bloquea. | Mantener |
| `test_a_severity_mentioned_mid_sentence_does_not_block` | Mencionar `[HIGH]` en medio de una frase no bloquea; `[ALTERNATIVA]` tampoco. | Mantener. Es el contrapeso del test anterior. |
| `test_non_fast_forward_to_default_branch_is_blocked_without_auditing` | Un force push a `main` se bloquea sin auditar. | Mantener |
| `test_rewind_of_default_branch_is_blocked` | Retroceder `main` se bloquea. | **Fusionar** (opcional) con el anterior en un test parametrizado: los dos recorren la misma rama del script. |
| `test_force_push_to_other_branch_audits_what_it_adds` | En otra rama, un force push audita solo lo que añade desde el ancestro común. | Mantener |
| `test_rewind_of_other_branch_has_nothing_to_audit` | Retroceder otra rama: no hay nada que auditar y pasa. | Mantener |
| `test_annotated_tag_on_new_commit_is_peeled` | En un tag anotado se resuelve el commit y se audita `base..commit`. | Mantener |
| `test_ref_that_does_not_match_its_sha_is_blocked` | Si la ref no apunta al SHA anunciado, se bloquea. | Mantener |
| `test_missing_origin_head_is_blocked` | Sin `origin/HEAD` se bloquea (fail closed). | Mantener |

**Wrapper `vva-audit-run` (6 funciones, 9 casos)**

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_wrapper_checkout_drops_agent_config_at_any_depth_and_prompts_only_at_root` | El checkout elimina a cualquier profundidad `AGENTS.md`, `CLAUDE.md`, `opencode.json(c)`, `.opencode`, `.claude` y `.agents`, y `prompts/` solo en la raíz. Deja `AGENTS.md.txt`, por ejemplo. | Mantener |
| `test_wrapper_rejects_an_excluded_name_left_in_the_checkout` | Si queda un nombre excluido, sale con exit 11. | Mantener |
| `test_wrapper_rejects_a_root_prompts_dir_left_in_the_checkout` | Si queda `prompts/` en la raíz, sale con exit 11. | Mantener (lista distinta a la del anterior) |
| `test_wrapper_rejects_a_commit_missing_from_the_bundle` | Si un commit no está en el bundle, sale con exit 10. | Mantener |
| `test_wrapper_etc_tree_check_rejects_files_not_owned_by_root` | La configuración en `/etc` debe pertenecer a root (exit 8). Se salta si se ejecuta como root. | Mantener |
| `test_wrapper_rejects_malformed_ranges` (×4) | Un rango mal formado (longitud, mayúsculas o vacío) sale con exit 2. | Mantener |

**Script de revisión `vva-review-bundle` (17 funciones, 42 casos)**

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `test_review_refuses_to_run_outside_home_before_running_git` | Fuera del repo de confianza se niega a ejecutarse antes de llamar a git. | Mantener |
| `test_review_passes_a_clean_branch` | Una rama limpia pasa. | Mantener |
| `test_review_flags_protected_paths` (×23) | Marca cada ruta protegida: config de agentes, prompts, hooks, `install/`, docs de seguridad, este mismo test, `conftest.py`, `pyproject.toml`, `pytest.ini`, `tox.ini`, `setup.cfg`, `.gitattributes` y `.gitmodules`. | Mantener |
| `test_review_reports_refs_that_are_not_branches` | Lista los tags del bundle y no los importa nunca. | Mantener |
| `test_review_ignores_a_smuggled_tag_named_like_the_base` | Un tag llamado `main` no puede ocultar un cambio protegido. | Mantener. Cubre un ataque concreto. |
| `test_review_lists_head_of_an_all_bundle_as_not_imported` | En un bundle `--all`, HEAD se lista como no importado. | Mantener |
| `test_review_rejects_an_unknown_base` | Una base desconocida sale con exit 2. | Mantener |
| `test_review_rejects_a_branch_name_outside_plain_ascii` | Un nombre de rama que no sea ASCII sale con exit 4 y no se importa nada. | Mantener |
| `test_review_reads_a_private_copy_and_leaves_the_mailbox_untouched` | Trabaja sobre una copia privada y no modifica el buzón. | Mantener |
| `test_review_rejects_a_copy_that_is_not_a_regular_file` | Si el archivo se sustituye por un symlink en mitad de la operación, sale con exit 4. | Mantener |
| `test_private_copy_stops_a_fifo_with_no_writer` | Un FIFO sin escritor no bloquea la copia (timeout). | Mantener |
| `test_private_copy_stops_a_fifo_with_an_endless_writer` | Un FIFO con escritor infinito se corta por tamaño, sin ruido de job control. | Mantener |
| `test_private_copy_rejects_a_regular_file_over_the_size_limit` | Rechaza un archivo que supere el límite de tamaño. | Mantener |
| `test_private_copy_rejects_a_symlink` | Rechaza un symlink. | Mantener. Es la versión unitaria del test del symlink de arriba. |
| `test_private_copy_copies_a_regular_file` | Copia un archivo normal y el resultado no es un symlink. | Mantener |
| `test_review_rejects_a_bundle_without_branches` | Un bundle solo con tags sale con exit 4. | Mantener |
| `test_review_fails_closed_when_the_wrapper_lists_cannot_be_read` (×5) | Si no puede leer las listas de exclusión del wrapper, falla cerrado (exit 5). | Mantener |

**Conclusión:** es denso, pero cada caso fija una decisión de seguridad concreta, casi
todas fechadas en los comentarios del hook. Solo la fusión de los dos tests de «rewind/force
a `main`» es razonable, y por ser un archivo del propietario la decides tú.

### 4.9 `.opencode/tests/vva_bridge.test.ts`: bridge TypeScript ↔ Python (8)

| Test | Qué comprueba | Veredicto |
|---|---|---|
| `environment filter drops unrelated secrets…` | Al proceso Python solo pasan `PATH`, `HOME`, `VVA_ALLOW_NETWORK` y `VVA_CAM_*_SUB_URL`; no pasan API keys, contraseñas ONVIF ni `VVA_PYTHON`. | Mantener. Es una garantía de seguridad. |
| `operator can select an absolute Python interpreter` | Respeta `VVA_PYTHON` cuando es una ruta absoluta. | Mantener |
| `relative Python overrides are rejected` | Rechaza un `VVA_PYTHON` relativo. | Mantener |
| `missing virtual environment falls back to python3` | Si no hay `.venv`, usa `python3`. | Mantener |
| `bridge returns a validated report from real Python…` | Ida y vuelta real con `examples/`: `PipelineBenchReport` con PASS y 1700/1694/6 registros. | Mantener. Las cifras dependen de `examples/`; si se regenera con otros builders, hay que actualizarlas. |
| `Python contract errors are rejected…` | Un presupuesto negativo da `BridgeError` con exit 2 y `contract_violation`, no un «éxito». | Mantener. Es el único test que cubre el exit code 2 de extremo a extremo. |
| `missing interpreter is rejected as a launch error` | Si el intérprete no existe, se rechaza con un error de arranque claro. | Mantener |
| `child dying before stdin is fully written…` | Si el proceso hijo muere antes de leer stdin (EPIPE), se devuelve un `BridgeError` y no se tumba el proceso. | Mantener. Es un test de regresión de un fallo real. |

---

## 5. Problemas detectados al ejecutar

1. **`test_stream_probe_on_file` falla si no hay `ffmpeg`.** Ahora mismo falla en esta
   máquina con `FileNotFoundError: 'ffmpeg'`. Es una dependencia del sistema, no un bug
   del código. Lo correcto es
   `@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")`, igual
   que hace `test_audit_tools.py` con `git` y `bash`, o instalarlo con
   `sudo apt install ffmpeg`.

2. **`test_stream_probe_never_leaks_credentials` da un falso verde sin `ffprobe`.** Sin
   `ffprobe`, la tarea sale con exit 3 y el mensaje «ffprobe not found», que no contiene la
   URL. El test pasa, pero el camino que debe proteger (el stderr de ffprobe con la URL
   pasado por `redact()`) nunca se ejecuta. Propuesta: saltarlo sin `ffprobe` y añadir un
   test unitario directo de `vva_contracts.errors.redact()`.

3. **Los tests de «import sin hardware» casi no prueban nada.** Se trata de
   `test_import_does_not_load_hardware_runtime` y
   `test_module_import_does_not_load_hardware_or_pipeline_runtime`. Comprueban
   `"hailo_platform" not in sys.modules`, pero `sys.modules` lo comparte toda la sesión
   de pytest y `hailo_platform` ni siquiera está instalado en la máquina de desarrollo,
   así que siempre pasan. Para que sirvan, ejecútalos en un subproceso limpio:
   `python -c "import vva_app.common.types, sys; assert 'hailo_platform' not in sys.modules"`.
   Mejor todavía, bloquea el import con un `sys.meta_path` que falle.

4. **El crosscheck COCO se puede perder sin aviso.** Sin `--extra crosscheck`, los 8
   casos se saltan y pytest solo lo indica como «skipped».

---

## 6. Resumen de recomendaciones

### Candidatos a eliminar

| Test | Motivo |
|---|---|
| `test_pixel_budget.py::test_invalid_inputs_raise_value_error` (4 casos) | Duplicado exacto de casos que ya están en tests de validación más estrictos. |
| `test_pixel_budget.py::test_repeated_inputs_produce_identical_results` | Comprueba el determinismo de una función pura; casi no puede fallar. |
| `test_pixel_budget.py::test_vertical_fov_produces_the_expected_focal_length` (opcional) | Prueba una función privada; el valor ya está cubierto por los valores cerrados. |
| `test_common_types.py::test_track_has_no_deferred_expiration_reason` (cuando llegue M5) | Test temporal: dejará de tener sentido al implementar M5. |

### Candidatos a fusionar

| Tests | Cómo |
|---|---|
| `test_frame_packet_is_frozen_but_buffer_is_shared` + `test_frame_packet_does_not_shield_the_image_buffer` | Un único test: «frozen, pero el buffer se comparte y es mutable». |
| `test_pixel_budget_rejects_a_covered_night_with_an_uncovered_day` + `test_pixel_budget_rejects_an_inconsistent_day_verdict[10.0-False]` | Mismo escenario; basta con uno de los dos. |
| `test_non_fast_forward_to_default_branch_is_blocked_without_auditing` + `test_rewind_of_default_branch_is_blocked` | Un test parametrizado. Es un archivo del propietario: decisión tuya. |

### A mejorar (necesarios, pero hoy no prueban bien)
- `test_stream_probe_on_file`: añadir `skipif` si no hay `ffmpeg`.
- `test_stream_probe_never_leaks_credentials`: añadir `skipif` si no hay `ffprobe` y un test unitario de `redact()`.
- Los dos tests de import sin hardware: ejecutarlos en un subproceso limpio.

El ahorro en tiempo de ejecución sería insignificante (la suite tarda 11 s). Estos cambios
sirven para reducir ruido y mantenimiento, no para ganar velocidad.

### Huecos de cobertura (lo que falta, más importante que lo que sobra)

| Módulo | Situación | Prioridad |
|---|---|---|
| `vva_contracts/paths.py` (`resolve_in_workspace`) | **No tiene ningún test.** Es la política que impide que una petición del modelo salga del workspace (rutas absolutas, `..`, symlinks hacia fuera). Su docstring dice que «tests cover it once», pero ese test no existe. | **Alta** (seguridad) |
| `vva_contracts/errors.py::redact` | Solo se prueba de forma indirecta y, sin `ffprobe`, no se prueba en absoluto (ver §5.2). | **Alta** (seguridad) |
| `readers/jsonl.py`, `readers/yolo.py` | Solo se prueban a través de los tests e2e. | Media |
| `core/stats.py` (`percentile`, `safe_ratio`, `parse_rational`), `fingerprint.py` | No tienen tests directos. | Baja |
| Ejecución automática | No hay CI y el pre-push no ejecuta tests; todo depende de ejecutarlos a mano. | Media |
