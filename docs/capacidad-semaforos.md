# Capacidad de los cruces con semáforo (14-12-2026)

**Por qué.** En todos los sectores cribados (`docs/busqueda-sector-e4.md`, `docs/revision-realismo-2026-12.md`) los semáforos
trabajan con grado de saturación x p90 ≈ 0,4 y el ciclo de Webster sin piso tiene mediana ~27 s, mientras que el centro real
de La Serena funciona con ciclos de 80–120 s en punta y con colas. La hipótesis era que el simulador les da a los semáforos más
capacidad que la real. Este documento la revisa (auditoría y mediciones), agrega banderas de realismo
(`SimulationConfig.signal_realism`, apagadas por defecto) y mide su efecto en centro-este y en Aguirre v2.

## 0. Resumen

1. **El núcleo no le regala capacidad a los semáforos.** Medido en un cruce saturado: 1.640 veh/h/pista con la mezcla (1.813 solo
   autos), arranque perdido 2,7–2,9 s y casi nada de uso del amarillo (0,2–0,8 s): **8,4–9,4 s perdidos por etapa**, más que los 6 s
   que supone Webster y que la referencia HCM. La izquierda permitida contra flujo opuesto ya existía y es severa (−31 % con 20 % de
   virajes). Lo que falta son los **peatones** (verde mínimo y conflicto con los virajes); fases de 3–4 etapas y paraderos tampoco
   están.
2. **El desajuste estaba en Webster**: con 1.800 veh/h y 6 s por etapa cree que el cruce tiene ~24 % más capacidad. Corregido
   ((a)+(b), solo Webster y diagnósticos): ciclo 41 → 54 s en centro-este (40 → 48 s en Aguirre v2 con (a)), TTI de Webster −12 % y
   −9 %, Webster pasa a ser el mejor plan fijo (M5 0 %). La holgura de 13,9 % de centro-este era Webster mal calibrado; el −10 %
   de `e4-ce` contra Webster se mide contra ese Webster débil.
3. **Peatones** (banderas nuevas): el verde mínimo peatonal lleva el ciclo común a 62–69 s y deja a max-pressure empatado con
   Webster; el conflicto de virajes con peatones suma +25 % de TTI, hace que el mejor plan fijo sea el de 120 s (como en el centro
   real) y abre 10–14 % de margen contra Webster en ambos sectores.
4. **x p90 sigue en 0,37–0,52** (M7 no pasa con ninguna variante): Y medio 0,15–0,20. El grado de saturación bajo es de la
   **demanda**, no de la capacidad.
5. Todo queda detrás de `SimulationConfig.signal_realism` (apagado = igual que antes, verificado bit a bit). Recomendación: (a)+(b)
   y verde mínimo peatonal para la próxima corrida; conflicto peatonal cuando haya conteos de peatones.

## 1. Auditoría: cómo se modela hoy la capacidad de un cruce con semáforo

La capacidad no es un parámetro: **sale del comportamiento de los conductores** en el núcleo Rust (`core/src/sim.rs`,
`follow.rs`, `vehicle.rs`) y se mide. Webster (`control.webster_greens`) y los diagnósticos (`scripts/diag_demora.py`) usan en
cambio valores de planificación fijos. Medición nueva: `scripts/capacidad_semaforos.py` (cruce de 4 brazos de 400 m, dos etapas
de 30 s, 4 + 2 s, cada brazo saturado; 1.800 s, 3 semillas; mezcla por defecto: 70 % autos, 15 % motos, 8 % furgones, 4 %
buses, 3 % camiones).

| Elemento | Cómo está hoy | Valor medido / usado | Referencia | Lectura |
|---|---|---|---|---|
| Flujo de saturación por pista (recto) | emergente: IDM/ACC con T 0,9–1,6 s, s0 0,6–1,6 m, aceleración 45–90 % de la del vehículo | **1.813** veh/h/pista solo autos; **1.639** con la mezcla (1 pista); 1.522 por pista con 2 pistas y mezcla | HCM base 1.900 × factores (vehículos pesados ~0,95–0,97, CBD 0,90) → 1.600–1.750; práctica chilena 1.800–1.900 ADE/h | **realista**; ya incluye vehículos pesados y motos |
| Tiempo perdido de arranque l1 | `startup_delay` por conductor (0,6–1,2 s, normal truncada) + 15 % distraídos (+2,5 s lognormal) + reacción del IDM | **2,7–2,9 s** | HCM 2,0 s | algo más alto que la referencia |
| Uso del amarillo (extensión e) | el conductor frena si puede con su desaceleración cómoda (2,0–3,5 m/s²); si no, pasa | **0,2–0,8 s** | HCM 2 s; en Chile el amarillo se usa bastante | **más bajo** que la referencia: el simulador pierde más tiempo al final del verde |
| Entreverde (amarillo + todo rojo) | 4 + 2 s en todos los controladores (`build_osm_city`) | 6 s | práctica chilena habitual 3 s de amarillo + 1–2 s de rojo de despeje (a confirmar en el Manual de Señalización de Tránsito, cap. 4); HCM 4–6 s | dentro del rango, en el borde alto |
| Tiempo perdido efectivo por etapa | l1 + (Y + TR) − e | **8,4 s** (autos), **9,4 s** (mezcla, 1 pista), 6,1 s (2 pistas) | HCM: 2 + 6 − 2 = 6 s; Webster del repo supone **6 s** | el núcleo pierde **más** que lo que Webster supone |
| Capacidad de la etapa (30 s de verde, C = 72 s) | — | **605 veh/h/pista** con la mezcla (12,1 veh por ciclo) | Webster del repo: 1.800 × 30 / 72 = 750 | Webster sobreestima la capacidad ~24 % |
| Pistas y uso | `lanes` de OSM por sentido; pista central izquierda + recto, de vereda recto + derecha, una sola pista: todo; sin pistas exclusivas de viraje (no se leen `turn:lanes`) | `stage_lane_flows` reparte las llegadas por igual entre las pistas | HCM f_LU 0,95 (2 pistas) | Webster no ve el desbalance entre pistas |
| Viraje a la izquierda permitido | ya existe: el que vira cede al flujo opuesto con brecha crítica 5,5 s × (0,75–1,25), impaciencia hasta 0,6 tras 60 s | con 20 % de virajes en pista única y flujo opuesto saturado: **419 veh/h/pista** (−31 %), 1,5 virajes por ciclo; 2 pistas con 15 % izq. + 15 % der.: 370 (−42 %), 0,3 virajes izquierda por ciclo | HCM: ~2 «sneakers» por ciclo con flujo opuesto saturado | **realista**, incluso severo; en el damero de sentido único casi no hay flujo opuesto |
| Viraje a la derecha vs peatones | **no existe** (no hay peatones) | 20 % a la derecha: 628 veh/h/pista (−4 %, solo por la velocidad de giro 3–8 m/s) | HCM f_Rpb ≈ 0,85–0,95 en el centro | **falta** |
| Verde mínimo | `set_plan` y las políticas: 5 s por etapa (A3); Webster `min_green` 5 s; ciclo mínimo 40 s (A46) | 5 s | peatonal: 7 s + ancho / 1,2 m/s (12–25 s) | **falta**: es lo que fija el ciclo mínimo real |
| Fases peatonales y etapas | todos los cruces del recorte tienen **2 etapas** (85 de 85 en centro-este), sin fase peatonal exclusiva ni viraje protegido | — | centro: 2–4 etapas, a veces fase peatonal exclusiva | falta (3–4 etapas queda fuera de este trabajo) |
| Buses y paraderos | detenciones en la pista de vereda en cualquier calle: 50 % de los buses (y 5 % de autos = colectivos, 20 % furgones) paran con probabilidad 0,3 por calle, mediana 20 s; roce de estacionamiento 1 % por calle, 30 s | 4 % de buses en la mezcla | paraderos fijos cerca de los cruces, HCM f_bb | parcial: no hay paraderos fijos ni ubicación respecto del cruce |
| Estacionamiento | solo el roce anterior; no hay pista de estacionamiento ni maniobras | — | HCM f_p 0,8–0,9 con maniobras | parcial |

**Conclusión de la auditoría.** La hipótesis de partida **no se confirma**: por pista y por segundo de verde el núcleo no es
generoso. Su flujo de saturación está en el rango de referencia y pierde *más* tiempo por etapa (8,4–9,4 s) que lo que Webster
supone (6 s) y que la referencia HCM (~6 s), sobre todo porque casi nadie usa el amarillo. Lo que sí está desalineado es **Webster
contra el núcleo**: con 1.800 veh/h y 6 s por etapa, Webster cree que el cruce tiene ~24 % más capacidad de la que tiene, por eso
pide ciclos cortos (la mediana de 27 s) y por eso un plan fijo de 30 s por etapa o un ciclo de 60 s le ganan (−8,5 % y −13,7 % en
centro-este). Lo que falta de verdad son los **peatones**: el verde mínimo peatonal, que es lo que en la calle fija el piso del
ciclo, y el conflicto de los virajes con los peatones. El x p90 ≈ 0,4 se explica sobre todo por la **demanda**: los flujos críticos
por pista de la EOD con crecimiento 1,5 son 20–590 veh/h (Y medio 0,18).

## 2. Cambios (banderas, todas apagadas por defecto)

`SimulationConfig.signal_realism` (dict; `{}` = el modelo de siempre). La variable de entorno `SEMAFOROS_SIGNAL_REALISM`
(nombre de un preajuste o un JSON) fija el valor por defecto, así los scripts que arman su propia configuración
(`compare_controls.py`, `scripts/diag_demora.py`, `validate_policy.py` y sus procesos) corren con las banderas sin cambiarlos.
Preajustes en `config.SIGNAL_REALISM_PRESETS`: `a`, `ab`, `abc`. Código: `src/simulation/signal_realism.py`; núcleo:
`View::crosswalk_busy` en `core/src/sim.rs`, `Behaviour.peds` / `ped_min_green` en `core/src/network.rs`, el piso en
`Core.set_plan` (`core/src/lib.rs`). Script de cribado: `scripts/screen_realism.sh <sector> <etiqueta> <banderas>`; tabla:
`scripts/resumen_realism.py`.

| Bandera | Sub-cambio | Qué hace |
|---|---|---|
| `webster_lost: "measured"` | (a) tiempo perdido | Webster y la x del diagnóstico usan el tiempo perdido que el núcleo pierde: Y + TR + 2,5 s = **8,5 s** por etapa (medido 8,4–9,4 en 1 pista, 6,1 en 2). La x usa el verde efectivo g + Y + TR − 8,5. |
| `intergreen: [3, 2]` | (a) entreverde | Amarillo y todo rojo de todos los controladores. Medido en el cruce: tiempo perdido 9,4 → 7,9 s, capacidad +5 % (606 → 638 veh/h/pista). **Sube** la capacidad, así que no entra en los preajustes; queda para cuando se confirme la norma. |
| `webster_sat: "measured"` | (b) saturación | Webster y la x usan **1.646** veh/h/pista (la medida con la mezcla) en vez de 1.800. La saturación por tipo de pista ya es emergente en el núcleo (vehículos pesados, motos, velocidad de giro, izquierda permitida); el ancho de pista no está en OSM y no se modela. |
| `ped_min_green: true` | (c) verde mínimo peatonal | Los peatones caminan con la etapa paralela y cruzan las calles que no son paralelas a ella (> 30°). Verde de la etapa ≥ `ped_walk_s` + ancho mayor cruzado / `ped_speed_ms` = **7 s + W / 1,2 m/s**, con W = pistas totales × 3,5 m (+ `ped_extra_m`, p. ej. una pista de estacionamiento). Se aplica a los verdes fijos, al verde mínimo en modo externo (max-pressure, `ActuatedPolicy`), a `Core.set_plan` (la red no puede bajar de ahí) y a Webster (`stage_min_greens`: el ciclo crece hasta dar a cada etapa su piso y a las demás el grado de saturación de Webster). |
| `ped_conflict: true`, `ped_flow_h` (300) | (c) conflicto peatonal | Los virajes (derecha e izquierda) cruzan el paso peatonal de la calle de salida mientras corre el «camina» paralelo (los primeros 7 + W / 1,2 s del verde): el núcleo los detiene en la línea mientras el paso está ocupado. Primero el pelotón que esperó en rojo (2 s + W / 1,2, si llegó alguien: 1 − e^(−q·rojo)); después, segundo a segundo, ocupado con la ocupación del HCM (v_pedg / 2000; 0,4 + v_pedg / 10.000 sobre 1.000 peatones/h; tope 0,9). Sorteos por hash de (nodo, salida, inicio del verde, segundo): todos los vehículos ven los mismos peatones y la secuencia aleatoria del núcleo no cambia. Medido en el cruce, 20 % a la derecha: 628 → **560** veh/h/pista (−11 %) con 300 peatones/h, 548 (−13 %) con 600. |
| — | (d) izquierda permitida | **Ya existía** (cede al flujo opuesto por brecha, ver auditoría). No se cambió. |
| — | (e) buses con paraderos | No se implementó: ver sección 5. |

## 3. Antes y después

Procedimiento: `scripts/screen_realism.sh` = el cribado de `docs/busqueda-sector-e4.md` (sección 4.1) con la variante encendida:
Webster recalculado con la variante (flujos del plan de la red, **5 semillas**), descomposición + sensibilidad + M1–M8 (**3
semillas** 3001–3003) y max-pressure (3 semillas). Hora 7 estática, escenario **c0** (la línea base de centro-este tiene también
`punta-sube`; las variantes, por el límite de CPU del día — 1 proceso al 100 % —, solo c0, salvo `a` en centro-este). Los ciclos
de la sensibilidad (C40…C120) se arman con los parámetros de la variante. «Webster por grupo» = el ciclo que pediría cada grupo
por sí solo con los pisos peatonales, antes del ciclo común. Sensibilidad y max-pressure en % de TTI B abierto contra el Webster
de la misma variante (negativo = mejor que Webster). Ruido entre planes con 3 semillas: ±4 %.

### 3.1 La Serena centro-este (85 semáforos), c0

| | apagado | (a) tiempo perdido | (a)+(b) saturación | (a)+(b)+verde mín. peatonal | (a)+(b)+(c) peatones |
|---|---|---|---|---|---|
| Ciclo común de Webster | 41 s | 49 s | 54 s | 69 s | **62 s** |
| Webster por grupo p50 / p90 / máx | 28 / 34 / 42 | 37 / 45 / 56 | 37 / 47 / 60 | 48 / 59 / 76 | 48 / 57 / 66 |
| Y medio | 0,18 | 0,18 | 0,20 | 0,20 | 0,17 |
| x p50 / p90 / máx (M7) | 0,20 / 0,41 / 0,73 | 0,25 / 0,48 / 0,73 | 0,27 / **0,52** / 0,82 | 0,23 / 0,45 / 0,74 | 0,19 / 0,41 / 0,64 |
| TTI B abierto de Webster | 4,23 | 3,99 | **3,73** | 3,86 | 4,82 |
| Demora: entrada / semáforos (b) / sin semáforo (c) | 15 / 36 / 29 % | 17 / 31 / 35 % | 17 / 33 / 35 % | 20 / 31 / 32 % | 21 / 32 / 28 % |
| Plan fijo de la red (30 s) | −8,5 % | −3,1 % | +3,5 % | +0,3 % | +2,9 % |
| C60 / C90 / C120 | −13,7 / −6,0 / −7,5 % | −3,0 / −0,7 / −1,0 % | +3,6 / +5,9 / +5,7 % | −1,8 / +0,6 / +2,9 % | +2,1 / **−6,8 / −9,8 %** |
| max-pressure | +10,8 ± 3,0 % | +17,5 ± 1,7 % | +25,5 ± 2,1 % | **−1,8 ± 3,4 %** (gana 2/3) | +5,8 ± 2,1 % |
| M1 / M2 / M3 | 15 / 47 / 55 % | 17 / 36 / 43 % | 16 / 39 / 47 % | 20 / 37 / 46 % | 21 / 39 / 49 % |
| M5 (mejor plan) | 13,9 % (C60) | 3,0 % (C60) | **0 %** (Webster) | 1,9 % (C60) | 9,8 % (C120) |
| M8 | 7/10 | 4/10 | 5/10 | 5/10 | 5/10 |
| Pasa | M1 M2 M5 M8 | M1 | M1 M8 | M1 M8 | M1 M5 M8 |

### 3.2 Aguirre v2 (60 semáforos), c0

| | apagado | (a) tiempo perdido | (a)+(b)+(c) peatones |
|---|---|---|---|
| Ciclo común de Webster | 40 s | 48 s | **58 s** |
| Webster por grupo p50 / p90 / máx | 27 / 32 / 40 | 36 / 43 / 52 | 50 / 59 / 63 |
| Y medio | 0,15 | 0,15 | 0,15 |
| x p50 / p90 / máx (M7) | 0,17 / 0,40 / 0,69 | 0,24 / 0,46 / 0,74 | 0,15 / 0,37 / 0,56 |
| TTI B abierto de Webster | 3,85 | **3,50** | 5,07 |
| Demora: entrada / semáforos / sin semáforo | 18 / 27 / 32 % | 9 / 30 / 38 % | 21 / 29 / 26 % |
| Plan fijo de la red (30 s) | +8,1 % | +18,9 % | +8,1 % |
| C60 / C90 / C120 | −2,6 / +3,7 / +7,5 % | +7,2 / +11,7 / +16,0 % | +4,6 / −3,5 / **−13,7 %** |
| max-pressure | +22,0 ± 1,5 % | +34,3 ± 5,9 % | +3,1 ± 4,4 % (gana 1/3) |
| M1 / M2 / M3 | 18 / 34 / 42 % | 8 / 38 / 42 % | 21 / 39 / 50 % |
| M5 (mejor plan) | 3,5 % (C40) | **0 %** (Webster) | 13,8 % (C120) |
| M8 | 4/10 | 4/10 | 4/10 |
| Pasa | M1 | M1 | M1 M5 |

(b) sola no se corrió en Aguirre (CPU); en centro-este suma 5 s de ciclo y −6,5 % de TTI sobre (a).

### 3.3 Lectura

1. **(a) y (b) son un arreglo de Webster, no del simulador**, y es el de mayor efecto en la línea base: con el tiempo perdido y la
   saturación que el núcleo tiene de verdad, Webster pide 49–54 s en vez de 40–41 s, su TTI baja **12 %** en centro-este (4,23 →
   3,73) y **9 %** en Aguirre v2 (3,85 → 3,50), y pasa a ser el mejor plan fijo probado (M5 = 0 %). La «holgura» de 13,9 % que
   centro-este mostraba contra Webster (sección 8 de `docs/busqueda-sector-e4.md`) **era Webster mal calibrado**, no margen para un
   controlador. Consecuencia directa para `e4-ce`: entrena y se evalúa contra el Webster de 41 s; su −10 % contra Webster en la
   generación 5 es en buena parte esa diferencia (el plan fijo de 30 s ya le ganaba a ese Webster por 8,5 %).
2. **(c) peatones** es el único cambio que quita capacidad: TTI +29 % en centro-este (sobre (a)+(b)) y +45 % en Aguirre (sobre (a)).
   Separado en centro-este: el **verde mínimo peatonal solo** sube el ciclo común a 69 s (lo fija el cruce más ancho; por grupo, mediana
   48 s), cuesta +3,5 % de TTI y es la primera variante en que max-pressure empata con Webster (−1,8 ± 3,4 %, gana 2 de 3); el
   **conflicto de los virajes** pone el resto (+25 %).
   Los ciclos llegan a **58–62 s** (por grupo, mediana 48–50 s) y el mejor plan fijo pasa a ser el de **120 s** (−10 % y −14 % contra
   Webster), que es lo que se ve en el centro real (80–120 s). Webster queda corto porque no ve el conflicto peatonal de los virajes:
   cada inicio de verde pierde el pelotón de peatones, un tiempo perdido por ciclo que se amortiza con ciclos largos. Aparece
   holgura real (M5 10–14 %, ambos sectores) y max-pressure se acerca a Webster (+3 a +6 %).
3. **El grado de saturación no sube a 0,6** con ninguna variante (x p90 0,37–0,52; con peatones baja porque los ciclos crecen).
   Y medio 0,15–0,20 no cambia: los flujos críticos por pista de la demanda EOD son bajos. **M7 no pasa** y no va a pasar ajustando
   la capacidad; lo que falta es demanda calibrada con conteos (`docs/busqueda-sector-e4.md`, sección 5, punto 2).
4. Con peatones el peso de los semáforos en la demora (M2 39 %) se mantiene y sube la espera de entrada (M1 21 %): la red completa
   pierde capacidad, no solo los semáforos.

## 4. Recomendación para el próximo entrenamiento

- **Encender (a) + (b)** (`webster_lost: "measured"`, `webster_sat: "measured"`, preajuste `ab`): no cambia la dinámica, solo
  Webster y los diagnósticos; recalcular `controls-<sector>-c40.json` con él antes de usarlo como maestro de imitación y como
  referencia. Sin esto, la comparación contra Webster sobreestima lo que gana la red (~10 %).
- **Encender también el verde mínimo peatonal** (`ped_min_green`): tiene base normativa (7 s + W / 1,2 m/s), lleva el ciclo
  común a 69 s, cuesta poco (+3,5 % de TTI) y deja a un controlador adaptativo simple a la par de Webster (max-pressure −1,8 ±
  3,4 %): un banco de pruebas más justo. La red lo respeta por construcción (`Core.set_plan`).
- **El conflicto peatonal** (`ped_conflict`) dejarlo para cuando haya conteos de peatones: es el cambio más grande (+25 % de TTI) y
  el menos calibrado (300 peatones/h y el modelo del pelotón son supuestos). Si se enciende, la referencia honesta es **el mejor plan
  fijo** (C120) además de Webster, o un Webster que cuente el conflicto (sección 6).
- **No** encender `intergreen: [3, 2]` hasta confirmar la norma: sube la capacidad (+5 % por etapa).
- Cambiar la corrida en curso no: `e4-ce` sigue con todo apagado (por defecto) y su resultado vale para el modelo de hoy.

## 5. Buses con paraderos (diseño, no implementado)

Hoy los buses (4 % de la mezcla) y colectivos paran en la pista de vereda de cualquier calle (A14: 50 % de los buses, probabilidad
0,3 por calle, mediana 20 s), sin paradero fijo. Propuesta: (1) paraderos de OSM (`highway=bus_stop`, `public_transport=platform`)
proyectados a la calle más cercana en el importador, con su distancia a la línea de detención; (2) líneas de buses como rutas fijas
(GTFS del Gran La Serena si existe; si no, las relaciones `route=bus` de OSM) con frecuencia en punta; (3) en el núcleo,
`stop_at` en cada paradero de la ruta (el mecanismo de detención en la vereda ya existe) con tiempo de detención = 5 s + 2,5 s ×
pasajeros; (4) Webster/diagnóstico con el factor HCM de bloqueo por buses (f_bb = (N − 14,4 N_B / 3600) / N) para paraderos a
menos de 75 m del cruce. Efecto esperado: pequeño en la red (pocos buses por pista), alto en los 3–5 cruces de Balmaceda / Av.
Francisco de Aguirre con paraderos cerca de la esquina. Esfuerzo: ~1 día (importador y rutas) + calibración de frecuencias.

## 6. Decisiones abiertas y límites

- **Qué banderas para la próxima corrida** (sección 4): (a)+(b) solas, o (a)+(b)+(c).
- **Calibrar los peatones**: 300 peatones/h por paso es un valor inicial; el pelotón ocupa todo el paso (2 s + W / 1,2), y en el
  cruce de prueba el conflicto pesa ~1,5 veces lo del HCM (−11 % contra −7,5 % con 20 % de virajes a la derecha). Conteos de peatones
  del centro lo fijarían. `ped_extra_m` (estacionamiento) no se probó: subiría el piso peatonal ~2 s por pista de 2,5 m.
- **Webster con conflicto peatonal**: sumar al tiempo perdido de cada etapa la fracción de virajes × pelotón (o usar el f_Rpb del
  HCM en la saturación) para que la referencia no quede corta con (c).
- **Entreverde**: confirmar en el Manual de Señalización de Tránsito (cap. 4) si 3 + 2 s; hoy 4 + 2.
- Límites: 3 semillas (±4 % entre planes) y solo c0; el tiempo perdido «medido» (8,5 s) es el de un cruce de una pista (con 2 pistas
  6,1 s); la x del diagnóstico usa 1.646 veh/h para todas las pistas y no descuenta el conflicto peatonal de los virajes (subestima x
  en accesos con muchos virajes); 3–4 etapas y pistas exclusivas de viraje siguen sin modelarse; las corridas usaron un núcleo compilado aparte
  (`build/realism-core`); después se instaló en `.venv` el núcleo de `b91a234` (con A52), verificado bit a bit con todo apagado
  (Webster c0, centro-este, semilla 3001: TTI B abierto 4,29668, 8.470 viajes, igual que `results/diag-la-serena-centro-este.json`).

Archivos: `results/realism/<variante>/{controls,diag,mp}-<sector>*.json`, `results/realism/resumen-<sector>.json`; mediciones del
cruce en la sección 1 (`scripts/capacidad_semaforos.py`).
