# Núcleo del simulador en Rust

Objetivo: 50–100× tiempo real en Aguirre / Ruta 5 (hoy ~4× en CPython, ~9×
en PyPy con la red cargada), para que entrenar la red sea viable
(docs/supuestos-modelo.md, punto 15). Decidido el 09-12-2026: se compila
**todo el paso de simulación**; el simulador Python queda como referencia.

## Reparto

| | Python (se queda) | Rust (`core/`, módulo `semaforos_core`) |
|---|---|---|
| Red | importar OSM, armar la ciudad, geometría de movimientos y conflictos, etapas de semáforos | recibe todo ya calculado, en arreglos |
| Demanda | matriz EOD, puntos de entrada y salida, mezcla de vehículos | llegadas, elección de destino, entrada a la red |
| Población | distribuciones (config) | sortea vehículos y conductores |
| Paso | — | semáforos, decisión en el cruce, seguimiento, cambios de pista, motos, detenciones, traspaso entre calles, salidas |
| Rutas | — | A*/Dijkstra, elección de ruta por perfil |
| Métricas | agregados, reportes, TTI de episodio | acumuladores por paso (demora, detenciones, llegadas, colas, desborde, viajes) |
| Control | controles de referencia, red neuronal | `request_stage`, observaciones |

La frontera se cruza una vez por decisión (cada ~5 s), no por vehículo ni por
paso: `step(segundos)`, `observe()`, `request_stage()`, `window()`.

## Datos

Estructura de arreglos con índices enteros en vez de objetos con UUID:

- calles: largo, polilínea, pistas por sentido, permisos de viraje por pista,
  velocidad; nodos de inicio y fin;
- cruces: posición, distancia a la línea de detención, calles prioritarias;
- movimientos (cruce, calle de entrada, calle de salida): viraje, rumbos de
  entrada y salida, puntos de la cuerda; matriz de conflictos precalculada
  en Python con `movements_conflict`;
- controladores: etapas (qué movimientos otorgan), verdes, amarillo, todo
  rojo, modo;
- vehículos: un `Vec<Vehicle>` con reutilización de lugares; pistas como
  listas de índices ordenadas por posición.

## Determinismo

RNG propio (PCG/xoshiro) sembrado por la semilla del `EnvSpec`. No se busca
igualar número a número al simulador Python (otro RNG, otro orden de
operaciones), sino **las mismas medidas en distribución**.

## Validación contra Python

1. Flujo de saturación y tiempo perdido (`capacity.py`): mismos valores ±3 %.
2. Aguirre, escenario estático, 5 semillas: viajes, demora por viaje, TTI A y
   B, desborde y espera de entrada dentro de la dispersión entre semillas de
   Python.
3. Sin solapamientos ni conflictos en la caja fuera de lo que da Python.
4. Los tests de comportamiento (`tests/`) corren contra los dos motores.

## Etapas

1. Crate y puente: red, semáforos y vehículos que avanzan por una calle con
   seguimiento (sin cruces). Medir velocidad.
2. Cruces: decisión en la línea (semáforo, salida llena, preferencia),
   caja, traspaso, rutas fijas.
3. Cambios de pista, motos, detenciones, distracción, amarilla.
4. Demanda y elección de ruta; métricas y TTI.
5. Validación, `EnvSpec(engine="rust")`, workers y controles sobre Rust.

## Etapa 2: cruces con rutas fijas (hecha)

`core/src/sim.rs` porta `_decide` completo (semáforo por movimiento,
amarilla, salida llena con `_rearmost_on_entry` y seguimiento al último de la
salida, ceda el paso con `_must_yield` / `_other_has_priority` / brecha
crítica con impaciencia / rompe-bloqueos / `_can_stop_comfortably`, pista
que no permite el viraje), la caja (`_box_occupancy`, entrada al pasar la
línea, salida cuando la cola deja la caja, contador `box_conflicts`),
frenado para el viraje (rumbo con `Street.pose`), entrada al destino,
`_transfer_vehicle` con `wait_at_end`, `_place_on_street`,
`_incoming_too_close` y `_despawn_vehicles` (tiempo máximo y fuera del mapa).

- Ruta = lista de sentidos (`2*calle+sentido`) en el vehículo, la actual en
  `route[ri]`; se inyecta como lista de calles (`fast_export.route_streets`)
  con `Core.inject_route`, que hace lo de `_finish_spawn` (devuelve None si
  el lugar está ocupado: la cola de entrada queda en quien llama).
- Orden de actualización: el de aparición, como Python. Pista por pista
  desfasaba un paso al primero de la cola respecto del que acababa de cruzar
  (+0,2 s de tiempo perdido); con el orden de Python el pelotón con rutas
  coincide exacto.
- `fast_replay.py`: corre Python con su demanda, graba cada entrada (vehículo,
  conductor, ruta) y la reproduce en Rust. Es la base de la comparación en
  Aguirre y de `core/bench.py`.

Simplificado hasta la etapa 3: sin cambios de pista, así que al entrar a una
calle se usa solo una pista que permita el viraje siguiente (Python, si
ninguna tiene espacio, entra a otra y cambia después; aquí espera al final
de la calle: `Core.lane_fallback` activa el comportamiento de Python).
La pista equivocada (`lane`) y su contador están portados, sin el
`_reroute_for_lane`. Sin motos que filtran, detenciones ni distracción
(`fast_replay.STAGE2_CONFIG` las apaga en Python para comparar).

## Etapa 3: cambios de pista, motos, detenciones, distracción (hecha)

Portado de `simulator.py` / `population.py` a `core/src/sim.rs` y
`vehicle.rs`:

- **Orden de las pistas por posición en cada paso** (`_lanes`): las motos
  que filtran adelantan dentro de la pista, así que las listas se reordenan
  al empezar el paso (empates: orden de aparición, como el sort estable de
  Python).
- **MOBIL** (`_change_lanes`, `_try_lane_change`, `_desired_speed`):
  obligatorio cuando la pista no permite el viraje siguiente (una pista
  hacia la permitida más cercana, frenada del nuevo seguidor ≤ 4 m/s²);
  voluntario hacia una vecina que también lo permite, fuera de los 20 m
  antes de la línea, con ganancia neta de cortesía ≥ 0,3 m/s² (frenada
  ≤ 3 m/s²); enfriamiento de 3 s; pedidos de entrada (`_merge_requests`)
  que los conductores con agresividad < 0,8 atienden abriendo hueco.
  `Core.lane_fallback` queda **encendido por defecto**: si ninguna pista
  correcta tiene espacio entra a otra y cambia después, como Python.
- **Motos que filtran** (`_moto_filtering`): limitadas a
  `moto_filter_speed_ms`, nadie las sigue y ellas no siguen a la cola lenta
  que pasan; fuera de `_resolve_overlaps` y de `Core.min_gap()`.
- **Detenciones en la pista de la orilla** (`_roll_kerb_stop` al entrar a
  cada calle por traspaso, no al aparecer, igual que Python): obstáculo
  fijo hasta detenerse, luego `stop_until`; se cancela si se pasó o dejó
  la pista de la orilla.
- **Distracción** al detenerse en rojo (probabilidad y lognormal, se
  rearma al pasar de 2 m/s). La reacción a la amarilla
  (`yellow_react_until`) y los tipos de conductor ya venían de la etapa 2;
  ahora el sorteo de `Vehicle::sample` agrega `stopper` y `filters`
  (`population.sample_vehicle`) con las cuotas exportadas en `config`
  (`network::Behaviour`).
- **Replay con todo encendido**: `fast_replay.recording_sim(..., base=FULL_CONFIG)`;
  `vehicle_params` pasa además `stopper`, `filters` y `driver_type`, así que
  Rust reproduce lo que Python sorteó por vehículo; lo que se sortea por
  calle o por detención (detenciones, distracción, amarilla, factor de
  velocidad) lo sortea Rust con su RNG. Sin `params`, Rust sortea todo.
- Contadores nuevos: `Core.lane_changes`, `Core.lane_give_ups`; `state()`
  trae `filtering`, `vclass`, `kerb_stopped`.

Simplificado / pendiente:

- `_reroute_for_lane` necesita el router: `View::reroute_for_lane` es el
  gancho (hoy devuelve `false`) y `lane_give_ups` cuenta los vehículos que
  llegan a los 15 s atascados. Sin re-planificar, esperan en la línea a que
  el cambio obligatorio salga (los pedidos de entrada lo destraban). En
  Aguirre son ~10 en 300 s en ambos motores.
- En el replay, la elección de ruta en el camino (navegadores, erráticos)
  ocurre solo en Python; Rust sigue la ruta con que entró el vehículo.
- `lane_shift` (desplazamiento lateral para dibujar) no se porta.
- Detalle de orden: Python recorre las pistas en el orden del dict; Rust
  por índice global. Cambia a quién se procesa primero, no las reglas.

Validación (tests en `tests/test_rust_core.py`):

| Medida | Python | Rust |
|---|---|---|
| Flujo de saturación, solo autos con distracción | 1.834 veh/h/pista | 1.844 (6 semillas × 900 s) |
| Flujo de saturación, mezcla por defecto | 1.646 | 1.619 |
| Aguirre 300 s, todo encendido: entradas / llegadas | 1.515 / 585 | 1.450 (+65 esperando) / 608 |
| cambios de pista / correcciones de solape / conflictos en caja | 1.403 / 184 / 8 | 1.330 / 184 / 5 |
| Cruce de 2 pistas con detenciones: cambios de pista | 999 | 877 |
| Cruce con 40 % motos: correcciones de solape (al volver a la pista) | 332 | 265 |

Benchmark (`core/bench.py`, Aguirre 300 s, tráfico 1,7, máquina cargada):
Python `Simulator.step` 24.500 veh-paso/s (3,8× tiempo real); Rust
`Core.step` 5,9 M veh-paso/s (948× tiempo real), **241×** por veh-paso. Con
la config de la etapa 2: 6,2 M veh-paso/s; los cambios de pista, motos y
detenciones cuestan ~5 %.

Hallazgo: en el cruce sin semáforo con regla de la derecha en los cuatro
brazos (100 veh/h por brazo) el rompe-bloqueos no siempre destraba y hay
abortos por tiempo. Es del modelo, no del port: Python se traba en 5 de 8
semillas y Rust en 2 de 8 (en la etapa 2, 3 de 8). El test de la etapa 2
exigía 0 abortos y pasaba por la semilla; ahora lo exige solo con calle
prioritaria.

Los valores de Python del flujo de saturación (1.800 s, semilla 1) quedan
fijos en el test porque recalcularlos cuesta ~2,5 min cada uno.

## Etapa 4: Rust autónomo (hecha)

El núcleo corre un episodio completo sin Python en el paso: demanda, rutas,
elección de ruta y métricas. Python arma la ciudad, la demanda EOD y los
planes de semáforos igual que para el simulador Python y los exporta una
vez; Rust solo sortea.

- **API**: `fast_core.build_core(EnvSpec)` es el `build_sim` del núcleo
  (pre-carga, calentamiento, control externo si se pide, primer
  `window()`); `fast_core.core_from_sim(sim, seed)` arma el núcleo sobre un
  `Simulator` ya construido (red, semáforos en su estado actual y demanda;
  los vehículos de Python no se copian: el núcleo hace su propia
  pre-carga). `export_network(sim, demand=True)` agrega el grupo `demand`
  (`fast_export.export_demand`); sin él el núcleo no genera vehículos y
  sigue sirviendo para el replay de las etapas 2–3.
  `Core.step`, `window()` (mismas claves que `TrafficMetrics.window()`),
  `snapshot()`, `tti(unfinished)`, `request_stage`, `set_external`,
  `signals()`, y para la etapa 5 `queues()` (por sentido: vehículos, metros,
  acercándose, desborde), `approach_stats()` (demora, detenciones,
  llegadas por giro, desborde acumulados por acceso), `movement_demand()`
  (por movimiento: en cola / en movimiento / el más cercano dentro de
  `range_m`; por sentido: vehículos en él: lo que necesitan max_pressure,
  actuado y las observaciones por grupo), `census()`, `switches`.
- **Demanda** (`core/src/demand.rs`, `spawn.rs`): llegadas Bernoulli por
  punto de entrada con la tabla OD horaria (mezcla lineal entre horas) o el
  perfil horario, `frozen_hour` (escenario estático: se exportan solo las
  dos horas que mezcla), `traffic_level`, multiplicadores locales por hora;
  elección de destino por la tabla (sin la salida por el mismo borde) o,
  sin fila, por `exit_share` / destinos permitidos / pesos OD. Cola de
  entrada por punto con `requested_at` (la hora en que el viaje se debía),
  `SPAWN_RETRY_S`, `MAX_ENTRY_QUEUE`, `rejected_demand`, `entry_wait_s`,
  `entry_backlog`, `max_vehicles`; `_try_spawn` completo (tipo de
  vehículo por la mezcla del punto, sentido y posición en la calle, ruta a
  la salida de borde o al mejor extremo de la calle destino evitando el
  retorno en U, tiempo óptimo y distancia con el tramo inicial) y
  `_pre_spawn` (`Core.prespawn()`).
- **Rutas** (`core/src/router.rs`): A* con el mismo grafo y el mismo
  orden de adyacencia que `Router` (costo de flujo libre en la salida, en
  metros en `_reroute_for_lane`), `street_between` = la primera arista.
  `route_choice.py` completo: perfiles navegador / apegado / errático con
  las proporciones de config; promedio exponencial por sentido
  (`route_info_window_s`) al dejar cada calle recorrida entera; vista viva
  refrescada cada `route_refresh_s` (al menos lo que lleva el vehículo más
  antiguo en cada calle) y tablas costo-a-destino por Dijkstra inverso,
  en caché hasta el siguiente refresco; umbral mixto (`route_min_gain_s` y
  `route_min_gain_frac`); ruido lognormal del errático. Se decide al
  aparecer y en cada traspaso (`move_to`), y el gancho de la etapa 3 quedó
  conectado: `_reroute_for_lane` re-planifica tras 15 s atascado
  (`Core.lane_reroutes`).
- **Métricas** (`core/src/metrics.rs`): demora contra el límite, detenciones
  con rearme a 2 m/s, llegadas a la caja por giro, colas por pista con la
  misma regla de unión, desborde muestreado cada ~1 s (con la misma suma
  de 0,1 s que Python: cada 11 pasos), viajes, abortos con
  `on_trip_timed`, TTI A (`tti_mean`) y B (`tti_total`), con
  `unfinished=True` (vehículos en curso y espera de los que no han
  entrado), PTI (percentil 95 de la ventana) y `window()`. El tiempo real
  corre desde `requested_at`.

Validación (`tests/test_rust_core.py`): Aguirre con el `EnvSpec` de
`compare_controls.py` (EOD estática de punta, tráfico 1,0, 3.000 vehículos
máximo, plan fijo), 300 s de calentamiento + 600 s medidos, 3 semillas por
motor (`core/autonomous.py`). Python tarda ~6 min por semilla, así que sus
números quedan fijos en el test; Rust corre en vivo (~2 s por semilla).

| Medida (ventana de 600 s) | Python media [min – max] | Rust media [min – max] |
|---|---|---|
| vehículos creados | 1.903 [1.847 – 1.948] | 1.975 [1.952 – 2.005] |
| viajes completados | 1.163 [1.144 – 1.179] | 1.251 [1.124 – 1.402] |
| demora por viaje completado (s) | 136,7 [130,1 – 142,9] | 141,7 [125,7 – 159,7] |
| TTI A (`tti_mean`, con viajes en curso, desde t=0) | 6,38 [5,39 – 8,22] | 5,36 [4,97 – 5,72] |
| TTI B (`tti_total`, con viajes en curso, desde t=0) | 4,09 [3,95 – 4,37] | 3,97 [3,60 – 4,28] |
| TTI A de la ventana | 3,23 [3,02 – 3,50] | 3,09 [3,00 – 3,14] |
| TTI B de la ventana | 3,00 [2,91 – 3,10] | 3,02 [3,01 – 3,02] |
| PTI (p95 de la ventana) | 7,38 [7,09 – 7,80] | 6,80 [6,07 – 7,25] |
| desborde (s) | 8.372 [7.360 – 9.293] | 6.726 [5.223 – 7.856] |
| espera de entrada (veh-s) | 48.247 [33.834 – 72.128] | 40.581 [33.660 – 47.241] |
| detenciones | 6.384 [5.908 – 6.877] | 7.349 [6.750 – 7.729] |
| abortos | 53 [38 – 69] | 51 [33 – 70] |
| demanda rechazada | 372 [317 – 449] | 344 [319 – 373] |

Todo dentro de la dispersión de Python o ±20 %. Lo más alejado: desborde
−20 % y detenciones +15 % (Rust detiene un poco más y desborda un poco
menos; ya en la etapa 3, con las mismas entradas, Rust hacía ~10 % menos
cambios de pista). TTI A con viajes en curso es muy ruidoso en Python
(5,4–8,2): pesa viajes con tiempo óptimo recorrido apenas sobre 1 s. La
pre-carga coincide: Python 149 vehículos, Rust 144 (semilla 1).

Ruta elegida (test sintético: el camino recto a la salida queda en rojo
para siempre y hay un desvío de 1.100 m contra 600 m): con navegadores
Python re-planifica 30–33 veces en 400 s y completa 15–16 viajes; Rust
35–37 y 11–14; con conductores apegados nadie toma el desvío ni llega en
ningún motor. Determinismo: misma semilla, misma ventana exacta.

Benchmark (`core/autonomous.py bench 3600 300`, Aguirre autónomo en
punta, semilla 1, máquina cargada con otras corridas):

| | pared | × tiempo real | veh-paso/s |
|---|---|---|---|
| Rust, 1 h simulada (11.671 vehículos creados, ~1.450 vivos al final) | 15,8 s | **228×** | 3,1 M |
| Rust, primeros 300 s | 0,48 s | 632× | 3,3 M |
| Python, primeros 300 s | 78 s | 3,8× | 19.100 |

En los mismos 300 s, **165×** más rápido; por veh-paso, **171×**. La hora
completa en Python tardaría ~40 min a esa velocidad por veh-paso (la red se
carga: 48 M veh-paso en la hora, ~1.400 vehículos vivos contra 700 a los
300 s). Armar el núcleo (ciudad, demanda EOD, exportación,
pre-carga) toma 0,2 s.

Simplificado / pendiente:

- La pre-carga y la demanda son las de Python, no los vehículos: un
  `core_from_sim` sobre un simulador que ya corrió arranca vacío y hace su
  propia pre-carga.
- Políticas de control (`actuated`, `max_pressure`) y observación por
  grupos: hechas en la etapa 5 (`EnvSpec(engine="rust")`); `build_core`
  sigue siendo el núcleo pelado con plan fijo.
- `DemandModel` sin tabla OD (perfil horario, red de grilla) está portado
  pero solo validado con la tabla EOD estática y el test sintético.

Para la etapa 5:

- `EnvSpec(engine="rust")`: `parallel.build_sim` delega en
  `fast_core.build_core`, y el worker usa un adaptador con la forma de
  `Simulator` que necesitan `worker.py` / `control.py`: `signalised_ids`
  (el orden de los controladores exportados ya es ese), `request_stage(k)`,
  `metrics.window()` / `snapshot()`, `observe()` (rumbo por acceso
  exportable una vez; colas y llegadas de `queues()` / `approach_stats()`)
  y `stage_lane_flows` (llegadas por acceso).
- Políticas: `movement_demand()` ya da lo que leen max_pressure y el
  actuado; conviene portarlas a Rust (actúan cada 1–5 s) o, para empezar,
  correrlas en Python sobre esos arreglos cruzando la frontera cada
  `period` segundos.
- Validación de controles: comparar `compare_controls.py` en los dos
  motores (5 semillas) antes de entrenar sobre Rust.

## Etapa 5: integración (hecha)

`EnvSpec(engine="python"|"rust")`, por defecto `"python"` (sin cambios de
resultado ni de claves de caché para Python). Con `"rust"`,
`parallel.build_sim` delega en `rust_engine.build_rust_sim`, que devuelve un
`RustSim`: la parte de `Simulator` que usan `worker.py` y `control.py`.

- **Adaptador** (`src/simulation/rust_engine.py`): guarda el `Simulator`
  «cáscara» que se exportó (ciudad, etapas, `_approaches`, `_movement`) para
  todo lo estático y lee lo dinámico del núcleo: `time`, `metrics.window()` /
  `snapshot()` / `tti()`, `metrics.queues()` (de `Core.queues()`, con clave
  `(iid, calle)`), `metrics.approaches` (de `Core.approach_stats()`, objetos
  con `arrivals`, `delay_s`…; se rearma solo si avanzó el tiempo),
  `observe()` (el mismo `Simulator.observe` sobre esos datos),
  `request_stage(iid, etapa)`, `set_control_mode`, `signalised_ids` (el
  orden de los controladores exportados). El estado de los semáforos se
  copia a los `SignalController` de la cáscara (`Core.signal_state()`, nuevo:
  etapa, intervalo, tiempo, destino, pedida, cambios) antes de cada decisión
  y al final de cada `advance`, así que `signal_groups`, `stage_lane_flows`,
  `group_observations` y el `switches` del worker corren sin cambios.
- **Controles: se quedan en Python**, las mismas clases de `control.py`.
  `control.movement_demand` y `control.advance` despachan al adaptador
  (`is_rust`): la demanda por movimiento sale de `Core.movement_demand()`
  convertida a los mismos dicts (`demand[iid][(calle, giro, salida)]`,
  `leaving[(iid, calle)]`), y `RustSim.advance` reproduce la grilla de
  pasos de `Policy.run` (`_k`, actúa cuando `_k % every == 0`) pero deja
  correr al núcleo `period` segundos entre decisiones. `policy.prepare`
  (modo externo, verdes mínimo y máximo) se aplica a la cáscara antes de
  exportar. fixed y webster: `apply_fixed_greens` sobre la cáscara antes de
  exportar; `stage_lane_flows` lee las llegadas de `approach_stats`.
  Costo medido (Aguirre en punta tras 900 s de calentamiento, 1.200 s,
  ~1.500 vehículos): actuado (actúa cada 1 s) 0,45 s de política sobre
  4,3 s, **~11 %**; max_pressure (cada 5 s) 0,12 s sobre 4,1 s, **~3 %**.
  Portarlos a Rust ahorraría eso como mucho; queda para cuando la red
  neuronal entrene con muchos entornos.
- **Workers**: `run_many` y `VecSim` usan `parallel.worker_python`: si
  algún spec es `engine="rust"` y el intérprete es PyPy, avisa
  (`UserWarning`) y usa el CPython del que llama (el módulo compilado es
  para CPython). Cada worker importa `semaforos_core` al construir.
- `compare_controls.py --engine rust`: la clave de caché incluye `engine`
  solo si no es `"python"` (las claves Python existentes siguen valiendo),
  la salida es `results/controls-<red>-rust.json`, y la tabla agrega TTI A
  (`tti_mean`), TTI B (`tti_total`) y PTI de la ventana.

Comparación de controles en Rust (`compare_controls.py --engine rust
--seeds 5 --warmup 900 --seconds 3600 --processes 2`, nice 19, EOD estática
de punta, tráfico 1,0, `results/controls-la-serena-aguirre-ruta5-rust.json`):
**156 s de pared** para las 20 corridas de 4.500 s (90.000 s simulados, dos
procesos: ~290× tiempo real por proceso). Media ± desviación entre semillas:

| control | demora/viaje (s) | TTI A | TTI B | PTI | desborde (s) | espera entrada (veh-h) | viajes | cambios |
|---|---|---|---|---|---|---|---|---|
| fixed | 251,8 ± 6,1 | 5,63 ± 0,16 | 5,53 ± 0,09 | 9,10 ± 0,43 | 44.278 ± 3.618 | 179,8 ± 23,7 | 8.243 ± 114 | 6.500 |
| webster | 238,2 ± 4,8 | 5,43 ± 0,11 | 5,37 ± 0,05 | 9,18 ± 0,72 | 52.277 ± 2.853 | 158,0 ± 14,9 | 8.780 ± 171 | 7.800 |
| actuated | 240,8 ± 7,6 | 5,73 ± 0,28 | 5,50 ± 0,21 | 10,00 ± 0,70 | 56.791 ± 3.217 | 192,5 ± 20,2 | 8.231 ± 431 | 7.076 ± 83 |
| max_pressure | 242,0 ± 3,3 | 5,84 ± 0,17 | 5,63 ± 0,12 | 9,38 ± 0,33 | 64.175 ± 2.847 | 163,3 ± 16,2 | 7.907 ± 234 | 7.169 ± 63 |

Demora por viaje contra fixed: webster −5,4 %, actuado −4,4 %,
max_pressure −3,9 %; los adaptativos desbordan bastante más (+28 % y
+45 %), como en Python. Falta cruzarla con la corrida Python de
`results/controls-la-serena-aguirre-ruta5.json` cuando termine (punto 2 de
la validación).

Tests (`tests/test_rust_engine.py`, ~6 s): cada control (fixed, webster con
calibración, actuated, max_pressure) corre 120 s con las mismas claves de
ventana que Python; las políticas cambian el resultado; determinismo por
control; forma de `movement_demand`; `VecSim` con control externo y
observación por grupos en 2 procesos; `observe` por acceso; `run_many` con
2 workers igual al cálculo local; PyPy → CPython con aviso.

## Criterio de validación y mantenimiento (decidido 09-12-2026)

- **Rust queda validado para entrenar** cuando, en la comparación de 4 controles × 5
  semillas (Aguirre, punta estática, warm-up 900 s, 3.600 s), cada medida (demora por
  viaje, TTI A y B, PTI, desborde, espera de entrada, viajes) de cada control cae dentro
  de la dispersión entre semillas de Python o a ±10 %, y el orden de los controles es
  el mismo.
- **Si una medida se sale**, Python es la referencia: se busca la causa en Rust y se
  corrige hasta cumplir.
- **Desde ahí, Rust manda**: los cambios de supuestos se hacen solo en Rust. Python
  queda congelado como referencia de la iteración 1, con los tests cortos de
  `tests/test_rust_core.py`.

## Cambio de plan en ejecución: `Core.set_plan` (09-12-2026)

`Core.set_plan(controller, greens, min_green=5, max_green=60)` cambia los verdes por etapa
de un nodo (`RustSim.set_plan(iid, greens)`; `Core.fixed_greens()` lee el plan vigente).
Solo cambian los verdes: el orden de etapas, el amarillo y el todo rojo no se tocan, y el
ciclo es la suma de verdes + intervalos (no se decide). Sin desfase ni reloj común.

Regla de transición:

- El plan nuevo queda **pendiente** y entra cuando el controlador está por empezar la etapa 0
  de nuevo, es decir **al terminar el ciclo en curso**. Ningún verde se corta ni se salta un
  amarillo o un todo rojo; los verdes que quedan del ciclo en curso son los del plan viejo.
- Cada verde se **acota a [5, 60] s** al recibirlo. Un segundo `set_plan` antes de que el
  pendiente entre lo reemplaza.
- Nodos con una sola etapa: el plan se aplica de inmediato (no tienen ciclo).
- Cada nodo cambia en su propio fin de ciclo: dentro de un pulso, nodos con ciclos distintos
  adoptan el plan en momentos distintos (con ciclo común y sin desfase, el desajuste dura a lo
  más un ciclo).

Tests: `tests/test_rust_engine.py` (`test_set_plan_*`, `test_pulse_webster_*`).

## Demanda nunca descartada (10-12-2026)

Antes, cuando la cola de entrada de un punto superaba `MAX_ENTRY_QUEUE = 50`, la demanda sobrante se
descartaba (`rejected_demand`) y su espera dejaba de contar en `entry_wait_s` y en el TTI: un plan que
tapaba entradas «mejoraba» TTI B y demora sirviendo menos demanda (el plan CMA-ES salía −13 % de TTI B
con −15 % de viajes). Ahora, en Rust, nada se descarta: cada solicitud conserva su hora (`due`) y el
exceso sobre 50 espera en una cola virtual sin tope, por lo que `entry_wait_s` (backlog × dt) y el TTI
con viajes no terminados (`entry_wait_pending_s`) incluyen todas las solicitudes. `rejected_demand`
queda siempre en 0. Sin desborde (< 50 en cola) los resultados son idénticos bit a bit (comprobado).

- Claves nuevas en `snapshot()`/`window()` (no acumulativas, solo Rust): `virtual_backlog` (solicitudes
  esperando más allá de la cola física), `requests`, `requests_served`, `requests_unroutable`;
  `tti_total_open` / `tti_mean_open` (TTI B y A de los viajes que terminaron en la ventana **más** los no terminados y las solicitudes en espera, virtuales incluidas: `tti_total` de la ventana solo ve los que terminaron y un plan puede mejorarlo dejando viajes sin terminar; usar `_open` como objetivo); conservación: `requests = requests_served + requests_unroutable + entry_backlog`.
- El destino sigue sorteándose al entrar el auto (no al solicitar), para no mover el flujo del RNG; en
  el TTI las solicitudes pendientes suman su espera al tiempo real sin tiempo óptimo (como antes), lo
  que es conservador: penaliza de más, nunca premia.
- Python (`simulator.py`, congelado) sigue descartando; las comparaciones Python↔Rust ya no incluyen
  `rejected_demand`.
- Las validaciones anteriores a esto (p. ej. `results/cmaes-fixed-plan-aguirre-rust.json`, `results/cache/`)
  usan la métrica antigua; la nueva está en `results/cmaes-validation-fixedmetric.json`.

## Etapa 6: mini física del predictor en Rust (10-12-2026)

La mini física del predictor (`src/simulation/mini_physics.py`, `PhysSim.run` y `green_timeline_fast`) era el 56-66 % de un
episodio de entrenamiento con el predictor activo (la unión del look-ahead: 13 verdes × 11 opciones = 17 666 dirs, 360
pasos, un bucle numpy de ~40 operaciones por paso). Ahora corre en Rust: `core/src/mini_physics.rs`, expuesta como
`semaforos_core.phys_run(dict)` y `semaforos_core.green_timeline(...)`. Python deriva los mismos arreglos que el kernel
numba (`mini_physics_rs.py`) y los pasa como buffers float64/int64 contiguos (protocolo de buffer de PyO3, sin la
dependencia `numpy` de Rust); los reportes vuelven como bytes y se leen con `np.frombuffer`.

- **Selector**: `SEMAFOROS_MINIPHYS=rust|numba|numpy`. Sin variable: `rust` si el `semaforos_core` instalado trae
  `phys_run` y `green_timeline`, si no `numpy` (un `.so` viejo no rompe nada). `SEMAFOROS_NUMBA=1` sigue eligiendo numba.
- **Qué se porta**: la corrida base (`record=True`, con `inflow`/`allow` para la frontera) y la corrida de la unión del
  look-ahead (frontera `ext_in`/`allow` con NaN = usar lo propio), con las mismas ecuaciones y el mismo orden de
  acumulación que el bucle numpy; más `green_timeline_fast` (10 % del episodio con Rust: un bucle Python de intervalos).
- **Bloques**: la unión es una unión disjunta de 1 144 copias de ~15 dirs. El kernel simula cada copia durante todo el
  horizonte antes de pasar a la siguiente (memoria contigua en L1/L2; los verdes y las llegadas se leen como
  `[movimientos, pasos]`), y solo suma entre copias los tres escalares por reporte (`exits`, `delay_q`, `delay_m`, que el
  predictor no usa). Python no arma los `[360, 17 666]` de frontera: pasa las columnas de la red base (`ext_col`,
  `allow_col`) y el kernel las lee.
- **Hilos**: `SEMAFOROS_MINIPHYS_THREADS` (por defecto 1) reparte bloques en hilos del sistema. El entrenamiento paraleliza
  por proceso, así que se deja en 1; no se añadió `rayon` (sin red para bajar crates y sin uso con 1 hilo).
- **Sin caminos nuevos de redondeo**: `exp` de Rust y de numpy coinciden bit a bit en 100 000 valores; las únicas sumas
  que cambian de orden son los tres escalares de arriba.

### Validación (Rust vs numpy)

- `tests/test_rust_mini_physics.py` (reales de Aguirre y aleatorios): corrida base con `record`, entradas aleatorias
  (colas, llegadas, flujos, verdes, sumideros), frontera densa con NaN, unión del look-ahead (verdes incluidos) y 300
  casos aleatorios de `green_timeline`; tolerancia `rtol=1e-9`; **la diferencia medida es 0 (idéntico al bit)**.
  `cargo test` (`core/src/mini_physics.rs`): conservación de vehículos y cola en rojo.
- Episodio completo de `run_episode` con la red de e2-d (predictor, `horizon_pulses=2`, 20 pulsos), semillas 11 y 12:
  fitness, TTI A y B abiertos, demora, viajes, desborde e histograma de opciones **idénticos al bit** en numpy, numba y
  Rust. Además se comparó la unión y la corrida base de los 20 pulsos de la semilla 11 con ambos caminos sobre las
  mismas entradas: diferencia relativa máxima 0.
- Tiempo por episodio (un proceso con `nice -n 19`, máquina cargada por e2-d, 1 hilo de torch): numpy 48-53 s,
  numba 34-40 s, Rust 29-32 s (-40 % frente a numpy, -20 % frente a numba). Detalle en
  docs/investigacion/07-ahorro-computo.md.

### Qué no se porta (resto del episodio)

Con la mini física en Rust, un episodio de 31 s se reparte: `Core.step` 14 s (44 %), `phys_run` 11,5 s (36 %),
`green_timeline_fast` 3,1 s (10 %, portado después: el episodio queda en 30,5 s con el perfilador), y el resto (~2,5 s: `bind` 1,7 s con `estimate_stock`
0,4 s y `phys_state` 0,2 s, forward de la red y los residuales 0,6 s, `ObsBuilder.observe` 0,2 s, construcción del mundo
caliente 2,2 s una vez por proceso) son operaciones numpy/torch ya vectorizadas de ≤ 0,4 s cada una; portarlas ahorraría
menos del 3 % del episodio y duplicaría lógica que cambia seguido (rasgos del predictor, observaciones). No se portan.
