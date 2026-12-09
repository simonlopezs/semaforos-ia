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

Etapa 4: el router en Rust (A*/Dijkstra sobre dirs con tablas de costo por
perfil) se enchufa en tres puntos: elección de ruta al aparecer, en cada
traspaso (`move_to`, donde Python llama `route_choice.on_enter_street`) y
`reroute_for_lane`. La ruta ya es una lista de dirs con `ri`, así que
re-planificar es reemplazar la cola `route[ri+1..]` y llamar `set_nav`.
