# Arquitectura base de la red (acordada 10-12-2026)

Base para afinar, no definitiva: cada pieza y número es parámetro de la lista viva
(`docs/supuestos-modelo.md`, «Parámetros de arquitectura»). Contexto: entorno de la
sección «Contrato del entorno», estado del arte en `docs/investigacion/00-estado-del-arte.md`.

Enfoque «caja gris»: física que entendemos (filas en metros, matriz de virajes) más
aprendizaje donde la física no alcanza. Las ideas de Simón (geometría de las filas,
matriz de virajes por pista con intención, escenarios paralelos) son el centro.

## Piezas

1. **Percepción: grafo con memoria.** Nodos = cruces, aristas dirigidas = calles.
   - Codificador por movimiento (pista → calle de salida), pesos compartidos, con
     magnitudes físicas: metros de fila detenida y en marcha, ocupación ÷ capacidad,
     intención de viraje, distancia de la cola al cruce anterior, verdes vigentes.
     Agrega movimientos por cruce: entiende cruces de cualquier forma.
   - Mensajes entre cruces por las calles, **pesados por la matriz de virajes**;
     3–4 rondas (alcance de una onda de cola en 2–3 pulsos).
   - Memoria por cruce entre pulsos (red recurrente pequeña).
   - Nada atado a La Serena (A18).
2. **Predictora: mini simulador físico + corrección aprendida.**
   - Base: filas + matriz de virajes + verdes → próximo pulso (y 2–3).
   - Una red pequeña aprende el residuo (cambios de pista, motos, detenciones).
   - Conjunto de 3–5 copias: su discrepancia mide la incertidumbre.
   - Entrenamiento supervisado con datos del simulador Rust; validada contra
     escenarios paralelos exactos (clonar y re-simular).
3. **Decisora: una cabeza por verde** (pesos compartidos), 11 opciones −5..+5 s.
   Recibe, además del estado, **las consecuencias predichas de cada opción** para su
   verde (mirada de un paso de la predictora): decide viendo efectos imaginados.
4. **Evaluadora (crítico):** valor de la red completa (demora por venir), solo para
   entrenar, junto con el reparto del mérito por escenario paralelo (recompensa de
   diferencia por semáforo).

## Entrenamiento por etapas

| Etapa | Qué | Criterio para seguir |
|---|---|---|
| E0 | Varas: plan fijo, plan fijo optimizado (CMA-ES), max-pressure, Webster por pulso | tabla con semillas comunes |
| E1 | Predictora supervisada; validación contra escenarios paralelos reales | acierto de signo y magnitud por sobre el piso de caos |
| E2 | Decisora con estrategias evolutivas (OpenAI-ES) en el simulador real | supera al plan fijo optimizado en TTI B |
| E3 | Refinar con actor-crítico + recompensas de diferencia; comparar con E2 | se queda el que rinda |
| E4 | Generalidad: recortes de La Serena y Coquimbo; prueba en recorte nunca visto | rinde en el recorte nuevo |

## Riesgos

- La decisora explota errores de la predictora: copias que discrepan, verificación
  contra el simulador real, la decisora siempre se entrena en el simulador real.
- Cómputo de las estrategias evolutivas: del orden de un día por entrenamiento.
- Todo depende de la predictora: lo decide la medición de
  `docs/investigacion/06-matriz-virajes-mini-simulador.md`. Si falla, predictora
  neuronal pura con más datos.

## Implementación (10-12-2026)

Paquete `src/ai/` en PyTorch puro (CPU, sin PyTorch Geometric). No toca el núcleo
Rust ni el simulador. Tests: `tests/test_ai_model.py`, `test_ai_es.py`,
`test_ai_randomize.py` (30 tests, ~20 s con 2 hilos).

| Módulo | Qué tiene |
|---|---|
| `params.py` | **Todos los números** de la red, el entrenamiento y la aleatorización con su valor inicial (`AIParams`: `obs`, `env`, `arch`, `predictor`, `es`, `world`). Cada campo de la lista viva lleva su referencia A#; `refs()` las lista. `AIParams.from_dict` cambia solo lo que se indica y se guarda con cada checkpoint. |
| `graph.py` | `GraphObs`: movimientos (features, cruce, calle de entrada y de salida, **proporción de la matriz de virajes**), cruces, calles dirigidas (−1 = borde del mapa), verdes (etapas) y qué movimientos sirve cada verde. Columnas = nombres de `params.obs` (A8) con su escala (metros, s → ~1). `batch_graphs` (unión disjunta de varios grafos), `permute_graph`, `synthetic_graph` (cruces de cualquier número de brazos y etapas). |
| `model.py` | `TrafficNet(params)(obs, memory=None, consequences=None) → NetOutput(logits [G, 11], value [n_grafos], memory [N, H], node_emb)`. `select_options` (argmax o muestreo), `apply_options` (verde + delta recortado a 5–60 s, A3), `get_flat` / `set_flat` (vector de parámetros para ES). |
| `predictor.py` | Interfaz `Predictor.predict(obs, cambio_de_verdes) → obs del próximo pulso`; `PredictorEnsemble` (copias, media y dispersión). **`GreyBoxEnsemble`** (la predictora real, 10-12-2026): física de `src/simulation/mini_physics.py` (capacidad de cada movimiento por aceptación de brecha y caja ocupada con las reglas de prioridad del núcleo, colas con espacio por link transmission model, tiempo de viaje por calle calibrado) + 5 copias por horizonte de `ResidualMLP` que corrigen el residuo de metros detenidos y en marcha por calle y dan la probabilidad de desborde. `bind` por pulso, `predict_dirs` (1–3 pulsos), `consequence_tensor` (mirada de un paso de todos los verdes × 11 opciones en una unión de sub-redes: 0,5 s por pulso en Aguirre). En prueba, error de ocupación por calle 6,5 / 6,8 / 7,0 m a 1 / 2 / 3 pulsos, contra 8,7 / 9,0 / 9,3 de la persistencia; efecto local de ±5 s con r = 0,65–0,74 (doc 06, sección 7). Modelos en `build/predictor/residual.pt` (`predictor_study.py`). `PersistencePredictor` queda para tests y juguetes. `consequence_features` → tensor [G, 11, k] (cambio de metros detenidos del cruce, cambio de ocupación máxima, incertidumbre entre copias); usa `consequence_tensor` si la predictora lo tiene. |
| `es.py` | `ESTrainer(evaluate, theta0, params, out_dir)`: OpenAI-ES con muestreo antitético, rangos centrados, Adam o SGD, decaimiento de pesos, **semillas comunes por generación**, evaluación en hasta `es.processes` procesos (default 2, `spawn`, 1 hilo de torch cada uno), `log.jsonl`, `checkpoint.pkl` + `theta.npy`, `ESTrainer.resume(out_dir, evaluate)`. `evaluate(vector, EpisodeSpec) → fitness` es inyectable; `EpisodeSpec` lleva semilla, currículo, modo de política (argmax / muestreo) y semilla de la política. |
| `randomize.py` | `sample_world(seed, c, base_config) → WorldSample`: A11–A14 sorteados juntos, rango escalado por el currículo c (c = 0 → escenario calibrado exacto; mismos números uniformes a cualquier c). `apply_to_spec(EnvSpec)` / `apply_to_config`. `curriculum_at(generación)` (A16: lineal o fijo). `perturb_od`, `scale_vehicle_mix`, `apply_to_demand(demand, city, world)`. |
| `toy.py` | Problemas de juguete: cuadrática y `GreenToy` (red sintética de 3 cruces con filas que crecen con la demanda y bajan con el verde; la `TrafficNet` decide −5..+5 por pulso). |

### La red (configuración inicial: 190.298 parámetros)

| Pieza | Parámetros | Detalle |
|---|---|---|
| Codificador de movimiento | 5.312 | MLP de [features del movimiento, de su calle de entrada, proporción de viraje] |
| Agregación por cruce | 12.736 | media + máximo de sus movimientos + features del cruce |
| Mensajes (3 rondas) | 114.048 | aguas abajo: cada movimiento lleva al cruce siguiente su mensaje × proporción de viraje; aguas arriba (desborde): el cruce siguiente responde con el mismo peso; actualización residual con LayerNorm |
| Memoria | 24.960 | GRUCell por cruce entre pulsos |
| Decisora | 24.921 | contexto por verde = [memoria del cruce, embedding del verde, movimientos que sirve]; cada opción −5..+5 se puntúa con el mismo MLP desde [contexto, embedding de la opción, consecuencias predichas de esa opción] |
| Crítico | 8.321 | media + máximo sobre los cruces de cada grafo |

Ancho 64. Los mensajes son la mayor parte; `arch.share_round_weights=True` los baja a
un tercio. Verificado en tests: misma red en grafos de 1 a 12 cruces con cruces de 3,
4 y 5 brazos y 0–4 etapas; renumerar cruces, calles, movimientos y verdes da la misma
salida renumerada; una fila en un cruce cambia la decisión dos cruces más allá; lote
de grafos = grafos por separado.

### Entrenador y aleatorización (verificado en tests)

- Cuadrática de 10 dimensiones: la aptitud media por bloque de 10 generaciones sube
  en todos los bloques; con 2 procesos da exactamente lo mismo que con 1; cortar y
  reanudar desde el checkpoint da el mismo vector que correr de corrido.
- `GreenToy` con la `TrafficNet` chica (2.870 parámetros): 30 generaciones de 16
  candidatos bajan la fila media en episodios no vistos (el test exige ≥ 30 % de mejora;
  en el ensayo de ajuste la aptitud por generación pasó de ≈ −0,11 a ≈ −0,03).
- Aleatorización: c = 0 reproduce la configuración base campo por campo; c = 1 cubre
  los rangos completos; misma semilla, mismo mundo.

Cómo se aplica cada perilla (campos de `SimulationConfig`):

| A# | Perilla | Campo |
|---|---|---|
| A11 | demanda ×U(0,8; 1,2) | `traffic_level` (escala todas las tasas EOD) |
| A12 | celdas OD × lognormal(σ = 0,2), renormalizadas por hora | **no existe en config**: `DemandModel.od_by_hour` |
| A13 | distraídos 10–20 % | `distraction_prob` |
| A13 | impulsivos / cautelosos ±50 % de su fracción | `driver_types[*]["share"]` (los normales absorben el resto) |
| A13 | motos ±50 % | **no existe en config**: `SpawnPoint.vehicle_type_weights` |
| A13 | navegadores 10–30 % | `route_profile_shares` (apegados y erráticos mantienen su proporción) |
| A13 | distancias ±15 % | `driver_types[*]["stopped_gap_m"]` y `["headway_s"]` (media y desviación; lista en `world.gap_keys`) |
| A14 | detenciones ×U(0,5; 1,5) | `stopper_prob_per_street`, `stopper_share[*]`, `friction_prob_per_street` (factores independientes) |

**Propuesta para A12 y motos (no implementada, toca el armado del simulador):**
agregar `EnvSpec.world: dict` (= `WorldSample.demand_hook()`) y, en
`parallel.build_sim` y `fast_core.shell_sim`, llamar
`randomize.apply_to_demand(demand, city, spec.world)` justo después de
`apply_eod_demand` y antes de exportar a Rust. El núcleo lee las tablas OD y los
pesos de vehículos desde la exportación, así que Rust no cambia. Las celdas se
identifican por nombre y posición de los puntos (los id son UUID distintos en cada
proceso), así que el sorteo es igual en todos los procesos.

Decisiones abiertas anotadas en el código: currículo por desempeño (hoy lineal por
generación o fijo; A16 pide ensanchar «a medida que la red mejora», falta definir la
señal) y qué cuenta como «distancias» en A13 (hoy distancia detenido y separación en
marcha con el mismo factor).

### Qué falta para conectarlo al simulador (estado: puntos 1, 2 y 4 hechos, ver «Entrenamiento E2»)

1. **Observación desde Rust → `GraphObs`.** Un constructor que arme el grafo de un
   recorte (cruces, calles dirigidas, movimientos, etapas y qué movimientos sirve cada
   una: todo está en `fast_export`) y llene en cada pulso las features de A8 desde el
   núcleo: metros detenidos y en marcha por movimiento, ocupación ÷ capacidad,
   distancia de la cola al cruce anterior (`Core.movement_demand`, `queues`,
   `dir_stats`, `lane_intent` y las mediciones de filas en curso) y la matriz de
   virajes con intención (`probe_counters`, A19). Las columnas deben respetar los
   nombres de `params.obs`; si la medición define otras, se cambia la lista ahí.
2. **Entorno de pulsos.** Bucle por episodio: `build_sim` con el mundo sorteado
   (`sample_world` + hook de demanda), calentamiento 900 s con plan fijo (A9), y cada
   180 s (A1): observar → `TrafficNet` → `apply_options` → `RustSim.set_plan` por
   nodo (entra al terminar el ciclo, A5); fitness = −demora acumulada (A10, TTI B).
   Envuelto como `evaluate(vector, EpisodeSpec)` a nivel de módulo, para los procesos
   del entrenador. Los verdes de la red se mapean a `fixed_green` de cada controlador
   en el orden de `signalised_ids`.
3. **Predictora física.** Hecha: `GreyBoxEnsemble` (ver la tabla y doc 06, sección 7). Falta
   probarla con el `GraphObs` real de `src/ai/obs.py`: verdes = (controlador, etapa) en orden, y
   aristas → calles con `GreyBoxEnsemble(..., edge_dir=ObsBuilder.edge_dir)` (probado solo en una
   corrida de humo: formas y valores finitos). Su demora de red a 2–3 pulsos no le gana a la persistencia: el
   crítico debe salir del simulador real.
4. **Rendimiento.** Medido con `GreyBoxEnsemble` en Aguirre: 104 verdes × 11 opciones =
   1.144 escenarios en 0,5 s por pulso (unión de sub-redes de 1 salto + corrección), del orden
   del pulso de Rust (≈ 0,6–1,1 s). Sin ella (`consequence_k = 0` o ceros) la red ya funciona.

## Entrenamiento E2 (11-12-2026)

Conexión de la red al simulador Rust y primer entrenamiento con estrategias
evolutivas, en Aguirre / Ruta 5 (demanda estática de punta, 52 cruces con
semáforo, 104 verdes, 479 nodos, 913 calles dirigidas, 2.071 movimientos).

| Archivo | Qué hace |
|---|---|
| `src/ai/obs.py` | `ObsBuilder(sim, params.obs)`: arma el `GraphObs` desde la exportación (cruces, calles con pistas, movimientos, etapas = verdes y qué movimientos sirve cada una) y lo llena cada pulso desde el núcleo: `lane_intent` + `turning.estimate_stock` (metros detenidos y en marcha por movimiento; el carril compartido se reparte por la matriz por pista, nunca se lee el próximo movimiento real), `dir_stats` (ocupación, cola → cruce anterior), verdes vigentes, y `mov_turn` = matriz de virajes por acceso (`TurningMatrix`, memoria rápida + lenta, alimentada con `probe_counters` cada pulso y durante el calentamiento). Todas las columnas de `params.obs` están disponibles; un nombre nuevo sin proveedor queda en 0. |
| `src/ai/env.py` | `run_episode` / `evaluate(theta, EpisodeSpec) -> fitness` (nivel de módulo). Mundo sorteado (`sample_world`, currículo c) → simulador → calentamiento 900 s con el plan fijo → 20 pulsos de 180 s: observar → `TrafficNet` (memoria entre pulsos; consecuencias de la predictora si `predictor.use`, si no en cero) → `apply_options` (−5..+5, 5–60 s) → `Core.set_plan` en todos los cruces. Fitness = −TTI B abierto (`env.objective = tti_total_open`, A10; ver «Run e2-b»). Registra TTI A/B abiertos y de los terminados, PTI, viajes, cola virtual, desborde. Velocidad: todos los candidatos de una generación comparten mundo, así que cada proceso construye y calienta el simulador una vez por (semilla, c) y cada candidato corre sobre `RustSim.clone()` (resultado idéntico a reconstruir). |
| `src/simulation/parallel.py`, `fast_core.py` | `EnvSpec.world` (el `demand_hook()` de `randomize`): A12 y fracción de motos se aplican con `apply_to_demand` justo después de `apply_eod_demand`. Con `world=None` nada cambia (probado; la clave de caché de `compare_controls` tampoco). |
| `src/ai/consequences.py` | `ConsequenceProvider`: por pulso arma el estado de la predictora (`GreyBoxEnsemble` con `build/predictor/{calibration.json,residual.pt}` y `online-prior.npz`, los priors de las 48 corridas de entrenamiento del estudio: tasas de origen/destino y tiempo de viaje por calle; se genera una vez con `python -m src.ai.consequences`) y devuelve `consequence_features` `[G, 11, 3]`. Tasas origen/destino = media móvil de los contadores de la corrida sobre el prior; matriz de virajes la del `ObsBuilder`. El ensemble se construye una vez por proceso. |
| `train_es.py` | Entrenador: config de `AIParams` con overrides (`--population`, `--set arch.hidden=32`, …), `runs/<nombre>/`, reanudable, checkpoint cada generación, evaluación periódica. |
| `tests/test_ai_env.py` | 7 pruebas (~1 min, con `PYTHONPATH=build/core-dev` mientras el núcleo nuevo no esté en el venv). |

Detalle de diseño:

- `EnvParams.keep_bonus = 0,1`: bono fijo de logit a la opción «0 s». Con todos los
  pesos en cero la decisora elige «0 s» en cada verde, es decir **reproduce el plan
  fijo exactamente** (probado: misma demora que el plan fijo); sin el bono, el
  argmax de ceros sería la opción 0 = −5 s. Con la red inicial (propagada con la
  semilla) la política arranca también en el plan fijo, y una perturbación de σ = 0,02
  mueve ≈ 18 % de los verdes, así que hay señal desde la primera generación.
- Evaluación de la política media (argmax) cada 10 generaciones en las semillas fijas
  2001–2005 (no usadas en entrenamiento: CMA-ES usó ≥ 5000, ruido 1..N, validación
  1001–1010; las del ES son aleatorias en 0..2³¹), en c = 0 (escenario calibrado) y
  c = 1 (mundo sorteado completo), contra: plan fijo actual, plan fijo de CMA-ES puesto
  tras el calentamiento (`cma`: mismo punto de partida que la red) y puesto desde el
  calentamiento como lo corrió el optimizador (`cma_warm`). Pares por semilla; se
  reporta la diferencia de demora en % (negativo = la red gana), su error estándar y
  victorias. Las vías fijas se guardan en `baselines.json` (se recalculan si cambia el
  plan de CMA-ES).
- Los ids de los cruces son UUID distintos por proceso: el plan de CMA-ES se mapea por
  orden (`node_ids` del JSON = orden por posición), no por id.

### Costo medido y configuración lanzada

Un episodio completo (calentar + 60 min en pulsos), un proceso, máquina cargada (carga
≈ 37 en 16 núcleos, `nice 19`): ≈ 30–50 s de pared en el simulador + ≈ 2 s de red y
observación (≈ 0,03 s la observación y ≈ 0,03 s la red por pulso); construir y
calentar el mundo ≈ 5 s, una vez por proceso y generación.

Lanzado como unidad de usuario (`semaforos-es`, `Nice=19`, `CPUQuota=1200%`):

```
systemd-run --user --unit=semaforos-es --property=Nice=19 --property=OOMScoreAdjust=0 \
  --property=CPUQuota=1200% \
  --setenv=PYTHONPATH=/home/simo/Projects/semaforos-ia/build/core-dev:/home/simo/Projects/semaforos-ia \
  --setenv=OMP_NUM_THREADS=1 --working-directory=/home/simo/Projects/semaforos-ia \
  .venv/bin/python -u train_es.py --name e2-a --population 46 --processes 12 \
  --generations 300 --share-round-weights --curriculum-generations 150 \
  --eval-every 10 --keep-bonus 0.1
```

(`PYTHONPATH=…/build/core-dev` solo hace falta mientras el núcleo nuevo no esté en el venv.)

- Población 46 (23 pares antitéticos) + 1 evaluación del centro = 47 episodios por
  generación = 4 tandas en 12 procesos (46 daba el mismo número de tandas que 34, y más
  señal). Un episodio por candidato, semillas comunes por generación.
- Red con `share_round_weights=True` (114.266 parámetros en vez de 190.298), σ = 0,02,
  lr = 0,01 (Adam), decaimiento 0,005, rangos centrados; 1 hilo de torch por proceso.
- Currículo A16 lineal por generación: c = 0 en la generación 0, c = 1 en la 150;
  300 generaciones previstas; con la máquina cargada una generación tarda ≈ 3–3,5 min (4 tandas de ≈ 45 s), así que en ≈ 10 h caben ≈ 180–200: se detiene a mano cuando convenga (checkpoint por generación).

Cómo ver el avance:

```
systemctl --user status semaforos-es
journalctl --user -u semaforos-es -f              # una línea por generación y por evaluación
tail -n 3 runs/e2-a/log.jsonl                     # fitness de la población, centro, c, segundos
tail -n 1 runs/e2-a/eval.jsonl | python -m json.tool   # última evaluación en semillas fijas
systemctl --user stop semaforos-es                # detener (el checkpoint es de la última generación)
# reanudar: mismo comando con --resume (usa la config del checkpoint)
```

Lo que queda: la predictora real (hoy las consecuencias entran en cero), decidir la
señal del currículo por desempeño, y comparar con el CMA-ES validado en 10 semillas
nuevas cuando termine la corrida.

Primer punto de evaluación (generación 0, red inicial = plan fijo exacto, semillas
2001–2005): demora 1.355 veh-h, TTI B 5,59 en c = 0; el plan fijo de CMA-ES puesto tras
el calentamiento rinde ≈ 24–31 % menos demora. Ese es el listón de E2.

### Run e2-b (10-12-2026): objetivo TTI B abierto y predictora conectada

Cambios respecto de e2-a (que se detuvo; sus números usan la métrica con agujero y no son comparables):

- **Objetivo = −TTI B abierto** (`tti_total_open` del núcleo: tiempo real de viajes terminados + no
  terminados + espera de toda solicitud aún fuera, cola virtual incluida, ÷ su tiempo óptimo). Se
  eligió esto y no −(demora + espera de entrada) porque **no son proporcionales**: el denominador
  (tiempo óptimo de los viajes contados) cambia con lo que termina, y la forma de demora premiaría
  dejar viajes largos sin terminar. TTI B abierto es exactamente lo que se quiere minimizar y un plan
  no lo mejora sirviendo menos. `env.objective` admite también `tti_mean_open` (TTI A abierto) y
  `delay` (la forma anterior). Cada episodio registra además TTI A abierto, TTI A/B de terminados,
  PTI, viajes, cola virtual y de entrada, desborde y demora; la evaluación cada 10 generaciones
  también (`runs/e2-b/eval.jsonl`).
- **Predictora conectada**: `predictor.use = true`, `predictor.horizon_pulses = 2`. Por pulso y por
  verde y opción, la consecuencia de mantener esa opción 2 pulsos (cambio de metros detenidos del
  cruce, cambio de la ocupación máxima, incertidumbre = dispersión entre las 5 copias) entra a la
  decisora. Con `predictor.use = false` (valor por defecto) las consecuencias son cero, como en e2-a.
  `consequence_tensor` ahora respeta `horizon_pulses` (1–3; antes fijo en 1).
- **Costo por episodio** (un proceso, máquina libre, 1 episodio = calentar + 20 pulsos): 9,6 s sin
  predictora y 28,1 s con ella (+18,7 s = 0,93 s por pulso; la red y la observación suman 0,3 s).
- Evaluación cada 10 generaciones (semillas 2001–2005, c = 0 y c = 1) contra: plan fijo actual,
  Webster y el mejor plan CMA-ES disponible (la media actual del CMA-ES en curso, que se relee en
  cada evaluación; se quitó `cma_warm`). El listón real de «plan fijo optimizado» vale cuando el CMA-ES termine.
- Misma configuración que e2-a: población 46 antitética, σ = 0,02, lr = 0,01, `share_round_weights`,
  currículo lineal hasta la generación 150, 300 generaciones previstas.

Lanzado (el núcleo Rust ya está en el venv: no hace falta `PYTHONPATH`); 10 procesos del ES + 6 del
CMA-ES = 16 núcleos, todo `Nice=19`:

```
systemd-run --user --unit=semaforos-es --property=Nice=19 --property=OOMScoreAdjust=0 \
  --property=CPUQuota=1000% --property=RuntimeMaxSec=36000 --setenv=OMP_NUM_THREADS=1 \
  --working-directory=/home/simo/Projects/semaforos-ia \
  .venv/bin/python -u train_es.py --name e2-b --population 46 --processes 10 --generations 300 \
  --share-round-weights --curriculum-generations 150 --eval-every 10 --keep-bonus 0.1 \
  --set predictor.use=true --set predictor.horizon_pulses=2
```

CMA-ES (unidad `semaforos-cmaes`, 3 h, 6 procesos, desde el plan fijo actual, objetivo TTI B abierto,
luego valida 10 semillas × ×0,8/×1,0/×1,2 contra actual, Webster y max-pressure con caché nueva
`results/cache-cmaes-open`):
`optimize_fixed_plan.py optimize --hours 3 --processes 6 && optimize_fixed_plan.py validate --processes 6 --cache results/cache-cmaes-open`.

Ver el avance: `journalctl --user -u semaforos-es -f`, `tail -n 1 runs/e2-b/eval.jsonl | python -m json.tool`,
`journalctl --user -u semaforos-cmaes -f`, `systemctl --user stop semaforos-es` para detener (reanudar con `--resume`).

### Run e2-c (10-12-2026): corrección del colapso de e2-b

e2-b **colapsó a «no hacer nada»**: la política elegía la opción «0 s» en todos los verdes. Causas:
(1) `keep_bonus = 0,1` sumado al logit central, con logits iniciales casi empatados, ganaba el argmax en todas
partes; (2) σ = 0,02 sobre ~114 mil parámetros era muy chico, así que muchos candidatos perturbados daban la
misma política que el centro (fitness idéntico); (3) `centered_ranks` rompía los empates por índice, metiendo
ruido en el gradiente. Solo se registraba `mean_abs_change_s`.

Cambios en e2-c: `keep_bonus = 0`; en su lugar un sesgo **aprendible** por opción en la decisora
(`option_bias`, A21, valor inicial); σ y sesgo se ajustaron en dos intentos: con σ = 0,05 y sesgo 0,5 la generación 0 salió **100 % empatada con el centro** (todos los candidatos con el mismo fitness, política 100 % «0 s»), así que la corrida definitiva usa σ = 0,1 y sesgo 0,2 (9 % de empates en la gen 0, fitness de −14,9 a −10,8); fitness iguales reciben el rango
promedio (misma utilidad); `log.jsonl` registra por generación `center_option_hist` (fracción de cada una de
las 11 opciones en la política central), `center_mean_abs_change_s` y `frac_tied_with_center` (fracción de
candidatos con fitness exactamente igual al del centro). Lanzada con 14 procesos (la máquina quedó libre al
terminar el CMA-ES), población 54, `CPUQuota=1400%`, mismas 10 h, sin `--keep-bonus`:
`train_es.py --name e2-c --population 54 --processes 14 --generations 300 --sigma 0.1 --share-round-weights --curriculum-generations 150 --eval-every 10 --set predictor.use=true --set predictor.horizon_pulses=2 --set arch.center_bias_init=0.2`.

### Validación del CMA-ES (TTI B abierto, plan fijo optimizado)

Validación con 10 semillas por factor de demanda, caché `results/cache-cmaes-open`, frente al plan fijo
actual (variación del TTI B abierto; negativo = mejor que el plan actual):

| Demanda | CMA-ES | Webster | Max-pressure |
|---------|--------|---------|--------------|
| ×0,8 | −26,0 % | −21,9 % | −9,8 % |
| ×1,0 | −16,9 % | −19,0 % | −12,5 % |
| ×1,2 | −17,0 % | −18,6 % | −15,2 % |

Conclusión: el plan fijo del CMA-ES queda aproximadamente a la par de Webster; Webster sigue siendo
ligeramente mejor con ×1,0 y ×1,2 (solo gana el CMA-ES con ×0,8). El listón de «plan fijo optimizado»
para la red es, por tanto, Webster. Resultado en `results/cmaes-fixed-plan-aguirre-rust.json`.

### Run e2-c (resultado) y e2-d: arranque por imitación (10-12-2026)

**e2-c quedó atascada en «no hacer nada».** Tras 9 generaciones la política central seguía 100 % en la opción
«0 s» (`center_mean_abs_change_s` = 0,0), los candidatos perturbados promediaban peor que el centro (≈ −11,6 contra
≈ −11,2) y los mejores ≈ −10,8. Diagnóstico: desde una política que no hace nada, casi toda perturbación al azar
empeora, y ES no encuentra una dirección de mejora. Se detuvo.

**Arranque por imitación** (`src/ai/imitation.py`, `pretrain_imitation.py`; parámetros iniciales en A22 de
`supuestos-modelo.md`). Maestro: el plan de Webster de cada mundo (flujos de parada del calentamiento, mismas
funciones y límites que `compare_controls.py`; difiere ≈ 2,8 s por verde del Webster fijo del JSON), acción por verde
`clip(round(objetivo − verde actual), −5, +5)`. DAgger-light: 3 iteraciones (β = 1,0 → 0,75 → 0,5), 42 episodios por
iteración en mundos aleatorizados (c ~ U(0, 1)), todo lo acumulado se reentrena con entropía cruzada sobre los logits
de la decisora, con predictor activo y horizonte 2 (el mismo camino que e2-d). Resultado (126 episodios, 87 mil
decisiones por iteración sobre el conjunto acumulado):

| Iteración | β | Precisión | Precisión donde el maestro cambia algo (13–16 % de los casos) |
|-----------|---|-----------|------------------------------|
| 0 | 1,0 | 94,5 % | 65,7 % |
| 1 | 0,75 | 95,6 % | 72,9 % |
| 2 | 0,5 | 95,2 % | 72,5 % |

Política clonada (argmax, 5 semillas de evaluación 2001–2005, TTI B abierto, negativo = mejor): c = 0: 10,854, **−10,2 %
frente al plan fijo** (5/5), **+4,4 % frente a Webster** (0/5), +0,8 % frente al CMA-ES; c = 1: −7,4 % frente al fijo,
+5,5 % frente a Webster. Imita bien, pero queda ~4–5 % por detrás del Webster que copia (el maestro usa los flujos del
calentamiento, que la red solo infiere de colas y ocupación).

**e2-d** (desde esos pesos, σ = 0,05 por partir de un buen punto): `train_es.py --name e2-d --population 54 --processes 14
--generations 300 --sigma 0.05 --share-round-weights --curriculum-generations 150 --eval-every 10 --init-weights
runs/imitation-webster/theta.npy --set predictor.use=true --set predictor.horizon_pulses=2 --set arch.center_bias_init=0.0`
(Nice 19, 10 h; la cuota de CPU se bajó a 400 % durante la jornada). Generación 0: política central con 85,9 % de
«0 s» y el resto repartido (ya no es 100 %), `center_mean_abs_change_s` 0,62, fitness del centro −11,07, ningún
candidato empatado con el centro (0 % contra 9–15 % en e2-c), media −11,49 y mejor −10,53; evaluación c0 de la gen 0
= la de la política clonada (10,854).

### Run e2-head (10-dic-2026): ES solo sobre la cabeza decisora

`--train-subset head`: el ruido, el gradiente y Adam solo tocan `ctx`, `scorer`, `option_emb` y `option_bias`
(23.716 de 114.277 parámetros); encoder, GRU, `green_enc` y critic quedan como en `imitation-webster/theta.npy`.
Lanzado como `semaforos-es-head` (1 proceso, `CPUQuota=100%`, `Nice=19`): 20 generaciones, población 24, sigma 0,05,
evaluación cada 5, resto igual que e2-d. Comparación con e2-d a igual número de generaciones y a igual tiempo de CPU
pendiente (la corrida tarda ~6-8 h con 1 proceso); resultado en docs/investigacion/08-ahorro-algoritmico.md.


## Resultados E2 (cabeza)

Validación fuera de muestra de la política final de `runs/e2-head-long` (200 generaciones, ES solo sobre la cabeza
decisora). `validate_policy.py` (resultado en `results/validation-e2-head-long.json`, gráfico `validacion-e2-head-long.png`
en la raíz del repo): 10 semillas nuevas comunes (3001–3010, distintas de las de evaluación 2001–2005 y de las de
entrenamiento), mismo calentamiento y episodio que el entrenamiento, argmax. Escenarios: curriculum c = 0, 0,5 y 1, y
demanda ×0,8 / ×1,2 con c = 0 (el ×1,0 es idéntico a c = 0). Los planes de Webster y CMA-ES son los de siempre (no se
recalculan para cada demanda). Porcentajes sobre el TTI B abierto por semilla, media ± error estándar y victorias sobre 10
(menos de 0 % es mejor); desborde en s de red; |Δverde| en s por pulso y verde (max-pressure no cambia duraciones).

| Escenario | Control | TTI B abierto | vs fijo % (±se, gana/10) | vs Webster % (±se, gana/10) | TTI A | Desborde s | \|Δverde\| s/pulso | Backlog virtual |
|---|---|---|---|---|---|---|---|---|
| c=0 | Plan fijo | 11,25 | — | — | 12,20 | 45318 | 0,00 | 3028 |
| c=0 | Webster | 9,83 | -12,7 ± 1,2 (10/10) | — | 11,71 | 55194 | 0,00 | 2418 |
| c=0 | CMA-ES | 10,49 | -6,7 ± 1,3 (9/10) | +6,8 ± 1,1 (0/10) | 13,51 | 51072 | 0,00 | 2631 |
| c=0 | Max-pressure | 9,70 | -13,6 ± 1,6 (10/10) | -0,9 ± 2,6 (5/10) | 11,60 | 62645 | n/a | 2348 |
| c=0 | Imitación | 10,49 | -6,8 ± 0,8 (10/10) | +6,8 ± 1,2 (0/10) | 12,81 | 53564 | 0,61 | 2676 |
| c=0 | e2-d | 10,30 | -8,4 ± 1,0 (10/10) | +5,0 ± 1,5 (1/10) | 12,63 | 57271 | 2,04 | 2479 |
| c=0 | e2-head-long | 9,93 | -11,7 ± 1,3 (10/10) | +1,2 ± 1,8 (4/10) | 12,04 | 53136 | 1,02 | 2305 |
| c=0,5 | Plan fijo | 11,19 | — | — | 12,06 | 44476 | 0,00 | 2960 |
| c=0,5 | Webster | 9,42 | -15,8 ± 0,5 (10/10) | — | 11,25 | 54017 | 0,00 | 2190 |
| c=0,5 | CMA-ES | 9,96 | -10,9 ± 0,8 (10/10) | +5,9 ± 1,4 (1/10) | 12,60 | 50682 | 0,00 | 2386 |
| c=0,5 | Max-pressure | 9,63 | -13,6 ± 1,5 (10/10) | +2,6 ± 1,7 (3/10) | 11,74 | 63322 | n/a | 2242 |
| c=0,5 | Imitación | 10,04 | -10,0 ± 1,1 (10/10) | +6,9 ± 1,2 (0/10) | 12,35 | 52673 | 0,61 | 2428 |
| c=0,5 | e2-d | 10,02 | -10,3 ± 1,2 (10/10) | +6,6 ± 1,4 (1/10) | 12,03 | 54624 | 2,04 | 2305 |
| c=0,5 | e2-head-long | 9,83 | -12,2 ± 1,2 (10/10) | +4,4 ± 1,6 (2/10) | 11,72 | 51221 | 1,00 | 2247 |
| c=1 | Plan fijo | 10,98 | — | — | 11,65 | 42327 | 0,00 | 2910 |
| c=1 | Webster | 9,36 | -14,8 ± 1,2 (10/10) | — | 11,05 | 53221 | 0,00 | 2205 |
| c=1 | CMA-ES | 10,16 | -7,0 ± 2,0 (8/10) | +9,2 ± 1,7 (1/10) | 12,34 | 48698 | 0,00 | 2488 |
| c=1 | Max-pressure | 9,56 | -12,4 ± 1,6 (10/10) | +2,9 ± 1,9 (3/10) | 11,47 | 63769 | n/a | 2266 |
| c=1 | Imitación | 10,38 | -4,7 ± 1,7 (7/10) | +11,9 ± 2,1 (0/10) | 12,61 | 53384 | 0,61 | 2567 |
| c=1 | e2-d | 9,83 | -10,0 ± 2,0 (9/10) | +5,6 ± 1,4 (1/10) | 11,70 | 54505 | 2,03 | 2298 |
| c=1 | e2-head-long | 9,32 | -14,8 ± 1,2 (10/10) | +0,1 ± 1,8 (5/10) | 11,55 | 51114 | 1,01 | 2004 |
| demanda ×0,8 | Plan fijo | 8,25 | — | — | 8,38 | 37227 | 0,00 | 1501 |
| demanda ×0,8 | Webster | 7,11 | -13,7 ± 0,9 (10/10) | — | 8,40 | 48934 | 0,00 | 991 |
| demanda ×0,8 | CMA-ES | 7,13 | -13,5 ± 2,3 (9/10) | +0,4 ± 3,0 (5/10) | 8,67 | 43281 | 0,00 | 806 |
| demanda ×0,8 | Max-pressure | 7,24 | -12,1 ± 1,6 (10/10) | +1,9 ± 1,7 (4/10) | 9,01 | 55185 | n/a | 1138 |
| demanda ×0,8 | Imitación | 7,67 | -7,0 ± 1,5 (9/10) | +7,9 ± 1,6 (0/10) | 9,19 | 48091 | 0,62 | 1138 |
| demanda ×0,8 | e2-d | 7,62 | -7,6 ± 1,1 (10/10) | +7,2 ± 1,9 (0/10) | 9,05 | 48733 | 2,00 | 1077 |
| demanda ×0,8 | e2-head-long | 6,98 | -15,2 ± 1,6 (10/10) | -1,7 ± 2,0 (6/10) | 8,56 | 44817 | 1,00 | 830 |
| demanda ×1,2 | Plan fijo | 15,30 | — | — | 16,23 | 51952 | 0,00 | 5397 |
| demanda ×1,2 | Webster | 13,12 | -14,2 ± 0,8 (10/10) | — | 15,45 | 60895 | 0,00 | 4422 |
| demanda ×1,2 | CMA-ES | 13,82 | -9,6 ± 1,3 (10/10) | +5,4 ± 1,2 (0/10) | 16,87 | 56729 | 0,00 | 4720 |
| demanda ×1,2 | Max-pressure | 13,29 | -13,1 ± 1,3 (10/10) | +1,3 ± 1,3 (3/10) | 15,39 | 68457 | n/a | 4440 |
| demanda ×1,2 | Imitación | 14,04 | -8,2 ± 1,3 (10/10) | +7,0 ± 0,7 (0/10) | 16,37 | 60921 | 0,61 | 4738 |
| demanda ×1,2 | e2-d | 13,72 | -10,3 ± 1,2 (10/10) | +4,5 ± 0,9 (0/10) | 16,17 | 61143 | 2,09 | 4600 |
| demanda ×1,2 | e2-head-long | 13,11 | -14,2 ± 1,4 (10/10) | -0,0 ± 1,5 (5/10) | 15,46 | 58232 | 1,01 | 4226 |

Conclusión: e2-head-long mejora al plan fijo en los 5 escenarios (−11,7 a −15,2 %, 10/10 en todos) y a e2-d y a la
imitación en todos (e2-d: −8,4 % en c = 0, −10,0 % en c = 1). Frente a Webster empata dentro del error en c = 0 (+1,2 ± 1,8),
c = 1 (+0,1 ± 1,8), ×0,8 (−1,7 ± 2,0) y ×1,2 (0,0 ± 1,5), y queda por detrás en c = 0,5 (+4,4 ± 1,6); en ningún escenario
gana de forma clara. Supera siempre al CMA-ES salvo empate en ×0,8 y es parecida a max-pressure (peor en c = 0 y c = 0,5).
Es más suave que e2-d (1,0 s por pulso frente a 2,0; la imitación, 0,6 s, es la más suave) y deja el menor backlog virtual en c = 1 y ×1,2; el desborde
(45–58 mil s) queda entre el plan fijo y max-pressure. Webster sigue siendo el techo práctico: la red lo alcanza, no lo supera.


## Entrenamiento E3 (mérito local)

Objetivo: romper el techo de Webster que la ES de la cabeza alcanzó y no superó (meseta tras ~130
generaciones). La ES recibe **un número por episodio** para 23,7 mil parámetros; E3 le da a cada verde
su propio mérito, medido en el simulador real con escenarios paralelos (doc 06, sección 6: con semilla
común, anillo 1 y 2 pulsos, K = 4 pares dan s/r ≈ 1,6–2; la demora global no sirve, s/r ≈ 0,2).
Parámetros nuevos: A24–A28 de la lista viva. Código: `src/ai/e3.py`, `train_e3.py`,
`tests/test_ai_e3.py`.

**Punto de partida.** `runs/e2-head-long/theta.npy` (misma arquitectura y predictora conectada,
horizonte 2). Esa misma política queda congelada como **referencia** para la regularización.

**Episodio de entrenamiento (en cada proceso).** Igual que en E2 (mundo sorteado, calentamiento,
20 pulsos), con dos diferencias:

1. La política **muestrea** su opción en cada verde (no argmax): hace falta para el gradiente y para
   explorar. La evaluación sigue en argmax, igual que en E2.
2. En **P = 3 pulsos de decisión** al azar (A25), además de la opción elegida *a* de cada verde se
   sortea una alternativa *b* **uniforme** entre las 11 opciones, independiente de *a* (A26). Se clona el
   simulador justo antes de aplicar el cambio y se corren ramales de **h = 2 pulsos con los verdes
   sostenidos** (sin la red: no se recalcula nada en los ramales), cada uno re-sembrado con una de
   **K = 4 semillas comunes** (A24):
   - ramal base: los verdes elegidos en todos los cruces (uno por semilla, compartido por todos los
     grupos);
   - **M = 3 grupos** por pulso: en cada uno, varios cruces lejanos entre sí (anillos 2 disjuntos y
     ≥ 5 saltos, el caso aditivo medido en el doc 06) cambian *un* verde de *a* a *b*. Solo entran
     verdes donde *a* y *b* dan un verde efectivo distinto (después del recorte 5–60 s) y cruces con
     ≥ 2 etapas; el resto no necesita ramal (su diferencia es cero).

**Mérito y ventaja.** Para el verde *g* del cruce *n*: Δ_g = media sobre las K semillas de
[demora acumulada del anillo 1 de *n* (calles que entran y salen, `approach_stats().delay_s`) en
el ramal con *b*] − [la misma en el ramal base], en veh·s. Δ > 0: *a* fue mejor que *b*.
Como *b* no depende de *a*, Q(b) es una línea base válida para *a* y viceversa: ventaja +Δ/2 para
*a* y −Δ/2 para *b*, este último término pesado por π(b)/q(b) = 11 π(b) (tope 3; con b ~ π el peso es 1
y queda el RLOO de dos muestras, opción `e3.alt_source = "policy"`). Se divide por una escala móvil
(RMS de Δ, media exponencial) y se recorta a ±3. Por qué uniforme y no de la política: la política de
E2 está muy concentrada (entropía ≈ 0,3 nats), así que b ~ π cae casi siempre a ±1 s de *a*; en el humo
eso dio 57 pares por actualización con mérito RMS 333 veh·s, contra 253 pares y 651 veh·s con b
uniforme (|Δverde| medio ≈ 4 s), con mejor fiabilidad entre mitades de semillas.

**Crítico de mérito local (A28).** No es el valor global de la red (no es viable con s/r 0,2): una
cabeza pequeña q(verde, opción) → demora local, desde el contexto del verde de la decisora (sin
gradiente hacia ella), la opción y las consecuencias de la predictora. Se entrena con los pares
medidos (pérdida sobre q(b) − q(a) contra Δ, así solo aprende diferencias, que es lo que importa).
Uso: en los pulsos de decisión, los verdes que no se ramificaron (~85–90 %) reciben la ventaja del
crítico, −(q(a) − Σ π q)/escala, con peso 0,5, **solo cuando su correlación fuera de muestra** (con
los pares del lote nuevo, antes de entrenarlo con ellos) **es ≥ 0,3**. Así se reparte el mérito sin
ramificar cada verde y cada pulso; mientras no alcanza ese nivel, solo cuenta lo medido.

**Actualización (A27).** Cabeza de la decisora solamente (la misma máscara que e2-head: 23.716
parámetros; `--set e3.train_subset="all"` abre el resto, con la memoria tratada como entrada fija
en cada pulso guardado). Pérdida = gradiente de política con razón recortada (PPO, ε = 0,2, 4 pasadas
por lote) + 0,1 × KL(π ‖ π_E2) + −0,003 × entropía, sobre los verdes con ≥ 2 etapas. El KL hacia la
política de E2 mantiene la suavidad (|Δverde| ≈ 1 s por pulso) y evita que el mérito local, que no ve
aguas abajo de 1 cuadra, desarme lo que la ES aprendió con la demora global. Adam, lr 2·10⁻⁴.
Lote = 14 episodios (uno por proceso), c ~ U(0, 1).

**Costo por actualización.** Por episodio: 20 pulsos principales (≈ 28 s con la predictora) + ramales
P × (1 + M) × K = 3 × 4 × 4 = 48 ramales de h = 2 pulsos (96 pulsos simulados). Medido en el humo
(máquina cargada, carga ≈ 15–24): ≈ 80–105 s de ramales y ≈ 115–170 s por episodio; con un episodio por
proceso, una actualización tarda lo que un episodio (≈ 2–3 min con 14 núcleos; del orden de 3–4 veces
más con la cuota diurna de 400 %). Datos por actualización: ≈ 63 pares medidos por episodio (≈ 250 en 4
episodios, ≈ 880 con 14) de ≈ 250 verdes candidatos por episodio, frente a 54 números por generación de
la ES.

**Humo (11-12-2026, 3 actualizaciones de 4 episodios, `alt_source = "uniform"`).** Mérito RMS 500–650
veh·s (media ≈ 0: la mitad de las veces *a* fue mejor); fiabilidad entre las dos mitades de las semillas
(2 + 2) r = 0,41 / 0,23 / 0,21 (≈ 0,44 con las 4 por Spearman-Brown: señal real pero ruidosa, como
predecía el doc 06); correlación del mérito medido con la consecuencia que predice la predictora para
b − a (metros detenidos del cruce) r = +0,14 / +0,20 / +0,27 (con b ~ π salía −0,27 sobre 57 pares de
±1 s, puro ruido). El crítico todavía no aprende (r fuera de muestra −0,03 → +0,05, bajo el umbral 0,3:
no se usa). KL a E2 0,003–0,004, entropía 0,29 → 0,46, |Δverde| 1,06–1,10 s por pulso (igual que E2), sin
valores no finitos.

**Evaluación.** Igual que en E2 (`eval.jsonl` del mismo formato, semillas 2001–2005, c = 0 y c = 1,
contra fijo, Webster y CMA-ES), cada 5 actualizaciones. Se queda E3 si supera a e2-head-long en la
validación de 10 semillas nuevas (`validate_policy.py`).

**Riesgos.** (1) El mérito local no ve más allá de 1 cuadra: lo vigila la evaluación con TTI B global y
lo frena el KL. (2) Interferencia: un verde por cruce por ramal y cruces lejanos en el mismo grupo;
los demás verdes de la red sí cambian (con su opción elegida), igual en todos los ramales. (3) El
ramal sostiene los verdes 2 pulsos, la política real los movería: mide el efecto de una decisión
sobre la política actual, no de una política.

### Run e3-a (11-12-2026)

Lanzado como `semaforos-es` (los temporizadores `semaforos-cpu-noche/dia` le suben la cuota a 1400 % a las
22:00 y la bajan a 400 % a las 08:00), 14 procesos, 14 episodios por actualización, evaluación cada 5:

```
systemctl --user reset-failed semaforos-es
systemd-run --user --unit=semaforos-es --property=Nice=19 --property=OOMScoreAdjust=0 \
  --property=CPUQuota=400% --property=RuntimeMaxSec=72h --setenv=OMP_NUM_THREADS=1 \
  --working-directory=/home/simo/Projects/semaforos-ia \
  .venv/bin/python -u train_e3.py --name e3-a --processes 14 --updates 600 --eval-every 5
```

Ver el avance: `journalctl --user -u semaforos-es -f` (una línea por actualización: pares, mérito, fiabilidad,
r con la predictora y del crítico, KL, entropía, TTI B del episodio muestreado), `tail -n 1 runs/e3-a/log.jsonl`,
`tail -n 1 runs/e3-a/eval.jsonl | python -m json.tool`. Reanudar: el mismo comando con `--resume`.

Caída del 11-12-2026 (11:24, actualización 1): no murió un proceso, sino que el principal no pudo recibir un
resultado (`received 0 items of ancdata`). Los tensores que devuelve un proceso del pool viajan como un descriptor
de archivo cada uno (~70 por episodio, ~1.000 por actualización, más los del lote anterior todavía vivo), y la unidad
tiene un límite blando de 1024 archivos abiertos. Arreglo: los episodios vuelven como bytes (`pack_episode`), el lote
se libera antes del siguiente y, si un proceso muere, el pool se rehace y cada trabajo se reintenta una vez
(`runs/e3-a/failed_jobs.jsonl`). Reanudado con `--resume` desde la actualización 1.


### Diagnóstico del ruido del mérito (e3-a)

**Resultado de e3-a.** El run se detuvo tras 278 actualizaciones sin mejorar: en el escenario c0 quedó a la par de
Webster y en c1 entre 3 % y 4 % peor. El síntoma en el log era la fiabilidad por mitades del mérito (`split_half_r`,
acuerdo entre las dos mitades de las K=4 semillas comunes): promedio 0,26, entre 0,04 y 0,54. Es decir, la señal con la
que se entrena la política se parece poco a sí misma al repetirla.

**Qué se midió** (`scripts/diag_e3_merit.py`, resultado en `results/diag-e3-merit.json`). 36 estados de decisión (18
episodios, 9 por escenario c0 y c1, semillas 4001–4009, política `runs/e3-a/theta.npy` muestreada, 2 estados por episodio
en pulsos al azar), 774 candidatos (≈ 21,5 verdes medidos por estado, 3 grupos, alternativa uniforme como en e3-a). Cada
candidato se midió con un pool de **32 semillas comunes**, para horizontes de 1, 2 y 3 pulsos (los tres salen de la misma
simulación, leyendo el retardo acumulado tras cada pulso) y con dos blancos: anillo 1 del nodo (el de e3-a) y anillo 1+2
(el nodo y sus vecinos). Por submuestreo del pool se estimó, para cada K, la correlación entre los méritos de dos
conjuntos disjuntos de K semillas (confiabilidad, `r`, sobre todos los candidatos) y la proporción de candidatos cuyo
signo coincide entre los dos conjuntos.

**Descomposición de la varianza (una sola semilla).** La proporción de la varianza del mérito de una semilla que es
diferencia real entre candidatos (y no ruido de semilla) es muy baja: **8–9 %** con el anillo 1 en los tres horizontes y
3–6 % con el anillo 1+2. Dicho de otro modo, el ruido de semilla es 11 veces la señal con una semilla. El horizonte
no cambia esa proporción: al alargarlo crecen igual el efecto y el ruido.

| Horizonte, blanco | señal / total (K=1) | r, K=2 | r, K=4 | r, K=8 | r, K=16 | signo estable K=4 / 16 |
|---|---|---|---|---|---|---|
| 1 pulso, anillo 1 | 0,081 | 0,14 | 0,27 | 0,41 | 0,58 | 0,57 / 0,63 |
| 1 pulso, anillo 1+2 | 0,032 | 0,07 | 0,11 | 0,20 | 0,36 | 0,53 / 0,55 |
| **2 pulsos, anillo 1 (e3-a)** | 0,087 | 0,16 | 0,28 | 0,44 | 0,61 | 0,58 / 0,65 |
| 2 pulsos, anillo 1+2 | 0,048 | 0,09 | 0,16 | 0,29 | 0,45 | 0,53 / 0,57 |
| 3 pulsos, anillo 1 | 0,079 | 0,15 | 0,26 | 0,41 | 0,58 | 0,58 / 0,66 |
| 3 pulsos, anillo 1+2 | 0,057 | 0,10 | 0,20 | 0,33 | 0,49 | 0,55 / 0,56 |

(`r` es la correlación medida entre dos conjuntos disjuntos de K semillas; Spearman-Brown desde K=1 da lo mismo con
±0,02, así que el ruido se comporta como independiente entre semillas.) Con K=4 y 2 pulsos sale r = 0,28, coherente con
el 0,26 que registró el entrenamiento. Con las semillas actuales, el signo del mérito coincide solo el 58 % de las
veces entre dos repeticiones: casi una moneda.

**Costo.** Medido: 0,55 s de reloj por pulso simulado en un proceso (2 procesos con 200 % de cuota). Una rama es
1 simulación de K semillas × H pulsos; un estado tiene 1 base + 3 grupos = 4 ramas.

| Configuración | simulaciones por estado | pulsos simulados por estado | CPU por estado |
|---|---|---|---|
| e3-a: K=4, H=2 | 16 | 32 | 18 s |
| K=8, H=1 | 32 | 32 | 18 s |
| K=16, H=1 | 64 | 64 | 35 s |
| K=16, H=2 | 64 | 128 | 71 s |

**Conclusiones.**
1. El cuello de botella es el número de semillas, no el horizonte ni el blanco. Un horizonte de 1 pulso es tan confiable
   como uno de 2 o 3 (r entre 0,27 y 0,28 con K=4) y cuesta la mitad por semilla.
2. El anillo 1+2 es peor que el anillo 1 en todos los casos (agrega ruido de nodos vecinos que no cambiaron). Se queda el
   anillo 1.
3. La confiabilidad sube despacio con K (0,27 → 0,41 → 0,58 para K = 4, 8, 16), como predice Spearman-Brown con una
   señal por semilla de ~8 %. Para llegar a r ≈ 0,7 harían falta unas 25 semillas.
4. Lo que este diagnóstico no mide es sesgo: un horizonte de 1 pulso podría ignorar efectos que aparecen después (colas
   que se propagan). Mide confiabilidad, no que el mérito corto apunte en la dirección correcta a largo plazo.

**Recomendación para e3-b.** `e3.horizon_pulses=1`, `e3.merit_seeds=8`, `e3.region="ring1"`: mismo costo por
actualización que e3-a (1.344 pulsos simulados por actualización con 14 episodios × 3 estados × 4 ramas × 8 semillas × 1
pulso, igual que 14 × 3 × 4 × 4 × 2 en e3-a), pero r sube de 0,28 a 0,41 y el signo estable de 0,58 a ~0,61. Si el
presupuesto lo permite, `merit_seeds=16` con H=1 da r ≈ 0,58 y signo ≈ 0,63 por el doble de costo (≈ 2× por actualización,
unos 10 min a 14 procesos en vez de 5). Antes de lanzar un run largo conviene comparar la dirección del mérito de H=1 contra la de H=2 sobre el
mismo pool (sesgo), y probar si exigir un umbral de |mérito| (descartar pares casi nulos) mejora la fracción de
signos correctos.


## Control predictivo (MPC) (13-12-2026)

**Qué es, en palabras simples.** Decisión del dueño tras una semana en que todo lo aprendido terminó en «Webster ± 2 %»: en vez de entrenar, cada pulso de 180 s el controlador *prueba* en el simulador pequeño (la predictora de física) qué pasaría con cada cambio posible de cada verde, y se queda con el que deja menos demora. No aprende nada: usa `Lookahead` (una copia de la subred local, 1 salto alrededor del cruce, por cada verde y opción), con los demás verdes fijos. Código en `src/ai/mpc.py`; se usa como un tipo de control más (`run_episode(..., mpc=True)`, `validate_policy.py --controls mpc-5,mpc-15`).

- **Acción ampliada:** cada verde cambia −15…+15 s en pasos de 5 s (7 opciones, `mpc-15`) por pulso, recortado a 5–60 s; `mpc-5` es la variante de 11 opciones −5…+5 en pasos de 1 s (A29).
- **Costo de una opción** = demora predicha (veh·s de cola en la región, integrada con muestras cada 30 s) + λ_sb × Σ calles (rampa 0–1 de la razón de cola desde 0,6 hasta 1) × (vehículos en cola de la calle), con λ_sb = 60 s (A31).
- **Descenso por coordenadas, 2 rondas** (A32): la segunda ronda repite la predicción con la elección de la primera en los demás verdes (`GreyBoxEnsemble.rebase`, `Lookahead.run(hold=...)`). Región 1 salto, horizonte 1 pulso (A33).
- **Predictora** (`mpc.predictor`, A34): `"physics"` (por defecto) = la física del mini-simulador, como arriba; `"greybox"` = el ensamble gris (física + residuos ya entrenados de `build/predictor/`). Los residuos corrigen el estado **al final** del horizonte de las calles que entran al cruce (no una demora integrada), así que con `greybox` el costo sale de ese estado final: vehículos detenidos corregidos de la región × 180 s (proxy de demora) + λ_sb × P(desborde) × vehículos detenidos; en las demás calles de la región se usa la física. En ambos casos el diagnóstico compara metros detenidos predichos y reales.
- **Objetivo robusto** J = media + 0,5 × (p90 − media) del TTI B abierto sobre las 10 semillas retenidas (A30).

**Costo por decisión** (todo el pulso, todos los cruces y verdes, 2 rondas, 1 proceso): **0,37 s** con 7 opciones y **0,51 s** con 11. Un episodio de 20 pulsos tarda ~20 s con MPC. La validación completa (100 episodios nuevos, 2 procesos a 200 % de CPU) tardó 17 min; los controles fijo, Webster, max_pressure y e2-head-long se reutilizaron de `results/validation-e3.json` (x1.0 es idéntico a c0 y se omitió).

**Resultados** (semillas retenidas 3001–3010; `results/validation-mpc.json`). TTI B abierto vs Webster, pareado por semilla (media ± error estándar, victorias de 10; negativo = mejor) y J vs Webster:

| Escenario | MPC ±5 TTI B | victorias | J | MPC ±15 TTI B | victorias | J | e2-head-long TTI B | max_pressure TTI B |
|---|---|---|---|---|---|---|---|---|
| c0 | +4,4 ± 1,7 % | 3 | +1,0 % | +2,7 ± 1,3 % | 3 | +0,6 % | +1,2 ± 1,8 % | −0,9 ± 2,6 % |
| c0.5 | +7,9 ± 1,1 % | 0 | +5,3 % | +4,6 ± 1,2 % | 1 | +4,6 % | +4,4 ± 1,6 % | +2,6 ± 1,7 % |
| c1 | +5,9 ± 1,2 % | 1 | +5,7 % | +4,9 ± 1,5 % | 2 | +2,1 % | +0,1 ± 1,8 % | +2,9 ± 1,9 % |
| x0.8 | +5,8 ± 1,7 % | 1 | +5,6 % | +2,7 ± 2,6 % | 4 | +3,9 % | −1,7 ± 2,0 % | +1,9 ± 1,7 % |
| x1.2 | +3,7 ± 1,0 % | 1 | +4,1 % | +2,7 ± 0,9 % | 2 | +2,0 % | −0,0 ± 1,5 % | +1,3 ± 1,3 % |

(J de e2-head-long vs Webster: −0,0 / +4,0 / −1,3 / −1,2 / +0,6 %; de max_pressure: −3,5 / +2,1 / +0,6 / +2,2 / +1,0 %.) El resumen completo (media, p90 y J de cada control y escenario) está en el JSON.

**Lectura.** El MPC **no supera a Webster** en ningún escenario: queda entre +2,7 % y +4,9 % peor con ±15 (solo gana 1–4 de 10 semillas) y peor aún con ±5. Con 7 opciones de paso 5 s queda mejor que con 11 de paso 1 s, o sea que la acción ancha ayuda un poco, pero no lo suficiente. En J (robustez) la ventaja es nula o negativa. El MPC cambia los verdes con fuerza (cambio medio absoluto 5,5 s por verde y pulso con ±15, 2,4 s con ±5), lo que sugiere que reacciona a diferencias de costo predicho que no se cumplen.

**¿Limita el error de la predictora?** Probablemente sí. Diagnóstico barato: en cada pulso se compara, por calle, los metros detenidos predichos para el plan elegido con los realizados al pulso siguiente (promedio de las 100 corridas MPC):

| Predicción | Error absoluto medio (m) | r del cambio predicho vs real |
|---|---|---|
| «nada cambia» (persistencia) | 2,9–3,0 | — |
| física sola (la que decide) | 3,2 | 0,40–0,43 |
| física + residuos | 2,4–2,5 | 0,68 |

La física sola es **peor que no predecir nada** en metros detenidos por calle (error 3,2 m contra 3,0 m; sesgo +0,6 m) y capta solo parte del cambio real (r ≈ 0,4); los residuos la mejoran claramente (error −17 %, r ≈ 0,68). El costo de decisión usa solo la física, y es una demora local integrada que no se pudo comparar con la realizada (el núcleo no entrega la demora por región por pulso), así que el diagnóstico es indirecto. Próximo paso natural, no hecho: llevar la corrección de residuos al costo (p. ej. con el estado final corregido como término de cola) o calibrar λ_sb y la región; no se probó variar ninguno de los valores iniciales.

**Atajos:** λ_sb, rondas, región y horizonte quedaron en su valor inicial sin barrido; la demora es la cola muestreada cada 30 s por copia (el kernel Rust solo entrega la demora total de la unión); escenario x1.0 omitido por ser idéntico a c0.


### MPC con la predictora corregida (13-12-2026)

Decisión del dueño: repetir el MPC ±15 con la predictora gris en el costo (`mpc.predictor = "greybox"`, A34; control `mpcg-15` en `validate_policy.py`; `results/validation-mpc-greybox.json`, que reutiliza las filas de `validation-mpc.json`). Mismas semillas retenidas 3001–3010 y los mismos 5 escenarios. Costo por decisión 0,37–0,38 s, igual que la física.

**Chequeo previo del ranking** (`rank_check_mpc.py`, `results/rank-check-mpc.json`). En 96 casos (3 semillas 3101–3103 con plan Webster, pulsos 2, 6, 10 y 14, 8 verdes al azar por estado), las 7 opciones de un verde (±15 s) se ordenan por el costo de cada predictora y por el simulador real (clon con el verde cambiado, 4 semillas, demora acumulada en un pulso de las calles que entran y salen del cruce, los demás verdes fijos). Correlación de rangos de Spearman con el orden real:

| Predictora | rho media | rho mediana | casos con rho > 0 | puesto real de la opción elegida (0 = mejor de 7) | demora real de la elegida vs «no cambiar» |
|---|---|---|---|---|---|
| física | 0,34 | 0,54 | 73 % | 2,28 | −14,6 veh·s |
| gris (física + residuos) | 0,25 | 0,41 | 67 % | 2,38 | −2,8 veh·s |

(Para comparar: la mejor opción real queda en promedio 72 veh·s por debajo de «no cambiar», y el rango real entre opciones es de 284 veh·s.) Las dos ordenan solo débilmente y los residuos **no mejoran** el orden de las opciones, lo empeoran un poco: corrigen bien el estado final por calle (error 2,4 contra 3,2 m), pero ese acierto promedio no se traduce en distinguir qué verde conviene cambiar. El ruido de las 4 semillas del simulador real limita rho (no se midió su techo).

**Resultados** (TTI B abierto vs Webster, pareado, media ± error estándar, victorias de 10; J vs Webster):

| Escenario | MPC ±15 física | vict. | J | **MPC ±15 gris** | vict. | J | e2-head-long | vict. | J |
|---|---|---|---|---|---|---|---|---|---|
| c0 | +2,7 ± 1,3 % | 3 | +0,6 % | **+7,4 ± 1,4 %** | 1 | +6,4 % | +1,2 ± 1,8 % | 4 | −0,0 % |
| c0.5 | +4,6 ± 1,2 % | 1 | +4,6 % | **+6,3 ± 1,0 %** | 0 | +5,7 % | +4,4 ± 1,6 % | 2 | +4,0 % |
| c1 | +4,9 ± 1,5 % | 2 | +2,1 % | **+10,0 ± 1,6 %** | 0 | +9,6 % | +0,1 ± 1,8 % | 5 | −1,3 % |
| x0.8 | +2,7 ± 2,6 % | 4 | +3,9 % | **+6,7 ± 1,6 %** | 1 | +8,1 % | −1,7 ± 2,0 % | 6 | −1,2 % |
| x1.2 | +2,7 ± 0,9 % | 2 | +2,0 % | **+7,2 ± 1,4 %** | 1 | +8,5 % | −0,0 ± 1,5 % | 5 | +0,6 % |

**Lectura.** Con la predictora corregida el MPC queda **más lejos de Webster**: +6,3 a +10,0 % peor (0–1 victorias de 10), contra +2,7 a +4,9 % con la física, y su J es peor en todos los escenarios. Es coherente con el chequeo: el cuello de botella no es el error medio de metros detenidos por calle, sino que el costo no ordena bien las opciones de un verde. Que la física ya ordene mal (rho 0,34) explica por qué ninguna de las dos supera a Webster. No se sabe si el empeoramiento se debe a los residuos o a la forma del costo (cola final × horizonte en vez de cola integrada, A34); no se separaron.

**Atajos:** costo gris con una sola definición (sin variar λ_sb ni el proxy de demora); chequeo de ranking con 96 casos, una región (calles del cruce) y 4 semillas por opción, sin techo de ruido; el ±5 con predictora gris no se corrió.


## Escenarios con demanda variable (13-12-2026)

**Por qué.** Todos los controles empataban o perdían contra Webster en los escenarios de demanda constante (la hora más cargada fija). Hipótesis del dueño: con demanda constante un plan fijo bien optimizado ya es casi óptimo, y el control adaptativo solo puede ganar si la demanda cambia. Se probó sin entrenar nada: 4 escenarios nuevos, un rival justo (Webster por horario) y los controles existentes (A35–A38 en `docs/supuestos-modelo.md`).

**Escenarios** (calentamiento 15 min con el plan de la red + 60 min controlados; código en `src/ai/scenarios.py`; se pasan a `validate_policy.py --scenarios`). Verificados con `scripts/check_scenarios.py` (semilla 3001, plan Webster, registro cada 5 min en `results/check-scenarios.json`):

| Escenario | Qué hace | Verificación |
|---|---|---|
| `punta-sube` | demanda EOD por hora que sigue el reloj, ventana 7:00–8:00 | el reloj marca 7,08 → 8,00 h; entran 790 → 1.093 veh por 5 min (máximo hacia las 7:35) y la cola de entrada pasa de 0 a 975 |
| `punta-baja` | ídem, ventana 8:15–9:15 | reloj 8,33 → 9,25; entran 917 → 789 veh por 5 min (mínimo a las 8:55) |
| `pico` | demanda estática ×1,0 con ×1,3 del minuto 20 al 40 (`Core.set_traffic_level`) | la cola de entrada crece ~470 veh por 5 min durante el pico contra ~240 sin él (el simulador limita los vehículos dentro, así que el pico se ve en la cola y no en lo que entra) |
| `incidente` | la pista de la orilla de la aproximación más cargada de Aguirre, bloqueada del minuto 15 al 35 (`Core.block_lane`) | en esa aproximación las llegadas a la línea caen 11 % (790 contra 891) y su demora total sube 40 % (20.112 contra 14.399 veh·s) frente a la misma semilla sin incidente; el efecto en la red es pequeño |

Cambios de código: `Core.set_traffic_level` y `Core.block_lane` (Rust, 23 líneas, recompilado), `static_hour` en `apply_eod_demand`, `Setup.scenario`, `step_with_events` en `env.py` (los eventos se disparan entre pasos) y `plan_schedule` en `run_episode`.

**Webster por horario** (`webster-tod`, A38): el plan de cada hora se calcula igual que el Webster normal, con la demanda congelada en esa hora, y se cambia a la hora en punto. Resultado de la calibración: **los tres planes (horas 7, 8 y 9) tienen el mismo ciclo (60 s, el mínimo) y los verdes difieren solo en pocos segundos** (p. ej. el 2.º cruce da 11,7 / 11,3 / 9,6 s a la fase 1). Por eso en `punta-sube`, `pico` e `incidente` el plan por horario **es el mismo plan Webster** (hora 7) y esas corridas son idénticas: solo `punta-baja` los distingue (plan de la hora 8 y, desde las 9:00, de la hora 9).

**Resultados** (semillas retenidas 3001–3010; 210 episodios en 23 min con 2 procesos a 200 % de CPU; `results/validation-dinamica.json`). TTI B abierto contra `webster-tod`, pareado por semilla (media ± error estándar, victorias de 10; negativo = mejor) y J (A30) contra `webster-tod`:

| Escenario | fijo | Webster | max_pressure | mpc-15 | e2-head-long |
|---|---|---|---|---|---|
| punta-sube (= Webster) | +16,0 ± 3,1 % (0) · J +16,6 % | 0 (plan idéntico) | +9,2 ± 2,4 % (1) · J +8,1 % | +0,6 ± 2,3 % (6) · J +0,4 % | +0,4 ± 1,8 % (5) · J −1,0 % |
| punta-baja | +13,9 ± 2,3 % (0) · J +11,6 % | −0,1 ± 2,3 % (7) · J −2,2 % | +8,0 ± 2,6 % (2) · J +7,3 % | +7,4 ± 3,0 % (3) · J +5,8 % | +3,4 ± 2,7 % (5) · J +2,2 % |
| pico (= Webster) | +14,3 ± 1,5 % (0) · J +13,8 % | 0 | −1,1 ± 2,1 % (6) · J −1,1 % | +1,1 ± 1,2 % (4) · J +1,0 % | +0,2 ± 1,4 % (5) · J +0,8 % |
| incidente (= Webster) | +14,8 ± 1,7 % (0) · J +13,9 % | 0 | −0,8 ± 1,7 % (6) · J −1,7 % | +3,5 ± 1,2 % (4) · J +2,4 % | +0,6 ± 1,3 % (3) · J −0,1 % |

(«victorias» entre paréntesis. Las filas de `webster-tod` repetidas con las de Webster en los tres escenarios idénticos son una copia, no una corrida nueva.)

**Lectura en palabras simples.** **Ningún controlador adaptativo supera de forma clara a Webster por horario, tampoco donde la demanda cambia.** Las mejores cifras (max_pressure −1,1 % en `pico`, −0,8 % en `incidente`; J de e2-head-long −1,0 % en `punta-sube`) caen dentro de ±1 error estándar y ganan 5–6 de 10 semillas: no se distinguen de un empate. En `punta-baja` el propio Webster normal (plan único de la hora punta) queda igual que el plan por horario (−0,1 ± 2,3 %), o sea que **cambiar el plan por hora tampoco ayudó**: los planes por hora casi no difieren. El control fijo de la red pierde 14–16 % en todo (es el único con una diferencia clara) y max_pressure y el MPC pierden en las dos rampas (+8 a +9 % y hasta +7 %). Con demanda variable el escenario sigue dominado por la cola de entrada acumulada (el sistema pasa de 0 a ~1.000 vehículos esperando afuera en `punta-sube`), que los verdes de 5–60 s casi no alteran. La hipótesis «con demanda constante no hay nada que ganar y con demanda variable sí» **no se confirma** con estos escenarios y estos controles. La excepción más débil: el pico de 20 min y el incidente son perturbaciones cortas y pequeñas para este simulador (el incidente cambia 40 % la demora de una aproximación pero poco el TTI de la red), así que pueden ser demasiado suaves para separar controles.

**Atajos:** los planes por horario (7, 8, 9) comparten ciclo mínimo, lo que probablemente limita el rival (con el método Webster actual, ciclo en el piso de 60 s); la hora 7 usa el plan almacenado y no el recalculado (diferencia de hasta 2,3 s); no se probó un plan por bloque de 15 min ni un plan específico para el pico o el incidente; el incidente se midió en una sola aproximación elegida por llegadas en el calentamiento de cada corrida (en las verificaciones con la semilla 3001 salió la misma, dir 550; no se comprobó en las 10 semillas ni con max_pressure); las 10 semillas completas se corrieron (no hubo que reducirlas); se corrió e2-head-long tal cual estaba entrenado, sin reentrenar en demanda variable.


## ¿Dónde se pierde el tiempo? (13-12-2026)

**Por qué.** Todos los controles (redes, MPC, max_pressure, CMA) empatan con Webster dentro de ±2 %, con demanda fija y variable. Pista rara: Webster da el **ciclo mínimo (60 s)** en todas las horas mientras el TTI B abierto ronda 10 y la cola de entrada llega a miles de vehículos. Hipótesis: los semáforos no son el cuello de botella y los controles solo pueden mover una parte pequeña de la demora. Diagnóstico sin entrenar nada: `scripts/diag_demora.py` → `results/diag-demora.json` (semillas 3001–3003, escenarios `c0` y `punta-sube`, 72 episodios + 3 de calibración en 7 min con 2 procesos a 200 % de CPU; todo con la API del núcleo Rust, sin recompilar).

**Método de la descomposición.** Se corre el episodio normal de `env.py` (calentamiento 900 s con el plan de la red + 3.600 s) y cada 5 s se reparte la demora de cada dir (`Core.approach_stats`, vehículo·s perdidos contra la velocidad máxima) en la **primera** clase que le toca, según el estado al final del intervalo: **d1** el dir está lleno de cola de punta a punta (`queues().spillback`); **d2** el dir no está lleno, pero algún dir que sale de su nodo de salida sí lo está (bloqueado desde aguas abajo); **b** aproximaciones a nodos con semáforo; **c** aproximaciones a nodos sin semáforo (prioridad, pare, rotonda); **e** enlaces que terminan en el borde. Aparte, **a** = espera para entrar a la red (`entry_wait_s`, incluye la cola virtual), que es lo que suma al TTI B abierto además de la demora de adentro. «Nodo con semáforo» = los 52 controladores; hay 360 nodos de prioridad sin semáforo, 3 rotondas y 64 de borde. d1/d2 se parten además por tipo de nodo de salida.

### Descomposición de la demora de la hora controlada

Promedio de 3 semillas, veh·h y % del total (espera de entrada + demora en la red). Webster, fijo (plan de la red) y e2-head-long.

| Escenario · control | TTI B abierto | Total veh·h | a. espera de entrada | d1. dir lleno | d2. bloqueado aguas abajo | b. semáforo | c. sin semáforo | e. borde |
|---|---|---|---|---|---|---|---|---|
| c0 · Webster | 10,0 | 2.873 | **55,9 %** | 6,1 % | 6,1 % | 9,2 % | **22,6 %** | 0,1 % |
| c0 · fijo | 11,2 | 3.050 | 61,6 % | 4,4 % | 4,4 % | 10,0 % | 19,6 % | 0,1 % |
| c0 · e2-head-long | 9,9 | 2.836 | 54,1 % | 5,7 % | 6,5 % | 10,4 % | 23,2 % | 0,1 % |
| punta-sube · Webster | 6,1 | 1.408 | 31,5 % | 10,9 % | 11,1 % | 15,4 % | 31,0 % | 0,2 % |
| punta-sube · fijo | 7,3 | 1.660 | 43,0 % | 7,6 % | 7,5 % | 15,7 % | 26,0 % | 0,1 % |
| punta-sube · e2-head-long | 6,0 | 1.385 | 27,9 % | 8,4 % | 8,3 % | 21,5 % | 33,7 % | 0,2 % |

Sumando d1 y d2 al tipo de nodo, **la demora que ocurre en aproximaciones a semáforos es 28–36 % de la demora dentro de la red, y 12–26 % del total** (c0 Webster: 349 de 2.873 veh·h = 12 %; punta-sube Webster: 299 de 1.408 = 21 %); el 64–72 % restante de la red es en **cruces sin semáforo** (c0 Webster: 914 veh·h, 32 % del total). Otros datos de la red con Webster en c0: hay ~1.580 vehículos dentro (máximo 1.740, lejos del tope `max_vehicles` = 3.000: con 6.000 el TTI B abierto casi no cambia, 9,75 contra 10,02), pero **solo 4 dirs de semáforo en spillback en promedio** y ~180 vehículos en cola en aproximaciones a semáforos contra ~450 en las de cruces sin semáforo; entran ~11.800 vehículos en la hora, 8.400 llegan a destino y **~3.300 (28 %) se abortan** por pasar de 6 veces su tiempo ideal + 120 s (`despawn` en `sim.rs`): esa válvula de escape mantiene la red en ~1.500 vehículos y manda el exceso a la cola de entrada (~2.800 vehículos esperando al final de la hora, ~2.600 de ellos en la cola virtual).

### Los 10 nodos con más demora (c0, Webster, semilla 3001)

| # | Nodo | Tipo | Demora veh·h | % de la red | Seg. con dir lleno |
|---|---|---|---|---|---|
| 1 | Eduardo de la Barra / Ruta 5 Norte | **sin semáforo** | 209 | 16,8 % | 795 |
| 2 | Av. Francisco de Aguirre / Ruta 5 Norte | semáforo | 103 | 8,2 % | 950 |
| 3 | Ruta 5 Norte / enlace (trunk_link) | sin semáforo | 64 | 5,1 % | 1.265 |
| 4 | Alberto Solari Magnasco / Ruta 5 Norte | sin semáforo | 52 | 4,2 % | 845 |
| 5 | Av. Amunátegui / Av. Estadio | sin semáforo | 44 | 3,5 % | 40 |
| 6 | Huanhualí / Ruta 5 Norte / enlace | semáforo | 44 | 3,5 % | 1.490 |
| 7 | Av. Amunátegui / Ruta 5 Norte | sin semáforo | 38 | 3,1 % | 5.805 |
| 8 | Alberto Solari Magnasco / Av. Amunátegui | sin semáforo | 38 | 3,0 % | 0 |
| 9 | Brasil / Parque Pedro de Valdivia | sin semáforo | 37 | 2,9 % | 735 |
| 10 | Eduardo de la Barra / Parque Pedro de Valdivia | sin semáforo | 34 | 2,8 % | 260 |

8 de 10 son nodos **sin semáforo** y 6 de 10 son de la **Ruta 5 Norte** (cruces a nivel con enlaces, donde las calles laterales ceden); entre los 10 suman 53 % de la demora de la red. La lista es casi idéntica con el plan fijo y con e2-head-long (`results/diag-demora.json`, `summary.top_nodes`). Un solo cruce sin semáforo (n.º 1, Eduardo de la Barra con Ruta 5 Norte) pesa el doble que el cruce con semáforo más cargado.

### Diagnóstico de Webster

Flujos medidos con el plan fijo (llegadas a la línea de pare por la pista más cargada de cada fase, promedio de 3 semillas, `control.stage_lane_flows`), saturación de planificación 1.800 veh/h/pista (`SAT_FLOW_LANE`; la medida con la mezcla de vehículos es 1.646, que sube la saturación x un 9 %):

- **Flujo crítico por fase**: media 158, p90 350, máximo 574 veh/h/pista (contra 1.800 de saturación).
- **Σ de razones críticas Y** por grupo de semáforos (44 grupos de 2 fases): media 0,18, mediana 0,16, máximo 0,41 (Aguirre / Pedro Pablo Muñoz).
- **Ciclo óptimo de Webster antes del recorte** C = (1,5 L + 5)/(1 − Y) con L = 6 s por fase: **23–39 s (media 29 s) en los 44 grupos, todos bajo el piso de 60 s**. Por eso el plan sale con ciclo 60 en todas las horas: es el piso (`min_cycle`), no un resultado de la fórmula.
- **Grado de saturación x en el simulador con el plan Webster** (flujo medido con ese plan / (s · verde/ciclo)): media 0,22, p90 0,43, máximo 0,61, ninguna de 104 fases sobre 0,9. Con los flujos del plan fijo da igual (media 0,22, máximo 0,52).
- **¿Flujos medidos aguas abajo de un cuello (demanda «hambreada»)?** Parcialmente. Se midieron los flujos con demanda ×0,6 y se escalaron por 1/0,6 (demanda sin ahogo aguas arriba): los flujos totales en las líneas de pare son **1,39 veces** los medidos a demanda completa (22.900 contra 16.500 veh·h sumados), Y sube a media 0,25 y máximo 0,76 y el ciclo sin recortar a 33 s de media (máximo 96 s en un grupo, que con ciclo común arrastra a todos a 77–96 s). Ese plan da **−1,9 % / −1,8 %** de TTI B contra Webster (c0 / punta-sube): igual que todo lo demás. Aun con la demanda «real» los semáforos siguen muy holgados; el ahogo existe pero no cambia la conclusión.

### Sensibilidad: ¿cuánto mueve el plan de semáforos al TTI B?

TTI B abierto, media de 3 semillas (desviación entre semillas entre paréntesis) y % contra Webster. Ciclos reales = suma de verdes + 6 s por fase.

| Plan | Ciclos | c0 | % vs Webster | punta-sube | % vs Webster |
|---|---|---|---|---|---|
| Webster (60 s, piso) | 60 | 10,02 (0,78) | 0 | 6,10 (0,37) | 0 |
| Webster ciclo 40 s | 40 | 9,96 (0,56) | −0,1 % | 5,93 (0,28) | −2,6 % |
| Webster ciclo 90 s | 77–90 | 10,35 (0,65) | +3,4 % | 6,60 (0,15) | +8,5 % |
| Webster ciclo 120 s | 77–120 | 10,44 (0,81) | +4,3 % | 6,29 (0,26) | +3,3 % |
| Webster con flujos sin ahogo | 77–96 | 9,80 (0,33) | −1,9 % | 5,98 (0,29) | −1,8 % |
| CMA (plan optimizado) | 27–109 | 10,67 (0,74) | +6,6 % | 6,03 (0,13) | −0,9 % |
| e2-head-long | variable | 9,88 (0,63) | −1,2 % | 5,98 (0,24) | −1,9 % |
| Plan fijo de la red | – | 11,18 (0,35) | +12,0 % | 7,34 (0,25) | +20,9 % |
| Verdes iguales, ciclo 60 | 60 | 11,59 (0,43) | +16,1 % | 7,30 (0,15) | +19,8 % |
| Todos los verdes en 5 s | 22 | 15,36 (0,03) | +54,2 % | 10,53 (0,03) | +73,2 % |
| Verdes intercambiados (mal a propósito) | 60 | 18,20 (0,50) | +82,6 % | 13,14 (0,10) | +116,1 % |

Barrido de demanda con Webster (c0): TTI B abierto 2,5 / 4,4 / 7,0 / 10,0 / 13,2 con demanda ×0,4 / 0,6 / 0,8 / 1,0 / 1,2; la espera de entrada pasa de 0,6 % a 4 %, 40 %, 56 % y 67 % del total; viajes terminados en la hora: 5.500 / 7.000 / 7.900 / 8.400 / 8.900.

### Lectura en palabras simples

**Los semáforos no son el cuello de botella de esta red, y por eso nada que los controle puede mover mucho el TTI B.**

1. **El tiempo se pierde sobre todo fuera de los semáforos.** Más de la mitad del tiempo perdido (56 % en c0) es espera para entrar a la red, y casi todo lo que se pierde adentro (72 % de la red) ocurre en cruces **sin semáforo**, sobre todo los de la Ruta 5 Norte. Las aproximaciones a los 52 semáforos explican solo ~12 % del total en c0 (~21 % en punta-sube). Aunque un control mágico eliminara toda esa demora directa, el TTI B bajaría como mucho ~12–20 %; los controles reales mueven ±2 %, o sea una fracción pequeña de lo máximo teórico.
2. **Los semáforos están holgados.** Con flujos de 160 veh/h/pista en promedio (máximo 570) contra 1.800 de saturación, Y es 0,18 y la fórmula de Webster pide ciclos de 23–39 s; el piso de 60 s lo fija el código, no la demanda. Con el plan Webster ninguna fase pasa de x = 0,61. Un semáforo con x ≈ 0,2 deja pasar casi cualquier plan razonable.
3. **La sensibilidad lo confirma, en una sola dirección.** Entre todos los planes razonables (Webster en ciclos de 40 a 120 s, CMA, la red entrenada, Webster con flujos sin ahogo) el TTI B se mueve **de −2,6 % a +8,5 %** y mayormente dentro de ±4 %: no hay un plan mejor que Webster por más de ~2–3 %. En cambio un plan **malo sí duele mucho**: el plan fijo de la red +12 / +21 %, verdes iguales +16 / +20 %, todos en 5 s +54 / +73 %, verdes intercambiados +83 / +116 %. Es decir, los semáforos tienen palanca hacia abajo (se puede empeorar mucho), pero casi ninguna hacia arriba: Webster ya está en el piso y el resto del tiempo perdido no depende de los verdes.
4. **La cola de entrada no depende de los verdes.** La fija sobre todo la tasa a la que llega la demanda, y la red se autorregula con el aborto de viajes (28 % de los vehículos que entran se abortan). El TTI B abierto crece casi lineal con la demanda (2,5 → 13,2) y la red termina ~8.400 viajes por hora sin importar el plan.

**Qué daría palanca** (hipótesis para decidir; nada de esto se probó):

- **Los cruces sin semáforo de la Ruta 5 Norte** (los n.º 1, 3, 4 y 7 de la tabla): si en la realidad son enlaces desnivelados o tienen semáforo o prioridad que no se modeló, el simulador está sobrecargando justo ahí. Revisar su geometría y la regla de ceder paso es lo que más mueve la proporción de demora (un solo cruce = 17 % de la red). Es una pregunta de **calibración de la red**, no de control.
- **Calibración de la demanda**: 18.000 solicitudes por hora contra ~8.400 viajes que terminan y ~3.300 abortados. Si la demanda real de esa hora es menor (o la capacidad de la Ruta 5 mayor), el TTI B ≈ 10 es un artefacto de sobresaturación y no un valor del que se pueda esperar mejora por control. A demanda ×0,6 el TTI B es 4,4 y la cola de entrada casi desaparece.
- **Modelo de entrada y aborto**: la espera de entrada (56 %) y el aborto a 6× el tiempo ideal + 120 s definen el TTI B abierto; un criterio de entrada distinto (p. ej. solo medir viajes que entran) cambiaría qué se compara.
- **Otros controles con palanca**: controlar también los cruces sin semáforo (agregar semáforos o glorietas en los nodos calientes) o los enlaces de entrada (dosificación); no los verdes de los 52 semáforos actuales.

**Atajos y límites:** 3 semillas (3001–3003) y 2 escenarios, no las 10 de la validación; la demora de «aproximación» incluye la parte que un vehículo pierde por ir bajo la velocidad máxima aun sin cola (no se separó la demora de flujo libre), y la clase d2 es una aproximación por nodo (no por movimiento), por lo que d1/d2 mezclan espera por rojo y por bloqueo; el reparto se evalúa al final de cada intervalo de 5 s; `x` usa los flujos de llegada a la línea de pare (descarga), que bajo congestión sub-estiman la demanda (por eso se probó la versión escalada); el cálculo de Y usa los 5–60 s y la saturación de 1.800 de `webster_greens`; la lista de nodos es de la semilla 3001 (los ids de nodo cambian entre procesos; los tres controles coinciden en los primeros puestos por coordenadas); los planes de ciclo 90/120 y 40 usan los flujos del plan fijo con `webster_greens` (los verdes se topan a 5–60 s, por eso el ciclo 120 queda en 77–120 s); no se probó ni la reducción de demanda ni las modificaciones de red como controles, solo se midieron.
