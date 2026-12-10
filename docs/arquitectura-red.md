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
| `predictor.py` | Interfaz `Predictor.predict(obs, cambio_de_verdes) → obs del próximo pulso`; `PredictorEnsemble` (copias, media y dispersión); `PersistencePredictor` (provisional: filas quietas, cada segundo de verde extra despacha `discharge_m_per_green_s` metros); `consequence_features` → tensor [G, 11, k] de la mirada de un paso (cambio de metros detenidos del cruce, cambio de ocupación máxima, incertidumbre entre copias). |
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

### Qué falta para conectarlo al simulador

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
3. **Predictora física.** Reemplazar `PersistencePredictor` por el mini simulador
   (filas en metros + matriz de virajes + verdes) con su residuo aprendido y el
   conjunto de copias, según lo que mida
   `docs/investigacion/06-matriz-virajes-mini-simulador.md`. `consequence_features`
   hoy hace G × 11 predicciones de a una; con la física real conviene vectorizarlas.
4. **Rendimiento.** Con 88 verdes y 11 opciones, la mirada de un paso son ~970
   predicciones por pulso: medir su costo frente al pulso de Rust (~16 s por episodio de
   75 min, ≈ 0,6 s por pulso de 180 s) antes de activarla en ES. Sin ella (`consequence_k = 0` o ceros) la red ya
   funciona.
