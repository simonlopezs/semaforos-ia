# Estado del arte: arquitecturas de IA para control de semáforos

Síntesis de los cinco informes del 09-12-2026 (búsqueda y lectura web; cada informe
marca qué leyó completo y qué solo en resumen):

1. `01-papers-rl-tsc.md`: papers de aprendizaje por refuerzo (RL) para semáforos, 2019–2026.
2. `02-red-completa-y-ciclo.md`: control de red completa y acción sobre ciclo/verdes.
3. `03-despliegues-reales.md`: industria y despliegues en calle.
4. `04-comunidad.md`: practicantes, repos y trampas (Reddit, LinkedIn y Facebook no fueron legibles).
5. `05-paradigmas-alternativos.md`: más allá del RL estándar.

Nuestro diseño, para contrastar: una central que cada pulso (~3 min) cambia en −5..+5 s
los ~88 verdes de los 44 nodos a la vez, verdes 5–60 s, objetivo de demora total de la
red, simulador propio a ~200× tiempo real, aleatorización amplia del mundo con currículo.

## 1. Lo principal

- **Nadie ha publicado exactamente lo que vamos a hacer.** La literatura es casi toda
  descentralizada: un agente por cruce que elige la siguiente fase cada 5–15 s
  (360–720 decisiones por hora contra nuestras ~20). Lo más parecido:
  - **Batch-MARL+ES (2020):** delta acotado ±δ sobre un plan base, por ciclo, 5 nodos.
    Evolution strategies bajó la espera 25 % con ~600 simulaciones; RL encima, 15 % más.
  - **CycLight:** elige ciclo y reparto por ciclo en 25 nodos (PDQN), +8,3 % sobre
    BackPressure en una red sintética. Midió Webster adaptativo entre los peores
    baselines, igual que nosotros.
  - **RegionLight / ABDQ:** acciones ramificadas por región (≤ 5 nodos por agente).
- **Las ganancias reales son de un dígito.** Sobre el mejor baseline, 2–15 % en
  simulación; en campo SCOOT/SCATS dan 2–17 % contra adaptativos. Las cifras de 25–46 %
  salen de comparar contra planes fijos viejos.
- **Max-pressure es difícil de superar** en redes reales irregulares (RESCO, LibSignal).
  Varios métodos coordinados (MPLight, FMA2C) son frágiles ahí.
- **Ningún RL decide solo en la calle a escala.** Lo desplegado o recomienda
  (Google Green Light: un ingeniero aprueba cada cambio) o son pilotos de 3–9 cruces con
  cifras del propio proveedor. Las autoridades aceptan ajustes graduales de parámetros
  que ya manejan: nuestro ±5 s por verde encaja con eso.

## 2. La receta dominante 2024–2026

Codificador por nodo **con parámetros compartidos** → intercambio entre nodos con
**atención o red de grafos (GNN)** → **una cabeza de decisión por nodo** → **PPO/MAPPO**
con **crítico que ve todo** (CityLight, X-Light, HiLight 2025, Unicorn, MADT).

- **Acción conjunta plana no sirve:** CoLight reporta que un agente central con una
  sola salida para toda la red «no aprende bien». Se factoriza: una cabeza por verde
  (para nosotros, 11 opciones −5..+5) con pesos compartidos.
- **Estado global ayuda a coordinar:** HiLight (transformer sobre regiones) y MADT
  (grafo + secuencia) dan a cada nodo contexto de toda la red.
- **Recompensa mezclada:** la local se combina con la de vecinos o la global
  (CityLight 0,2 de vecinos; MA2C descuento espacial; HiLight meta-objetivo global).
- **El estado importa tanto como el modelo** (Advanced-XLight: presión + vehículos en marcha).
- **Entrenar con muchos escenarios generaliza mucho mejor** (X-Light: tiempo de viaje en
  Ingolstadt de 499 s a 278 s al pasar de 1 a 7 escenarios; Kwesiga 2026). Respalda
  nuestra aleatorización con currículo.

## 3. El problema que nadie resolvió: el mérito con una nota global

Con 88 decisiones simultáneas y una sola recompensa (demora de la red), saber qué
cambio ayudó es el punto débil. Opciones encontradas:

| Opción | Idea | Evidencia en semáforos |
|---|---|---|
| Crítico central (MAPPO) | una red estima la demora futura de toda la ciudad | estándar, inestable y caro en muestras en RESCO |
| Descomposición del valor (QMIX, COMA) | el valor total se reparte en aportes por nodo | no convergieron en un benchmark de semáforos (CIKM22) |
| Recompensas de diferencia | «cuánto mejor estuvo la red gracias a G», re-simulando sin el cambio de G | ningún paper de semáforos; nuestro simulador lo hace viable |
| Evolution strategies (ES) | se evalúa la red completa en episodios y se mueve hacia lo que rinde; no necesita repartir el mérito | Batch-MARL+ES; tolera recompensa global retardada |

## 4. Paradigmas alternativos (informe 05)

- **ES / neuroevolución:** el candidato más barato y directo para nuestro caso
  (central, recompensa global, simulador muy rápido). CMA-ES completo escala mal con
  miles de pesos; OpenAI-ES o variantes separables sí.
- **Modelo del mundo / sustituto (surrogate):** una red que aprende a predecir el
  siguiente pulso; sirve para planificar (MPC por pulso), para entender qué mueve qué
  y para destilar a la política. Con un simulador a 200× su ventaja de ahorrar muestras
  pesa menos; queda como segunda fase o como herramienta de análisis.
- **Simulador diferenciable:** el gradiente supera a la búsqueda sin gradiente en alta
  dimensión (Andelfinger 2021), pero reescribir el simulador es caro; posible gemelo
  aproximado de colas.
- **MFD / control perimetral:** no aplica a 2×2 km sin regiones homogéneas; sirve como
  idea de estado agregado (acumulación de vehículos).
- **LLM (LLMLight, Traffic-R1):** no encajan; eligen fase por cruce en segundos, sin
  coordinar la red.

## 5. Trampas y buenas prácticas

- Baselines obligatorios: **max-pressure** y **un plan fijo optimizado** (p. ej. con
  CMA-ES sobre el simulador), no solo el plan fijo actual.
- Varias semillas, demanda de validación **no vista**, y métricas que no sean la propia
  recompensa (ya medimos TTI A, B, PTI, desborde, espera de entrada).
- Reportar **qué cruces o rutas empeoran**, no solo el promedio.
- Vigilar el **reward hacking** (p. ej. bloquear entradas para bajar la demora dentro
  de la red: nuestra espera de entrada ya cuenta en el objetivo).
- Fidelidad del simulador pesa tanto como el algoritmo; la transferencia a la calle
  degrada (Sim2Signal 2026). Se trabaja al final, como decidimos.

## 6. Piezas candidatas para conversar

| Pieza | Opciones con respaldo | Encaje con nuestro diseño |
|---|---|---|
| Representación espacial | MLP plano · GNN/atención entre vecinos · transformer sobre los 44 nodos | grafo o transformer; 44 nodos es barato |
| Tiempo | últimas N fotos · red recurrente | necesario: una onda de cola cruza la zona en 2–3 pulsos |
| Salida | una cabeza por verde, 11 opciones, pesos compartidos | encaje directo |
| Aprendizaje | PPO con crítico central · ES/neuroevolución · híbrido ES → RL | ES calza con recompensa global y simulador rápido |
| Mérito | crítico central · recompensas de diferencia re-simuladas | lo nuestro sería novedoso |
| Modelo del mundo | predictor del siguiente pulso | fase 2 o herramienta de análisis |

**Mediciones baratas antes de elegir** (sugeridas por los informes 02 y 05):
1. Ruido de la demora entre semillas (para saber qué diferencia es real).
2. Techo de un **plan fijo optimizado** con CMA-ES frente al plan actual y max-pressure:
   dice cuánto se gana solo con mejores tiempos fijos.
3. ES directo sobre los deltas por pulso con una política simple, como línea base de la red.

## Mediciones previas a la arquitectura (10-12-2026)

Motor Rust, Aguirre / Ruta 5, punta estática, tráfico 1,0, warm-up 900 s. Script:
`optimize_fixed_plan.py` (`noise`, `optimize`, `validate`). Resultados en
`results/seed-noise-aguirre-rust.json` y `results/cmaes-fixed-plan-aguirre-rust.json`.

### 1. Ruido entre semillas

Plan fijo actual (todos los verdes en 30 s), 20 semillas, 900 + 3.600 s.

| medida | media | sd | CV |
|---|---|---|---|
| TTI B | 5,53 | 0,10 | 1,7 % |
| TTI A | 5,65 | 0,16 | 2,9 % |
| PTI | 9,27 | 0,52 | 5,7 % |
| demora/viaje (s) | 248,5 | 6,0 | 2,4 % |
| demora total (veh-h) | 1.171 | 25 | 2,1 % |
| desborde (s) | 44.949 | 2.872 | 6,4 % |
| espera de entrada (veh-h) | 185 | 18,9 | 10,2 % |

Semillas por plan para detectar una diferencia de TTI B con 95 % de confianza (bilateral) y
potencia 80 % (95 %), aproximación normal:

| diferencia | sin parear | pareado (semillas comunes) |
|---|---|---|
| 2 % (0,11) | 13 (24) | 9 (16) |
| 5 % (0,28) | 3 (5) | 3 (4) |

El pareo ayuda poco: con 10 semillas comunes, fixed vs webster, la sd de la diferencia de TTI B es
0,109 contra 0,135 sin parear (−19 %; correlación entre planes 0,35; en demora/viaje ≈ 0). Las
trayectorias divergen rápido aunque la semilla sea la misma. Regla: **10 semillas** para
diferencias de ~2–3 %, **5** para 5 % o más; mismas semillas para todos los planes de todas formas.

### 2. Techo de un plan fijo optimizado (CMA-ES)

104 verdes (52 nodos × 2 etapas) en [5, 60] s, plan fijo todo el episodio, objetivo TTI B medio sobre
3 semillas nuevas por generación, 900 + 1.800 s, población 17, sigma0 0,15, desde el plan actual.
79 generaciones (135 min de pared, 4 procesos las primeras 43 y 8 el resto). La mejora sobre el plan
actual (mismas semillas) llegó a ~−15 % hacia la generación 20 y se quedó entre −12 y −15 %
(sigma 0,15 → 0,087): meseta, no convergencia total.

Validación: 10 semillas nuevas (1001–1010), 900 + 3.600 s, % contra el plan fijo actual con
semillas comunes (± error estándar de la diferencia pareada).

| tráfico | plan | TTI B | demora/viaje | desborde | espera entrada | viajes |
|---|---|---|---|---|---|---|
| ×0,8 | actual | 4,94 | 234,9 s | 38.097 | 73 h | 7.721 |
| | **CMA-ES** | 4,47 (−9,4 ± 1,3 %) | 140,7 (−40 %) | 14.630 (−62 %) | 87 h (+23 %) | 6.088 (−21 %) |
| | webster | 4,90 (−0,8 %) | 224,4 (−4 %) | 49.423 (+30 %) | 75 h (+5 %) | 7.867 (+2 %) |
| | max_pressure | 5,18 (+4,9 %) | 215,4 (−8 %) | 58.706 (+55 %) | 92 h (+30 %) | 6.962 (−10 %) |
| ×1,0 | actual | 5,58 | 252,6 s | 44.633 | 186 h | 8.215 |
| | **CMA-ES** | 4,84 (−13,3 ± 0,8 %) | 160,6 (−36 %) | 22.258 (−50 %) | 127 h (−31 %) | 6.983 (−15 %) |
| | webster | 5,47 (−1,8 %) | 243,0 (−4 %) | 54.019 (+22 %) | 175 h (−5 %) | 8.553 (+4 %) |
| | max_pressure | 5,79 (+3,8 %) | 242,4 (−4 %) | 64.035 (+44 %) | 156 h (−16 %) | 7.457 (−9 %) |
| ×1,2 | actual | 5,88 | 251,5 s | 50.478 | 272 h | 8.426 |
| | **CMA-ES** | 5,24 (−10,8 ± 0,9 %) | 173,1 (−31 %) | 30.027 (−41 %) | 194 h (−29 %) | 7.563 (−10 %) |
| | webster | 5,85 (−0,6 %) | 247,6 (−2 %) | 60.927 (+21 %) | 270 h (0 %) | 8.810 (+5 %) |
| | max_pressure | 6,31 (+7,3 %) | 253,5 (+1 %) | 69.889 (+39 %) | 255 h (−5 %) | 7.408 (−12 %) |

El plan optimizado sigue ganando con demanda ×0,8 y ×1,2 (−9 a −13 % de TTI B), aunque se optimizó solo
con ×1,0. **Cuidado al leerlo:** completa menos viajes (−10 a −21 %) y entran menos vehículos al
modelo (viajes totales 9.706 contra 11.081 en ×1,0). La demora por viaje y el TTI B bajan en parte
porque se sirve menos demanda; hay que entender por qué (qué pasa con los viajes abortados y con los
que no entran) antes de usar este plan como techo de referencia o de entrenar contra TTI B.
El ciclo del plan óptimo: media 75 s (rango 24–120 s; el plan actual 72 s); 17 de 52 nodos con
verdes muy desiguales (|g0 − g1| ≥ 30 s) y 22 de 104 verdes pegados a un límite (5 o 60 s). Los
nodos que más cambian están en el extremo este (x ≈ 660–990 m: p. ej. 60/5, 5/60, 48/60) y en el
extremo oeste (x ≈ −230 a −320, y ≈ −880: 5/50, 5/46). Verdes por nodo en el JSON, claves
`k:x,y` (orden por posición; los ids de nodo cambian en cada construcción).

### Re-evaluación con la métrica corregida (10-12-2026)

La tabla anterior usa la métrica con el agujero: la demanda que no cabía en la cola de entrada
(> 50) se descartaba y su espera dejaba de contar, así que un plan «mejoraba» TTI B sirviendo
menos demanda (el −13 % de CMA-ES venía con −15 % de viajes). Con el núcleo Rust corregido
(`docs/nucleo-rust.md`, «Demanda nunca descartada») nada se descarta y el objetivo es
**TTI B abierto** (`tti_total_open`: viajes terminados + no terminados + solicitudes en espera,
cola virtual incluida). Mismas 10 semillas (1001–1010), tráfico ×1,0, 900 + 3.600 s, % contra el plan
actual con semillas comunes (± error estándar pareado). Fuente: `results/cmaes-validation-fixedmetric.json`.

| plan | TTI B abierto | vs actual | viajes terminados | solicitudes en cola virtual |
|---|---|---|---|---|
| actual (todo 30 s) | 11,37 | — | 8.150 | 3.066 |
| CMA-ES (métrica antigua) | 16,58 | **+46,2 ± 2,7 %** | 7.007 | 5.040 |
| Webster | 9,19 | −19,0 ± 1,5 % | 8.610 | 2.208 |
| max-pressure | 9,93 | −12,5 ± 1,6 % | 7.366 | 2.401 |

Lectura: el plan CMA-ES anterior explotaba el agujero y con la métrica correcta es el peor;
Webster y max-pressure sí mejoran el plan actual. El listón de «plan fijo optimizado» hay que
rehacerlo: CMA-ES relanzado el 10-12-2026 con TTI B abierto como objetivo (unidad
`semaforos-cmaes`, 3 h, validación final con caché nueva en `results/cmaes-fixed-plan-aguirre-rust.json`;
el estado y el JSON antiguos quedan como `*-oldmetric.*`). Los números de demora y TTI B de las
secciones anteriores de este documento no son comparables con los de esta tabla (TTI B abierto ≈ 2× el
TTI B de los terminados).
