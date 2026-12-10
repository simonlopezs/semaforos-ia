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
