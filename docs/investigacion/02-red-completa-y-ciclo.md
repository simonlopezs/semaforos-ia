# 02. Control de red completa y acción a nivel de ciclo / split

Fecha de la investigación: 2026-12-09. Solo búsqueda y lectura web (sin APIs de pago).
Ángulo: arquitecturas centralizadas o de red completa, con acción sobre la duración de los verdes (ciclo/split) en vez de "fase siguiente".

**Nivel de verificación.** Cada ficha indica qué se leyó. "Leído" significa que obtuve el texto del artículo (HTML o PDF) y extraje los datos de ahí; "solo resumen" significa que solo vi el abstract o un extracto. Las cifras de los artículos de 2026 (MADT, MA2B-DDQN, CoordLight) las extrajo un modelo pequeño de WebFetch desde el HTML, sin que yo las cotejara contra el PDF; trátelas como orientativas. Hay un artículo retirado (ver 2.8).

## 1. Resumen ejecutivo

1. **No existe, en lo que encontré, un trabajo que haga exactamente lo nuestro**: una central única que, cada ~3 min, ajusta ±5 s los verdes de ~44 nodos a la vez, optimizando la demora total de la red. Lo más cercano son tres familias que cubren cada una un pedazo.
2. **Acción a nivel de ciclo/split** (CycLight, DHCP, MA2B-DDQN, batch-MARL+ES): existe y funciona, pero siempre con **decisión por intersección una vez por ciclo (60–120 s)**, redes de 3 a 25 nodos, y casi siempre cada nodo aprende por su cuenta con atención a vecinos. Ninguna usa pulsos de 3 min con deltas ±5 s sobre toda la red.
3. **Acción combinatoria** (88 salidas × 11 opciones = 11^88 acciones conjuntas): la solución dominante es **factorizar**. BDQ/action branching (RegionLight), una cabeza por nodo con parámetros compartidos (CityLight, HiLight, MADT) o descomposición de valor (QMIX en perimeter control). Nadie usa un Q conjunto. El máximo que vi con BDQ real es 5 nodos por agente (RegionLight); a 44 nodos en un solo agente no encontré precedente publicado.
4. **Coordinación de red**: lo que más reporta ganancia contra CoLight/MaxPressure es meter **estado global o regional al critic o al actor** (HiLight: meta-política con Transformer sobre regiones, 2,6–6,8 % mejor que el mejor baseline en una red de 2668 intersecciones; MADT: GAT + secuencia). Las ganancias reportadas sobre el mejor baseline son de un solo dígito (3–12 %), lo cual coincide con nuestro hallazgo de que el control local lleva 4–6 %.
5. **MFD / perimeter control** resuelve un problema distinto (limitar la entrada a una región cuando se acerca a la saturación). En nuestra zona de 2×2 km sin cordón de compuertas definido solo sirve como **idea de estado agregado** (acumulación de vehículos) y como argumento de que el control local por sí solo no evita el gridlock (Yu et al.). Zhou y Gayah igualan a un MPC con QMIX en 7 regiones, con acción bang-bang binaria.
6. **Lo más transferible a nuestro diseño**: (a) política de parámetros compartidos con una cabeza categórica de 11 opciones por nodo, encima de un GNN/atención, con **crítico global** (el objetivo TTI es global); (b) acción como delta acotado sobre un plan base, que es lo que ya hace Batch-MARL (±δ sobre plan fijo); (c) **evolution strategies / CMA-ES sobre el plan** como baseline o inicialización, aprovechando el simulador de 200× (ES redujo 25 % la espera con ~600 simulaciones en 5 nodos).
7. **Lo que no encaja**: acción "fase siguiente" cada 5–15 s (la inmensa mayoría de la literatura: CoLight, MPLight, CityLight, CoordLight); ciclo fijo común impuesto (DHCP); horizontes de episodio de 1 h con decisiones cada 10 s (nuestro pulso es ~20 decisiones por hora).
8. **Brecha**: ningún artículo que leí reporta la métrica que nos importa (demora total de red con desborde de colas medido aparte) y casi todos comparan con MaxPressure/FixedTime en redes sintéticas o CityFlow. No hay evidencia publicada de que esto escale a ~88 salidas simultáneas con un único agente.

## 2. Tabla comparativa

| # | Trabajo | Acción | Quién decide | Escala máx. probada | Algoritmo | Lectura |
|---|---|---|---|---|---|---|
| 2.1 | CycLight (Han et al., 2024) | ciclo (60–120 s) + splits continuos, por ciclo | cada nodo, atención a vecinos | grilla sintética 5×5 (SUMO) | PDQN multiagente | HTML leído |
| 2.2 | DHCP (Gu et al., 2025) | split NS/EW y recto/giro, ciclo fijo 60 s | 2 niveles por nodo | 3 redes CityFlow (nº nodos no claro) | DDPG jerárquico | HTML leído |
| 2.3 | MA2B-DDQN (Zhang et al., 2026) | split entre 2 fases (49 opciones) + duración global (41) | un Q con n+1 ramas | corredor de 3 nodos (VISSIM) | action branching + Double DQN | HTML leído (parcial) |
| 2.4 | RegionLight (Gu et al.) | fase siguiente, por nodo | un agente por región estrella (≤5 nodos) | 4×4 y 16×3 (Manhattan) | BDQ adaptativo | HTML leído |
| 2.5 | HiLight 2025 (Zhu et al.) | fase (8) cada 10 s | meta-política regional + agentes por nodo | Manhattan 2668 nodos (SUMO) | PPO jerárquico + Transformer/LSTM | HTML leído |
| 2.6 | CityLight (Tsinghua) | fase cada 15 s | un agente por nodo, parámetros compartidos | hasta ~14 000 nodos (MOSS) | MAPPO | HTML leído |
| 2.7 | MADT (2026) | fase cada 5 s | todos los nodos en paralelo, secuencia | 16 nodos | Decision Transformer + GAT, offline | HTML leído (parcial) |
| 2.8 | Single-agent regional (Li et al.) | elegir nodo y ajustar split | agente único | no indicado | DreamerV3 | **retirado**; solo abstract |
| 2.9 | Batch-MARL + ES (2020) | ±δ en duración de fases, por ciclo, sobre plan fijo | cada nodo | 5 nodos (VISSIM) | NES + MADDPG batch | HTML leído |
| 2.10 | Zhou y Gayah (perimeter, multi-región) | metering bang-bang por región | un agente por región | 7 regiones (modelo macroscópico) | QMIX / Double DQN | PDF leído (parcial) |
| 2.11 | Yu et al. (cordon heterogéneo) | tasa de metering por señal de cordón | un agente por señal | no obtenido | MARL + regularización física MFD | solo abstract |
| 2.12 | Jerárquico MFC/GWC/PAC (2025) | elige estrategia de coordinación (ciclo/offset/split por MILP) | 3 niveles | corredor de 6 nodos | PPO jerárquico | HTML leído |
| 2.13 | CoordLight (2026) | fase cada 5 s | un agente por nodo, atención a vecinos | 196 nodos (CityFlow) | IPPO con vecinos | HTML leído (parcial) |

## 3. Fichas

### 2.1 CycLight: nivel de ciclo en red, PDQN
- **Arquitectura**: un agente por intersección, con atención sobre vecinos; cada agente es un PDQN (acciones híbridas discreto + continuo).
- **Entradas**: serie temporal de conteos de vehículos en los 100 m previos a la línea de pare, al final de cada fase, concatenada a lo largo del ciclo; estado y fase de los vecinos; tiempo restante de ciclo.
- **Salidas**: ciclo en {60, 72, 84, 96, 108, 120} s (discreto) y factores de reparto del verde entre 4 fases (continuos, suman 1); verde mínimo 12 s, amarillo 3 s.
- **Algoritmo**: PDQN multiagente. Recompensa: espera media negativa por vehículo en el ciclo previo, con penalización por colas dobles/triples, promediada con la de los vecinos.
- **Escala**: grilla sintética 5×5 en SUMO, demanda variable.
- **Resultados** (espera media s/veh, Tabla 3): CycLight 205,15; Backpressure por ciclo 223,75; MAADDPG 256,88; PDQN individual 276,35; Webster adaptativo 271,68. Es 8,3 % mejor que el mejor baseline. Variante con información 5 s antes de terminar el ciclo casi idéntica (robusta a retraso de comunicación).
- **Limitaciones**: una sola red sintética, solo simulación, sin peatones, prueba de campo pendiente.
- **Dato útil para nosotros**: Webster adaptativo (que es parecido a nuestro "Webster por pulso") fue de los peores, lo que cuadra con nuestro hallazgo.

### 2.2 DHCP: planificador de ciclo jerárquico
- **Arquitectura**: dos niveles DDPG. El alto reparte el ciclo entre NS y EW; el bajo reparte cada dirección entre recto y giro. Parámetros compartidos entre direcciones.
- **Entradas**: ola (conteo) y cola por carril entrante; en el nivel bajo, además la duración asignada a su dirección.
- **Salidas**: una escala en [-1, 1] por nivel, mapeada a proporción; mínimo 5 s por fase, ciclo total fijo de 60 s, redondeo a segundos enteros.
- **Algoritmo**: DDPG, ruido gaussiano 0,1, γ=0,9, 2000 episodios. Recompensa: cola total negativa.
- **Escala**: CityFlow, Jinan (3 flujos), Hangzhou (plano y pico) y sintética. El número de nodos no queda claro en lo que leí.
- **Resultados** (tiempo de viaje medio, s): Jinan F1 292,15 vs CoLight 296,99; Hangzhou pico 394,37 vs 448,74; sintética 221,74 vs 240,91; FixedTime 660–970. Gana en las seis escenas, con márgenes pequeños salvo pico y sintética.
- **Limitaciones** (declaradas): ciclo total fijo, sin coordinación entre nodos (queda como trabajo futuro), solo cruces de 4 ramas.
- **Relevancia**: confirma que repartir el ciclo en proporciones es una acción viable y barata, pero es 100 % local.

### 2.3 MA2B-DDQN: action branching para split
- **Arquitectura**: un solo Double DQN con extractor compartido (2 capas densas + LayerNorm) y n+1 cabezas: n locales y una global.
- **Salidas**: cabeza local = reparto de verde entre las dos fases siguientes (p de 0,02 a 0,98, 49 opciones); cabeza global = duración total de ese par de fases, 30–70 s (41 opciones).
- **Entradas**: ocupación, velocidad, aceleración por celda en carriles entrantes; peatones en 8 zonas; fase actual one-hot.
- **Recompensa**: viajeros demorados (vehículos < 5 km/h y peatones esperando), con ocupantes.
- **Escala**: un corredor de 3 intersecciones en Melbourne (VISSIM).
- **Resultados**: mejoras de 2,9 % a 16,4 % sobre MA2B-DQN según escenario; Webster y onda verde fueron los peores. Faltaron los escenarios 5–7 en lo que alcancé a leer.
- **Limitaciones**: solo 3 nodos, un simulador, amarillos y mínimos fijos, ganancia modesta de Double-Q.
- **Relevancia**: es el único con **cabeza global + cabezas locales** sobre duración de verdes. Es el patrón más cercano a "una central, muchas salidas discretas", pero probado en 3 nodos.

### 2.4 RegionLight: BDQ para acción conjunta regional
- **Arquitectura**: la red se parte en regiones "estrella" (un centro + hasta 4 vecinos) resolviendo un problema de conjunto dominante mínimo; un agente por región (parámetros y memoria compartidos). BDQ con una rama por intersección: la salida crece linealmente y no como k^N. "ABDQ" calcula objetivo y pérdida solo sobre ramas activas (excluye intersecciones ficticias de relleno).
- **Entradas**: conteo de vehículos en espera y total por carril + fase actual de todos los nodos de la región.
- **Salida**: fase (4 opciones) por nodo.
- **Resultados** (tiempo de viaje medio): Hangzhou plano 319,14 vs 326,23 (mejor RL) y 482,19 (fijo); Hangzhou pico 402,02 vs 479,25; Manhattan 176,46 vs 181,25. ABDQ vs BDQ: 1–5 % en tiempo de viaje y hasta ~24 % en cola.
- **Limitaciones**: agentes regionales independientes entre sí, solo 4 fases, no probado en redes no-grilla.
- **Relevancia**: es la evidencia más directa de que **BDQ funciona para decisiones conjuntas**. Nuestro caso sería una sola región de 44 nodos con 11 opciones, 9× más ramas que su máximo.

### 2.5 HiLight 2025: meta-política Transformer + sub-políticas
- **Arquitectura**: meta-política que parte la red en M subregiones (Manhattan 4×15 = 60 subregiones, ~45 nodos cada una), Transformer de 3 capas sobre subregiones + LSTM de 4 capas por subregión; produce un vector de sub-meta global. Cada nodo es un agente actor-crítico con parámetros compartidos, que ve a sus 4 vecinos con atención de grafo y recibe además el vector global.
- **Salida**: una de 8 fases cada 10 s (amarillo 5 s), episodios de 3600 s.
- **Recompensa**: local (cola, espera, demora, presión) + penalización por no cumplir la sub-meta global de espera/cola.
- **Algoritmo**: PPO, 380 000 pasos, ~19 h en una RTX 4090 (según el artículo).
- **Resultados**: Manhattan2668, tiempo de viaje en 3 flujos (690,88 / 913,84 / 980,24 s); media 861,65 vs 948,09 del siguiente (GESA); ganancias 2,6–6,8 % sobre los mejores baselines. Mejor en Grid4×4, Arterial4×4, Ingolstadt21, Grid5×5; competitivo en Cologne8.
- **Limitaciones** (declaradas): asume observabilidad global completa, solo SUMO.
- **Relevancia**: es la receta publicada más cercana a "coordinación de red" con estado global. Pero sigue siendo fase cada 10 s y la ganancia de coordinación es de un dígito.

### 2.6 CityLight: parámetros compartidos a escala ciudad
- **Arquitectura**: MAPPO con una sola política para todos los nodos; módulo de representación universal (reindexa fases en orden semántico), codificador de relaciones con vecinos (cruce vs. misma vía), atención de fusión por grupos, y recompensa que integra la de los vecinos (α ∈ {0,1; 0,2; 0,3}).
- **Salida**: fase cada 15 s en una hora punta.
- **Escala**: Manhattan 196, Chaoyang 97, Beijing centro 885, Jinan ~3930–4064, Beijing 13 952 nodos (simulador MOSS).
- **Resultados**: +8,7 a +14,5 % de throughput sobre el mejor baseline. El abstract, el texto y las tablas no coinciden del todo.
- **Limitaciones**: un simulador, un escenario de una hora; baselines fuertes (CoLight, LLMLight) excluidos a escala ciudad por memoria o costo.
- **Relevancia**: prueba que **compartir parámetros** es lo que hace escalable la salida por nodo. Para 44 nodos no hace falta ese extremo.

### 2.7 MADT: Decision Transformer multiagente (2026)
- **Arquitectura**: MLP por nodo + embedding de agente y tiempo, 2 capas GAT, Transformer causal de 3 capas (128, 4 cabezas) sobre tokens retorno restante (return-to-go) / observación / acción. **Cabezas de acción en paralelo, no autoregresivas.** Entrenamiento offline por entropía cruzada.
- **Datos**: 1000 episodios de 1 h por escenario generados con MaxPressure (~720 000 decisiones); demanda 70 % nominal, 20 % alta, 10 % baja.
- **Escala**: 9, 16, 16 (Atlanta) y 15 (Boston) nodos. Tabla de tiempos hasta 36.
- **Resultados** (reportados): −5,3 a −5,9 % de tiempo de viaje vs CoLight; sin GAT +8,4 %; sin condicionamiento por retorno +5,2 %.
- **Limitaciones** (declaradas): escala a ciudad no probada, depende de la calidad de los datos MaxPressure, se degrada 12–18 % con incidentes y a 2,3 % de ganancia en sobresaturación.
- **Nota**: preprint de 2026; las cifras vienen de un extracto y no pude cotejarlas. Sospechosamente redondas y limpias, cautela.

### 2.8 Single-agent regional (Li, Zeng, Yu)
- Agente único DreamerV3 con acción en dos etapas (elegir nodo, ajustar su split), estado/acción/recompensa basados en longitud de cola estimable con vehículos sonda.
- **El artículo fue retirado**: un comentario del revisor dice que las ganancias venían de un factor de escala de volumen incorrecto. **No usar sus resultados.** Solo vale la idea de descomponer la acción en dos etapas, que no tiene respaldo empírico aquí.
- Leído: solo la página del abstract.

### 2.9 Batch-MARL + ES: ajuste ±δ sobre plan fijo
- **Arquitectura**: etapa 1, Natural Evolution Strategies sobre el vector con **todas las duraciones de fase de toda la red**; etapa 2, MADDPG por lotes con acción acotada ±δ sobre ese plan, decidida al inicio de cada ciclo, con *batch augmentation* y recorte de recompensa sustituta.
- **Escala**: 5 intersecciones (5, 3, 2, 2, 2 fases), VISSIM, rush 17:30–18:00.
- **Resultados**: ES −25 % en espera con ~600 evaluaciones; MARL añade −15 %; total −36 % (en otra sección dice 35 %) vs plan fijo vigente.
- **Limitaciones**: una red y una ventana, hiperparámetros sin ajustar, el plan ES no usa sensores en tiempo real.
- **Relevancia**: **es el diseño de acción más parecido al nuestro** (delta acotado sobre plan base, a nivel de ciclo). Y muestra que buscar el plan con ES, usando el simulador como caja negra, es barato.

### 2.10 Zhou y Gayah: perimeter metering multi-región
- **Arquitectura**: un agente por región, QMIX con Double DQN, entrenamiento centralizado y ejecución descentralizada. Acción bang-bang (mínimo o máximo) para dos controladores de perímetro por región, 4 acciones por agente. Estado: acumulaciones y demandas.
- **Recompensa**: viajes completados por paso, normalizada, con gran penalización por gridlock.
- **Escala**: 7 regiones (modelo macroscópico, no microsimulación).
- **Resultado**: según el abstract y la discusión, **comparable a MPC** (incluso ligeramente mayor en viajes acumulados en una de las pruebas), robusto a ruido de entrada y transferible. No extraje cifras exactas.
- **Limitaciones**: solo modelo macroscópico, requiere definir regiones homogéneas y un perímetro con controladores.
- **Relevancia**: muestra que la descomposición de valor (QMIX/VDN) sirve para acciones conjuntas con 7 agentes; pero su acción es binaria.

### 2.11 Otros de MFD (solo abstract)
- **Li et al., arXiv 2305.19291**: perimeter control model-free con RL, sin MFD ni modelo de transmisión, tasas homogéneas en microsimulación. Abstract: "comparable" a un método basado en modelo. Sin cifras.
- **Yu et al., arXiv 2308.12985**: metering heterogéneo por señal de cordón, MARL con regularización física (conocimiento MFD en los valores de acción), dos etapas (feedback global y reparto local). Abstract: supera a controles feedback del estado del arte en throughput, demora y emisiones. El PDF no se pudo extraer; no leí resultados. Sirve de argumento: **el control local de intersecciones puede causar gridlock en redes sobresaturadas**.
- **Multi-hop pressure (arXiv 2409.00753)** y **MFD-DDPG (PMC10535160)**: vistos solo en resultados de búsqueda.

### 2.12 Jerárquico MFC / GWC / PAC (corredor)
- Tres niveles: coordinador de alto nivel elige una estrategia (acíclica, máx. flujo, onda verde); coordinador de corredor resuelve MILP (ciclo común, splits, offsets); agentes PPO eligen la fase con máscara de acciones.
- Escala: un corredor de 6 nodos en SUMO. En demanda media y baja, la estrategia sin coordinación (PAC) tuvo menor tiempo de viaje que MFC o GWC; en demanda alta MFC dio más throughput.
- Limitaciones: simulación, un corredor, dependencia de pesos de recompensa.
- **Relevancia**: dato incómodo: la coordinación por ciclo común puede **empeorar** la demora de red fuera de la hora punta.

### 2.13 CoordLight (2026)
- Decentralizado: cada nodo con IPPO ampliado con atención a vecinos (NAPO) y codificación de estado por teoría de colas (QDSE). 196 nodos (Nueva York) en CityFlow; 748,32 / 1039,15 s vs 771,92 / 1106,69 de SocialLight.
- Limitación declarada: fase fija de 5 s, grillas homogéneas, sin ciclo.
- El texto afirma que RL centralizado sufre crecimiento exponencial del espacio conjunto y retraso de centralización (cita de su introducción, no verificada).

## 4. Cómo manejan el espacio combinatorio (88 × 11)

| Técnica | Quién | Costo / límite | ¿Aplica? |
|---|---|---|---|
| Un Q sobre la acción conjunta | nadie a esta escala | 11^88 | No |
| **Action branching (BDQ)**: cabeza por salida, tronco común, Q por rama | RegionLight (≤5 nodos), MA2B-DDQN (3 nodos + 1 global) | salida lineal; supone independencia condicional entre ramas dado el estado; la política no modela interacciones entre decisiones | **Sí**, es el primer candidato; 88 ramas de 11 opciones |
| **Política categórica factorizada por nodo con parámetros compartidos** (PPO/MAPPO) | CityLight, HiLight, MADT, CoordLight | 1 cabeza con 11 logits aplicada 44 veces (×2 si cada etapa tiene su verde); gradiente por ventaja global | **Sí**, preferible si queremos GNN |
| Descomposición de valor (VDN/QMIX) | Zhou y Gayah | monotonicidad restringe la expresividad | Posible; poco usada en TSC |
| Crítico centralizado + actores descentralizados (CCDA) | Wang (visto solo en resultados de búsqueda) | — | Sí, como variante del anterior |
| Autoregresivo / secuencial | no encontré aplicación a TSC; MADT lo menciona como lo que **no** hace (cita MAT) | latencia O(N) en inferencia, no es problema a 44 nodos | Opción de investigación |
| Acción en dos etapas (elegir nodo, luego ajustar) | Li et al. (retirado) | 1 cambio por paso; con 3 min de pulso, 44 pasos lo harían inviable | No |
| Búsqueda directa de política/plan (ES, CMA-ES) | Batch-MARL (NES sobre vector de plan), CMA-ES en VSL de autopistas | cientos–miles de evaluaciones del simulador | **Sí**, el simulador a 200× lo permite |

## 5. Qué encaja con nuestro diseño y qué no

**Encaja**
- *Acción delta acotada sobre el plan, por ciclo*: Batch-MARL lo hace con ±δ por nodo. Es el único precedente de nuestro tipo de acción.
- *Salida factorizada con tronco compartido*: BDQ o categórica por nodo. Con 11 opciones por nodo y un tronco que ve toda la red, el costo es lineal.
- *Estado global o regional en la política*: HiLight y MADT atribuyen sus ganancias a eso. Es coherente con nuestro diagnóstico "problema de coordinación de red".
- *Objetivo global (TTI)*: casi todos usan recompensas locales promediadas con vecinos (CityLight, CycLight). Nosotros podemos usar la recompensa global directamente, pero eso agrava la asignación de crédito entre 88 salidas: es el riesgo principal y ningún artículo lo resuelve para 88 salidas con un solo agente. Alternativas: crítico con baseline contrafactual por nodo, o recompensa de diferencia.
- *ES/CMA-ES como baseline e inicialización*: barato con 200× tiempo real, y da una cota de "cuánto se puede ganar con un plan fijo óptimo" antes de gastar en RL.
- *Estado agregado tipo MFD* (acumulación total, desbalance entre zonas) como entrada global.

**No encaja o requiere adaptación**
- Todo lo de "fase siguiente cada 5–15 s" (CoLight, CityLight, CoordLight, HiLight, MADT): sirve para arquitectura de red, no de acción.
- Ciclo fijo o común (DHCP, MFC): nuestros verdes cambian ±5 s por pulso y el ciclo resultante varía por nodo.
- Perimeter control: requiere regiones homogéneas y compuertas; en 2×2 km con 44 nodos no hay región interna/externa clara. Solo una referencia de motivación.
- Single-agent regional de Li et al.: retirado.
- Horizonte: nuestro pulso de 3 min da ~20 decisiones por hora; los trabajos usan 360–720 decisiones por hora. Aprendizaje con muy pocos pasos por episodio y recompensa retrasada.

## 6. Qué no pude confirmar
- CycLight: el PDF supera el límite de descarga; usé el HTML (v1), que dio estado, recompensa, tabla y limitaciones.
- Zhou y Gayah: leí el abstract e introducción, y partes de la formulación; **no leí la sección de resultados numéricos completa**.
- Yu et al. (2308.12985), Li et al. (2305.19291), Multi-hop pressure, MFD-DDPG y el trabajo de offsets de Diaz et al. (2008.02691): solo abstracts/resultados de búsqueda.
- Surrogate-assisted cooperative signal optimization (2103.02107): extraje el abstract; no leí resultados.
- Artículos MADT, MA2B-DDQN y CoordLight (2026): extractos resumidos por WebFetch, sin cotejo manual.
- No busqué literatura en revistas con acceso restringido (Transportation Research Part C, IEEE T-ITS) ni tesis; la cobertura es sobre todo arXiv. Tampoco encontré trabajo publicado con "FeUdal" aplicado a TSC regional.

## 7. Fuentes
- CycLight: https://arxiv.org/abs/2401.08121 (HTML: https://arxiv.org/html/2401.08121v1)
- DHCP (Deep Hierarchical Cycle Planner): https://arxiv.org/html/2509.03118v1
- MA2B-DDQN: https://arxiv.org/abs/2602.02959 (HTML: https://arxiv.org/html/2602.02959)
- RegionLight / constrained network partition + adaptive BDQ: https://arxiv.org/abs/2303.11899 (HTML: https://ar5iv.labs.arxiv.org/html/2303.11899)
- HiLight 2025: https://arxiv.org/html/2506.14391v2
- HiLight AAAI 2021: https://ojs.aaai.org/index.php/AAAI/article/view/16147
- CityLight: https://arxiv.org/html/2406.02126v3
- MADT: https://arxiv.org/abs/2602.02903
- CoordLight: https://arxiv.org/html/2603.24366v1
- CoLight: https://arxiv.org/abs/1905.05717
- Single-agent regional (retirado): https://arxiv.org/abs/2511.00551
- Batch-Augmented MARL + ES: https://arxiv.org/abs/2005.09624
- Hierarchical MFC/GWC/PAC: https://arxiv.org/html/2508.20102v1
- Offsets con deep RL (Diaz et al.): https://arxiv.org/abs/2008.02691
- Zhou y Gayah, multi-región: https://par.nsf.gov/servlets/purl/10403488
- Zhou y Gayah, dos regiones: https://par.nsf.gov/servlets/purl/10220025 y https://par.nsf.gov/servlets/purl/10219829
- Yu et al., cordon heterogéneo: https://arxiv.org/abs/2308.12985
- Li et al., perimeter model-free: https://arxiv.org/abs/2305.19291
- MFD-DDPG: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10535160/
- Multi-hop pressure: https://arxiv.org/abs/2409.00753
- Surrogate-assisted cooperative signal optimization: https://arxiv.org/abs/2103.02107
- Revisión crítica TSC / RL y MPC: https://arxiv.org/abs/2211.14426
- Branching Dueling Q-Network original (Tavakoli et al., 2018): https://arxiv.org/abs/1711.08946 (no leído; citado por MA2B-DDQN y RegionLight)
