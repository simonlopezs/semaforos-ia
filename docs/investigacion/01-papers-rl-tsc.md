# 01 - Papers de aprendizaje por refuerzo para control de semáforos (2019-2026)

Fecha de la investigación: 2026-12-09. Solo búsqueda y lectura web, sin gasto en APIs de pago.

Leyenda de confianza en cada ficha:
- **[Leído]**: se leyó el texto completo o casi completo (HTML/PDF) y las cifras salen de ahí.
- **[Parcial]**: solo se leyó el resumen (abstract) y/o fragmentos de buscador. Las cifras que no aparecen no se inventaron.
- **[No leído]**: se conoce por su resumen o por citas en otros papers; se dice explícitamente.

Aviso: las cifras de un paper no son comparables con las de otro (simuladores, redes, demandas y métricas distintas). Los "% de mejora" son los que reporta cada paper contra sus propios baselines.

## 1. Resumen ejecutivo (10 líneas)

1. Casi todo el estado del arte (IntelliLight, PressLight, FRAP, MPLight, CoLight, MA2C, Advanced-XLight, UniLight, X-Light, Unicorn, HiLight, CityLight) es **descentralizado con parámetros compartidos**: un agente por intersección que elige **la siguiente fase cada 10-15 s**. Nuestro diseño (central que mueve todos los verdes ±5 s cada ~3 min) es distinto en tres ejes a la vez: centralizado, ritmo lento y acción en deltas de duración.
2. **No encontré ningún paper con exactamente nuestra acción** (delta entero de verde por nodo, todos los nodos a la vez, pulso de minutos, objetivo de red). Los más cercanos: CycLight (ciclo + splits por ciclo, 25 nodos, PDQN, descentralizado), RegionLight/ABDQ (red "branching": una cabeza por intersección) y Corridor-DRL con acciones ramificadas (resumen leído, paper no).
3. El control **totalmente centralizado con acción conjunta** tiene mala fama: CoLight afirma que un agente central para todas las intersecciones "no aprende bien" por la maldición de la dimensionalidad. Con 44 nodos y 11 valores por verde el espacio conjunto es del orden de 11^44 a 11^88: hay que **factorizar la acción** (una cabeza por nodo con pesos compartidos), no una salida plana.
4. La receta que se repite en los resultados recientes (2024-2026): **codificador por nodo con parámetros compartidos + atención/GNN entre vecinos + PPO (o DQN) + recompensa local mezclada con la de vecinos o la global** (CityLight: 0,2 de vecinos; MA2C: descuento espacial; HiLight: meta-objetivo global).
5. **Max-pressure es un baseline duro**: en RESCO, LibSignal y CityLight los RL ganan por poco o pierden en varias redes reales/irregulares. Las mejoras típicas reportadas sobre el mejor baseline son de 2 % a 15 %, no de 50 %.
6. La **representación del estado pesa más que la sofisticación del algoritmo** (Advanced-XLight: presión eficiente + vehículos en marcha efectivos; "expression might be enough") y los **sintéticos predicen mal el rendimiento real** (RESCO).
7. **Algoritmo**: DQN/IDQN es el más estable y barato en muestras (RESCO, LibSignal); PPO/A2C converge lento e inestable en benchmarks, pero los papers de 2024-2026 que mejor escalan usan PPO/MAPPO con parameter sharing (X-Light, Unicorn, HiLight, CityLight). PPO es razonable para nuestro caso (acciones multi-cabeza), con más muestras.
8. **Generalización**: entrenar con varios escenarios a la vez mejora mucho (X-Light: Ingolstadt de 499 s a 278 s de tiempo de viaje al pasar de 1 a 7 escenarios co-entrenados). Respalda nuestra idea de aleatorizar todos los parámetros del mundo con currículo.
9. **LLM (LLMLight/LightGPT, Traffic-R1)**: eligen entre 4 fases cada 15-30 s por intersección, con latencias de 2,5-8,6 s por decisión; no encajan con acciones de delta continuas ni con optimizar toda la red, y los propios autores reconocen que no coordinan intersecciones. No recomendados como arquitectura base.
10. Despliegue real: "The Real Deal" (2022) concluye que ningún controlador RL se había desplegado; lo más cercano son Traffic-R1 (10 intersecciones, A/B de 6 semanas, autoinformado, planes aprobados por humanos) y Google Project Green Light (recomienda tiempos a ingenieros, 70-114 intersecciones, no es RL por refuerzo puro).

## 2. Tabla comparativa

| Enfoque | Año / venue | Acción | Algoritmo | Compartir info | Escala probada | Resultado clave (según el paper) | Lectura |
|---|---|---|---|---|---|---|---|
| IntelliLight | KDD 2018 | Cambiar/mantener fase | DQN | Ninguna (1 intersección) | 1 intersección | Pionero de DQN con imagen/ colas | No leído |
| FRAP | CIKM 2019 | Siguiente fase | DQN | Ninguna | 1 intersección + multi simple | "Phase competition", invariante a simetrías, converge más rápido | Parcial |
| PressLight | KDD 2019 | Siguiente fase | DQN | Presión como estado y recompensa | Arterias, red real | Supera a max-pressure y RL previos | Parcial |
| CoLight | CIKM 2019 | Siguiente fase | DQN + GAT | Atención sobre vecinos (sin índice fijo) | 196 nodos (Manhattan) | NY: 1459 s vs 1633 s max-pressure y 1950 s tiempo fijo | Leído |
| MA2C | IEEE T-ITS 2020 | Fase cada 5 s | A2C multiagente | Estados/políticas de vecinos + descuento espacial | Cuadrícula 5x5, Monaco 30 | Monaco: retraso por intersección 23,5 s vs 65,5 s greedy | Leído |
| MPLight | AAAI 2020 | Siguiente fase | DQN (base FRAP) + presión | Parámetros compartidos | Hasta 2510 semáforos (Manhattan) | Mejora 13 % sobre max-pressure (cuadrícula sintética) | Parcial |
| MetaLight | AAAI 2020 | Siguiente fase | Meta-RL (MAML) sobre FRAP | n/a | 4 datasets reales | Adapta rápido a escenarios nuevos | Parcial |
| AttendLight | NeurIPS 2020 | Fase (cualquier nº) | RL + 2 atenciones | n/a | Benchmarks sintéticos y reales | Un modelo universal por topología | Parcial |
| RESCO | NeurIPS 2021 (Datasets) | Fase (varias) | IDQN, IPPO, MPLight, FMA2C | Según algoritmo | 1 a 21+ intersecciones (Ingolstadt, Colonia) | IDQN el más robusto; IPPO/FMA2C inestables | Leído |
| HiLight (Xu) | AAAI 2021 | Fase | Jerárquico (sub-políticas) | Objetivo de vecindario ponderado | Redes reales (Shenzhen) | Supera RL previos | Parcial |
| DynSTGAT | CIKM 2021 | Fase | DQN + GAT + TCN | Atención espacio-temporal | Sintético y real | Mejor tiempo de viaje; v2 en arXiv retirada | Parcial |
| Advanced-XLight | ICML 2022 | Fase (15 s) | DQN | MPLight/CoLight con estado ATS | Hasta 192 nodos | NY: 970 s vs 1032 s Efficient-CoLight vs 1122 s Efficient-MP | Leído |
| UniLight / UniComm | IJCAI 2022 | Fase (10 s) | Double-dueling DQN | Predicción de llegadas a vecinos | 6-48 nodos | NY: 180,7 s vs 244,6 s CoLight | Leído |
| IG-RL | T-ITS 2022 | Fase | IQL + GCN inductivo | Grafo de carriles/vehículos | 3971 semáforos Manhattan | Generaliza sin reentrenar | Parcial (resumen) |
| GESA | T-ITS 2024 | Fase unificada | RL cross-escenario | Estructura unificada | Varias ciudades | Agente generalista co-entrenado | Parcial |
| X-Light | IJCAI 2024 | 1 de 8 fases, 15 s | PPO + Transformer-on-Transformer | Transformer sobre vecino + historial | 7-28 nodos; 7 escenarios | +7,9 % medio vs MetaGAT (zero-shot) | Leído |
| CycLight | arXiv 2024 | Ciclo (60-120 s) + splits | PDQN + atención | Estados/splits de vecinos | 25 nodos (SUMO) | -8,3 % espera vs BackPressure | Leído |
| LLMLight / LightGPT | NeurIPS-área 2023-24 | 1 de 4 fases, 30 s | LLM (CoT) + LoRA + refinamiento por ranking | Ninguna (solo la intersección) | 12-196 nodos | Empata o supera a Advanced-CoLight; más robusto en alta demanda | Leído |
| Unicorn | arXiv 2025 | Fase, 10-15 s | PPO + atención + VAE contrastivo | Acciones de vecinos en el crítico | 7-30 nodos, 8 redes | Mixto: gana en varias, pierde en otras | Leído (parcial) |
| HiLight (Zhu) | arXiv 2025 | 1 de 8 fases, 10 s | Meta-política + PPO por intersección | Meta-objetivo global + GAT | 2668 semáforos (SUMO) | -1,8 % a -6,8 % tiempo de viaje vs mejor baseline | Leído |
| CityLight | arXiv 2024 | Fase, 15 s | MAPPO, parámetros compartidos | Atención 1-salto + recompensa de vecinos | 196 a 13 952 nodos (MOSS) | +9 % a +14 % de throughput vs mejor baseline | Leído |
| Traffic-R1 | arXiv 2025 | 1 de 4 fases, 15 s | LLM 3B, GRPO | Mensajes asíncronos con vecinos | 4x4 CityFlow; 10 nodos reales | A/B: cola media -9,3 % | Leído |
| RegionLight / ABDQ | arXiv 2023 | Fase por intersección (rama) | Branching dueling Q | Regiones estrella | Redes reales | "Supera todos los baselines" (sin cifras leídas) | Parcial |
| SEMI-CTDE | arXiv 2025 | 4 fases x (corta/larga) | DDQN regional | Entrenamiento centralizado por región | No leído | Sin cifras leídas | Parcial |
| Benchmarks: LibSignal, SUMO-RL, LibCity | 2022-23 | n/a | n/a | n/a | n/a | Ver sección 4 | LibSignal leído; SUMO-RL y LibCity no leídos |

## 3. Fichas por enfoque

### 3.1 CoLight (Wei et al., CIKM 2019) [Leído]
- **Entrada**: por intersección, fase actual y vehículos por carril; los vecinos se integran con atención.
- **Codificador/compartición**: Graph Attention Network sobre vecinos por distancia geográfica, promediando influencias con pesos aprendidos (sin índice fijo de vecino, "index-free") y parámetros compartidos.
- **Acción**: siguiente fase. **Algoritmo**: DQN (valor por agente). **Recompensa**: menos suma de colas por carril.
- **Escala**: 196 intersecciones (Upper East Side, Manhattan) más Hangzhou 16 y Jinan 12.
- **Resultados (tiempo de viaje medio, s)**: Manhattan 1459 vs 1633 max-pressure vs 1950 tiempo fijo; Hangzhou 297 vs 422; Jinan 291 vs 361. La brecha frente a max-pressure crece de 8 % (sintético regular) a 20 % (datos reales dinámicos).
- **Dato útil**: el RL individual "no escala a 196 intersecciones". Los enfoques de acción conjunta (CGRL) dieron resultados muy malos (2187 s en NY).
- **Limitaciones**: simulador CityFlow, vecinos por distancia, costo de memoria (CityLight no pudo correrlo a escala ciudad).

### 3.2 MA2C (Chu et al., 2019/2020) [Leído]
- **Entrada**: espera acumulada del primer vehículo y "ola" de vehículos aproximándose por carril, más estados y políticas de vecinos.
- **Compartición**: comunicación limitada a vecinos, **factor de descuento espacial** que reduce el peso de la recompensa de agentes lejanos; "fingerprints" de políticas vecinas para estabilizar.
- **Acción**: fase cada 5 s (discute alternativas: cambio de fase, duración de fase, fase en sí). **Algoritmo**: A2C.
- **Escala**: cuadrícula sintética 5x5 y Monaco (30 intersecciones).
- **Resultados Monaco**: retraso por intersección 23,5 s vs 65,5 s greedy; colas 0,29 vs 0,51 veh. IA2C, IQL-LR e IQL-DNN peor que greedy. Los autores avisan: "se necesita cuidado antes de desplegar cualquier ATSC basado en datos".
- **Relevancia**: el descuento espacial es la herramienta estándar para atribuir una recompensa global a agentes locales.

### 3.3 MPLight, PressLight, FRAP, MetaLight, IntelliLight [Parcial / No leído]
- Solo se leyeron resúmenes y fragmentos de buscador; los detalles de IntelliLight no se verificaron en esta sesión.
- **FRAP** (arXiv 1905.04722): "competencia de fases": una fase de mayor demanda gana prioridad; invariante a simetría, converge más rápido.
- **PressLight** (KDD 2019): usa presión de max-pressure como estado y recompensa; supera a transporte clásico y RL previo en arterias.
- **MPLight** (AAAI 2020): FRAP + presión + parameter sharing; 2510 semáforos en Manhattan. En RESCO se observó que MPLight diverge en redes irregulares (ver 3.5).
- **MetaLight** (AAAI 2020): MAML sobre FRAP para adaptar a escenarios nuevos con pocas muestras.
- Todos eligen fase siguiente por intersección. Útil como origen de la idea "presión como señal de recompensa".

### 3.4 AttendLight (Oroojlooy et al., NeurIPS 2020) [Parcial]
- Dos atenciones (sobre carriles y sobre fases) para tener **un único modelo universal** que sirve para intersecciones con cualquier número de calles, carriles y fases. Solo se leyó el resumen. Relevante para entrada de tamaño variable; en nuestro caso (nodos casi todos de 2 etapas) es menos crítico.

### 3.5 RESCO (Ault y Sharon, NeurIPS 2021, Datasets and Benchmarks) [Leído]
- **Escenarios**: Ingolstadt (1, corredor de 7 y región de 21) y Colonia (1, corredor de 3, región de 8), más validaciones sintéticas (cuadrícula 4x4, avenidas 4x4).
- **Baselines**: tiempo fijo, max-pressure, greedy. **RL**: IDQN, IPPO, MPLight (y MPLight*), FMA2C.
- **Hallazgos**: IDQN el más robusto (en los últimos 10 episodios gana en todos menos "Colonia región"); IPPO inestable; FMA2C e IPPO necesitan ~1400 episodios vs ~100 de IDQN/MPLight. MPLight "diverge" en escenarios de intersecciones irregulares y distintas (parámetros compartidos entre tareas de control muy diferentes). Ampliar el estado con más sensores suele **empeorar** los métodos coordinados.
- **Conclusión de los autores**: los escenarios sintéticos se relacionan mal con los realistas; se deben vigilar la sensibilidad a hiperparámetros y la falta de convergencia en escenarios nuevos.
- **Limitaciones**: mejores episodios (no finales) en la tabla; sensores supuestos a 200 m.

### 3.6 LibSignal (Mei et al., Machine Learning 2023) [Leído]
- Biblioteca PyTorch con SUMO y CityFlow. Implementa FixedTime, SOTL, MaxPressure, IDQN, CoLight, PressLight, IPPO, MAPG, FRAP, MPLight. 9 datasets.
- **Hallazgos**: los métodos tipo Q-learning (IDQN, PressLight, FRAP, MPLight) son los más fiables; max-pressure es "consistentemente satisfactorio" y casi empata en cuadrículas (Grid 4x4: 142,9 vs 133,8 de IDQN en CityFlow); actor-crítico (IPPO, MAPG) converge lento (más de 10 veces las muestras).
- **Recomienda tiempo de viaje como métrica principal** (el retraso aproximado y el throughput discriminan poco).
- **Limitaciones**: 200 iteraciones de entrenamiento pueden perjudicar a los lentos; algunos métodos no entrenaron en Manhattan 7x28 con SUMO.

### 3.7 Advanced-XLight (Zhang et al., ICML 2022) [Leído]
- **Estado ATS**: por movimiento, presión eficiente (diferencia de colas aguas arriba/abajo) + vehículos en marcha efectivos (los que llegan en una duración de acción). Recompensa: -|presión| (MPLight) o -cola (CoLight).
- **Acción**: siguiente fase, mínimo 15 s. **Algoritmo**: DQN.
- **Resultados (tiempo de viaje, s)**: Nueva York (192 nodos) Advanced-CoLight 970 vs Efficient-CoLight 1032 vs Efficient-MP 1122 vs CoLight 1066 vs tiempo fijo 1507. Advanced-MPLight (1199) es peor que Efficient-MP en NY.
- **Limitaciones**: peso de demanda W1 hay que ajustarlo por duración de acción; CityFlow, 3 redes.

### 3.8 UniLight / UniComm (Jiang et al., IJCAI 2022) [Leído]
- **Qué se comunica**: no estados ocultos, sino la **predicción de cuántos vehículos llegarán a cada carril del vecino** en el siguiente intervalo.
- **Acción**: fase cada 10 s. **Algoritmo**: double-dueling DQN, γ=0,8.
- **Resultados (tiempo de viaje, s)**: NY 48 nodos 180,7 vs 244,6 CoLight; Hangzhou 323,0 vs 334,0; Jinan 325,5 vs 329,7 (CoLight). Superar a baselines es parcial y los datos son "mejor de 4 corridas".
- **Limitaciones**: supuestos de no desbordamiento de colas; predicción de un solo paso.

### 3.9 IG-RL (Devailly et al., T-ITS 2022) [Parcial]
- GCN inductivo sobre el grafo de la red, control descentralizado (IQL con un modelo compartido), generalización sin reentrenar y número de parámetros constante. Probado en Manhattan con 3971 semáforos. Solo se leyó el abstract y fragmentos; no se verificaron cifras.
- Aviso de los autores: las restricciones de tiempo mínimo (5 s por fase) se imponen ignorando acciones inválidas, y dejaron para trabajo futuro otros programas de ciclo.

### 3.10 X-Light (Jiang et al., IJCAI 2024) [Leído]
- **Entradas**: trayectorias (observación, acción, recompensa) del nodo y sus 4 vecinos más cercanos (cola, fase, ocupación, flujo, vehículos detenidos); módulo que unifica intersecciones a 4 ramas.
- **Codificador**: Transformer inferior (3 capas, 6 cabezas, d=114) con un token [decisión] que atiende a nodo y vecinos; Transformer superior sobre los últimos K=20 embeddings (contexto de escenario); predictor dinámico del siguiente embedding.
- **Acción**: 1 de 8 fases, 15 s. **Algoritmo**: PPO.
- **Resultados**: +7,91 % medio vs MetaGAT en transferencia zero-shot (hasta +16,3 %); 7 escenarios co-entrenados de 7 a 28 nodos; Ingolstadt 499 s -> 278 s al co-entrenar 7 escenarios. Entrenamiento ~37 h total; inferencia 0,023 s/paso en A800.
- **Limitaciones**: solo SUMO; varias desviaciones 0,00 (corridas únicas); control acíclico con fases fijas; inconsistencias entre texto y tablas.

### 3.11 HiLight (Zhu et al., 2025) y HiLight (Xu et al., AAAI 2021) [Leído / Parcial]
- **2025**: Meta-política (Transformer + LSTM sobre regiones, produce un sub-objetivo global de espera y cola) + sub-política PPO compartida por intersección con GAT de 4 vecinos. Entrenamiento adversarial: el meta-objetivo se acerca al resultado global real. Acción: 1 de 8 fases cada 10 s.
- **Escala**: Manhattan SUMO con 2668 semáforos en 60 regiones. Tiempo de viaje medio: 690,9 s (cambio de pico) vs 732,3 GESA; 913,8 vs 930,5 (clima adverso); 980,2 vs 1051,6 X-Light (feriado). Cuadrículas pequeñas: gana en 5 de 6 redes.
- **Limitaciones**: supone observabilidad global total; solo simulación.
- **2021 (AAAI)**: política de alto nivel elige entre sub-políticas de objetivos cortos y pondera el objetivo del vecindario. Solo abstract leído.
- **Relevancia**: el patrón "señal global que condiciona a los agentes locales" es lo más cercano a nuestro objetivo global (TTI).

### 3.12 DynSTGAT (Wu et al., CIKM 2021) [Parcial]
- Atención espacio-temporal de grafos + TCN (dilataciones 1, 2, 4, 8) sobre estados históricos. Aviso: la versión 2 en arXiv figura como retirada. No se leyeron cifras.

### 3.13 GESA (Jiang et al., T-ITS 2024) [Parcial]
- Mapea intersecciones distintas a una estructura unificada de estado/acción y co-entrena un agente generalista con varias ciudades. Solo abstract. Es baseline fuerte de X-Light, Unicorn y HiLight.

### 3.14 Unicorn (arXiv 2503.11488, 2025) [Leído, 100 000 de 116 000 caracteres]
- **Entrada**: 8 rasgos por movimiento, vector de fases, topología y fases de vecinos.
- **Codificador**: UTR (MLP + GRU + atención cruzada con fases) e ISR (VAE con pérdida contrastiva NT-Xent para distinguir intersecciones). Crítico con atención sobre acciones de vecinos.
- **Acción**: una fase por paso (10-15 s). **Algoritmo**: PPO compartido.
- **Escala**: 8 redes SUMO de 7 a 30 intersecciones.
- **Resultados**: Grid 5x5 retraso por intersección 11,7 s vs 22,2 s HeteroLight; Monaco peor que tiempo fijo en retraso por intersección (112,5 s vs 66,4 s). Mezclado: gana en varias métricas, pierde en otras.
- **Limitaciones**: solo SUMO; 10 episodios con semillas fijas; código "después de aceptación".

### 3.15 CityLight (arXiv 2406.02126, 2024) [Leído]
- **Parámetros compartidos totales con MAPPO**; fases reindexadas por semántica; codificador de relaciones, módulo de impacto por conectividad, fusión por atención de dos grupos de vecinos.
- **Recompensa**: cola propia + 0,2 x media de la cola de vecinos a 1 salto (α elegido por búsqueda entre 0,1, 0,2 y 0,3).
- **Acción**: fase cada 15 s. Simulador MOSS.
- **Escala**: 196 hasta 13 952 intersecciones (Beijing). Throughput +9 % a +14 % sobre el mejor baseline; frente a max-pressure "ajustado" +10 % a +30 %. Entrenamiento 9-14 h.
- **Limitaciones**: FRAP, CoLight y Advanced-CoLight no corrieron por memoria a esa escala; una hora de pico, 3 semillas; cifras inconsistentes entre texto y tablas.
- **Relevancia**: la receta MAPPO + parameter sharing + recompensa mezclada local/vecinos funciona a escala ciudad.

### 3.16 CycLight (arXiv 2401.08121, 2024) [Leído]
- **Lo más parecido a nuestra acción**. Por ciclo, cada agente elige **largo de ciclo (discreto, 60 a 120 s en pasos de 12 s) y splits (continuos)**; verde efectivo = (ciclo - verdes mínimos - amarillos) x fracción + verde mínimo (mín. 12 s).
- **Algoritmo**: PDQN (acción híbrida) con atención de 4 cabezas sobre vecinos. Multiagente descentralizado (los autores dicen que un único agente para toda la red es inviable).
- **Escala**: 25 intersecciones, SUMO, demanda sintética variable.
- **Resultados**: espera media 205,2 s/veh vs 223,8 BackPressure (-8,3 %), 271,7 Adaptive Webster, 256,9 MAADDPG.
- **Limitaciones**: solo una cuadrícula sintética; sin pruebas en campo; ganancia modesta sobre BackPressure.

### 3.17 Modelos basados en LLM: LLMLight / LightGPT y Traffic-R1 [Leído]
- **LLMLight** (Lai et al., arXiv 2312.16044 v5, dic 2024): el estado (colas y vehículos por segmento de carril) se verbaliza; el LLM razona con CoT y elige 1 de 4 fases (30 s verde + 3 amarillo + 2 todo-rojo). LightGPT: Llama con LoRA entrenado por imitación de GPT-4 (trayectorias filtradas por crítico) y refinamiento con pérdida de ranking guiada por crítico (PPO "tuvo problemas de convergencia").
  - Resultados: Jinan 1 ATT 274,0 s vs 274,7 Advanced-CoLight vs 275,3 GPT-4; Hangzhou 1 Advanced-CoLight mejor (304,5 vs 310,8); en Nueva York el mejor RL tiene esperas 57,8 % y 49,8 % mayores; con tráfico 4x y en el ciclo de 24 h los RL caen por debajo de max-pressure y LLMLight se mantiene.
  - Costo: 8,6 s (GPT-4), 3,5 s (Llama2-13B) y 2,5 s (Llama3-8B) por lote tamaño 1; ~44,9 mil USD/año por 100 semáforos con LightGPT-13B vs ~1,68 millones con GPT-4 (estimación del paper).
  - **Limitaciones**: solo usa rasgos de la intersección propia, sin coordinación multiagente; sin imágenes, peatones ni ciclistas.
- **Traffic-R1** (arXiv 2508.02344, 2025): Qwen2.5-3B, SFT con 3000 muestras de 11 expertos más GRPO, y RL en línea en CityFlow 4x4; mensajes asíncronos entre vecinos. Elige 1 de 4 fases, 15 s. Zero-shot: Jinan1 ATT 270,3 s vs 274,3 max-pressure vs 279,1 DeepSeek-R1; Hangzhou2 324,1 vs 349,5. Contra RL entrenados (Advanced-CoLight) no gana en ATT en Jinan 1-2. **Despliegue**: 10 intersecciones en una ciudad china, A/B de 6 semanas en horas punta: cola media 34,5 -> 31,3 (-9,3 %); los planes se generan sin conexión y requieren aprobación de expertos (autoinformado). Inconsistencias internas entre abstract y cuerpo.
- **Otros 2026 vistos solo por título (no leídos)**: ReasonLight (arXiv 2605.29425) y LATS (arXiv 2603.24361).

### 3.18 Control regional/centralizado parcial [Parcial]
- **RegionLight** (Gu et al., arXiv 2303.11899): regiones en estrella; **Adaptive Branching Dueling Q-Network (ABDQ)**, que descompone la acción conjunta regional en una rama por intersección. Es la forma estándar de evitar la explosión combinatoria. Solo abstract.
- **SEMI-CTDE** (arXiv 2512.04653): entrenamiento centralizado por región con DDQN, ejecución independiente; acción = 4 fases x verde corto/largo (8 acciones). Cifras no leídas.
- **Corridor branching DRL** (arXiv 2602.02959): acciones locales (reparto de verde entre las dos fases siguientes) + una acción global (duración total). Solo el resumen del buscador.
- **Jerárquico modelo+RL** (arXiv 2508.20102): coordina con modelo y deja al RL elegir fases con máscara de acciones; indica que el RL puro suele ser subóptimo en red congestionada.

### 3.19 Surveys y revisión de despliegue
- **"The Real Deal"** (Zhang et al., arXiv 2206.11996): "los controladores basados en RL nunca se han desplegado"; cuatro obstáculos: incertidumbre de detección, fiabilidad de comunicaciones, cumplimiento e interpretabilidad, usuarios heterogéneos. Recomienda pensamiento sistémico. [Solo abstract]
- **Michailidis et al., Infrastructures 2025**: revisión 2015-2025 de RL para TSC (valor, política y actor-crítico). [Solo resumen de buscador]
- **Wei et al., "A Survey on Traffic Signal Control Methods"** (arXiv 1904.08117, 2019). [No leído]
- No hallé una survey en arXiv 2024-2025 específica de deep RL para TSC; las recientes son de revista/congreso.

## 4. Benchmarks y herramientas
- **RESCO** (SUMO + Gym; Ingolstadt y Colonia reales): útil para validar frente a escenarios realistas e irregulares. Leído.
- **LibSignal** (SUMO y CityFlow, 10 modelos, 9 datasets): reproducibilidad, calibración entre simuladores. Leído.
- **CityFlow**: simulador usado por CoLight, MPLight, Advanced-XLight, LLMLight. **SUMO**: RESCO, MA2C, X-Light, Unicorn, HiLight. **MOSS**: CityLight (escala de decenas de miles de nodos). LibSignal indica que CityFlow y SUMO+libsumo son ~10 veces más rápidos que SUMO+TraCI.
- **SUMO-RL y LibCity**: no se leyeron en esta sesión; se mencionan solo por pedido.

## 5. Qué encaja con nuestro diseño y qué no

Nuestro diseño: central única, pulso de ~3 min, acción = delta entero -5..+5 s por verde en todos los nodos a la vez (44 nodos, casi todos de 2 etapas), verdes entre 5 y 60 s, objetivo = demora total de la red (Travel Time Index), simulador Rust a ~200x.

### Encaja / se puede reutilizar
- **Parameter sharing + codificador por nodo + atención/GNN sobre vecinos**: CoLight, CityLight, X-Light, HiLight. Es la forma probada de evitar la explosión del espacio conjunto aunque el control sea central: una red que procesa los 44 nodos y emite **una cabeza por nodo** (11 logits para -5..+5 por verde). Análogo a las ramas de ABDQ.
- **Recompensa global con atribución local**: descuento espacial (MA2C), 0,2 x vecinos (CityLight), meta-objetivo global (HiLight 2025). Útil si el aprendizaje con solo la recompensa global (TTI) resulta demasiado ruidoso.
- **PPO/MAPPO** (X-Light, Unicorn, HiLight, CityLight): maneja bien acción multicabeza; con crítico centralizado sobre toda la red (ya que somos centralizados, es CTDE natural).
- **Estado por movimiento con presión y vehículos efectivos** (Advanced-XLight, PressLight): candidato de estado por nodo; evidencia de que importa más que la complejidad del modelo.
- **Co-entrenar con muchos escenarios** (X-Light) y los resultados de generalización de GESA/IG-RL: respaldan nuestra aleatorización de todos los parámetros del mundo.
- **CycLight**: único antecedente de acción en términos de duración/splits por ciclo en una red; confirma que un verde mínimo, un rango discreto y un reparto son viables.
- **Max-pressure y tiempo fijo como baselines obligatorios**, más un baseline de "Webster adaptativo" (CycLight). Reportar tiempo de viaje (LibSignal).
- **Escala del simulador**: los papers entrenan en horas (X-Light ~37 h; CityLight 9-14 h); 200x tiempo real con pulso de 3 min deja ~20 decisiones por hora simulada, lo que da mucha más densidad de episodios que decisiones cada 10-15 s.

### No encaja / hay que adaptar
- **Acción = siguiente fase cada 10-30 s**: es el 95 % de la literatura. Sus resultados no se transfieren directos a un control lento, con ciclo ya definido, que solo ajusta duraciones. Las ganancias reportadas sobre max-pressure (que reacciona a nivel de segundos) no son comparables con las de un ajuste de verdes por pulso de minutos; es más parecido a SCOOT/Webster/optimización de planes (y Project Green Light, no RL).
- **Descentralizado como principio**: los papers evitan lo centralizado por escalabilidad y comunicaciones; nosotros lo elegimos con 44 nodos (cabe en memoria y en un solo crítico). La advertencia de CoLight sobre agentes centrales se refiere a una salida conjunta plana, no a una cabeza por nodo con pesos compartidos.
- **LLM (LLMLight, Traffic-R1)**: cuatro fases por intersección, texto, 2,5-8,6 s por decisión, sin coordinación (LLMLight) o con coordinación pobre; no soportan deltas numéricos de 11 valores ni optimizan una métrica de red. No recomendados salvo como curiosidad o explicación.
- **Redes con intersecciones heterogéneas** (UTR/ISR de Unicorn, GESA, AttendLight): resuelven un problema que nosotros tenemos reducido (casi todo 2 etapas); basta un embedding por nodo y una máscara para los pocos nodos con otra estructura.
- **Recompensas por cola/presión local**: la literatura optimiza colas o presión; nuestro objetivo (TTI de red) es de largo plazo y global, similar a lo que hacen X-Light (suma ponderada con demora y tiempo de espera) y HiLight (global). Habrá que decidir si se entrena directo con TTI o con proxy más sombreado de recompensa.
- **Pulso lento y horizonte largo**: pocas decisiones por episodio (20/hora; 480/día). El estado debe incluir historia o tendencia (X-Light usa K=20; DynSTGAT usa TCN; Unicorn usa GRU).

### Lagunas (no encontré evidencia)
- Ningún paper evaluado reporta RL con acción en delta de duración sobre todos los verdes de la red con objetivo de TTI. No hay referencia de cuánto debería mejorar sobre un buen plan fijo/Webster/max-pressure en ese régimen.
- Casi todo es solo simulación; los resultados reales (Traffic-R1, Green Light) son autoinformados y con humano en el lazo.

## 6. Recomendaciones para la decisión de arquitectura (insumo, no decisión)
1. Candidata natural: **codificador por nodo (MLP/GRU para estado y tendencia) + capa de atención/GNN sobre vecinos del grafo vial + cabezas por nodo (11 logits)**, entrenada con **PPO con crítico centralizado** (CTDE aunque el actor sea una sola red). Es la combinación de CityLight, X-Light y HiLight, adaptada a deltas.
2. Alternativa más simple para el primer prototipo: **IDQN/DQN con cabezas por nodo** (RESCO y LibSignal lo encuentran más estable y barato en muestras); pierde en cooperación explícita pero sirve de línea base RL.
3. Empezar con baselines **no RL** (tiempo fijo, Webster, max-pressure adaptado a duraciones, hill-climbing por deltas) y medir cuánto queda por ganar antes de afinar la red.
4. Reproducir como validación un caso de RESCO o LibSignal (aunque sea con otro simulador) para comprobar que nuestro pipeline de RL no tiene sesgos; sintético solo no basta.

## 7. Fuentes (URL)

Papers y benchmarks leídos:
- CoLight: https://arxiv.org/abs/1905.05717
- MA2C: https://arxiv.org/abs/1903.04527
- RESCO: https://people.engr.tamu.edu/guni/papers/NeurIPS-signals.pdf y https://github.com/UnivOfAlabama-BittleResearchGroup/RESCO
- LibSignal: https://arxiv.org/abs/2211.10649 y https://ar5iv.labs.arxiv.org/html/2211.10649
- Advanced-XLight: https://arxiv.org/abs/2112.10107 y https://github.com/LiangZhang1996/Advanced_XLight
- UniLight / UniComm: https://arxiv.org/abs/2204.12190
- IG-RL: https://arxiv.org/abs/2003.05738 (leído parcialmente)
- X-Light: https://arxiv.org/abs/2404.12090 y https://www.ijcai.org/proceedings/2024/11
- Unicorn: https://arxiv.org/abs/2503.11488
- HiLight 2025: https://arxiv.org/abs/2506.14391
- CityLight: https://arxiv.org/abs/2406.02126
- CycLight: https://arxiv.org/abs/2401.08121
- LLMLight / LightGPT: https://arxiv.org/abs/2312.16044 (código: https://github.com/usail-hkust/LLMTSCS)
- Traffic-R1: https://arxiv.org/abs/2508.02344
- The Real Deal: https://arxiv.org/abs/2206.11996 (solo abstract)

Solo abstract o fragmentos de buscador:
- FRAP: https://arxiv.org/abs/1905.04722
- PressLight: https://jhc.sjtu.edu.cn/~gjzheng/paper/kdd2019_presslight/kdd2019_presslight_paper.pdf
- MPLight (Toward a Thousand Lights): https://ojs.aaai.org/index.php/AAAI/article/view/5744
- MetaLight: https://ojs.aaai.org/index.php/AAAI/article/view/5467
- AttendLight: https://arxiv.org/abs/2010.05772
- HiLight (Xu et al., AAAI 2021): https://ojs.aaai.org/index.php/AAAI/article/view/16147
- DynSTGAT: https://arxiv.org/abs/2109.05491
- GESA: https://bonaldli.github.io/publication/gesa-tits24
- RegionLight / ABDQ: https://arxiv.org/abs/2303.11899
- SEMI-CTDE: https://arxiv.org/abs/2512.04653
- Corridor branching DRL: https://arxiv.org/pdf/2602.02959
- Jerárquico modelo+RL: https://arxiv.org/html/2508.20102v1
- Surveys: https://www.mdpi.com/2412-3811/10/5/114 (Michailidis 2025), https://arxiv.org/abs/1904.08117 (Wei 2019)
- Project Green Light: https://sites.research.google/greenlight/ y https://www.scientificamerican.com/article/googles-project-green-light-uses-ai-to-take-on-city-traffic/

No leídos (solo vistos por título): IntelliLight (KDD 2018), SUMO-RL, LibCity, ReasonLight https://arxiv.org/abs/2605.29425, LATS https://arxiv.org/html/2603.24361v1, UniTSA https://arxiv.org/abs/2312.05090, PDLight https://arxiv.org/abs/2009.13711.
