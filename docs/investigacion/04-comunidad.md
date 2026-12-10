# 04 - Comunidad y practicantes: qué dicen quienes han intentado RL para semáforos

Investigación del 09-dic-2026. Solo búsqueda y lectura web; no se usó ninguna API de pago.

## 0. Límites de esta investigación (leer primero)

- **Reddit no es accesible** para este agente (el buscador y el fetch lo bloquean). No hay citas de r/MachineLearning, r/reinforcementlearning, r/traffic, etc. No se inventó ninguna.
- **LinkedIn, X y Facebook** no se pudieron leer y los buscadores no devolvieron publicaciones de ingenieros de tránsito. Lo más cercano a «voz de ingenieros» son el blog de Miovision (proveedor de tránsito), notas de prensa (Scientific American, Planning Magazine) y las conclusiones de reseñas académicas.
- **Hacker News**: solo apareció un hilo relevante (tráfico en autopistas, no semáforos) más hilos viejos sin RL.
- Lo que sí hay en cantidad: issues de GitHub, papers de benchmark/reseña (que funcionan como «testimonio de practicantes») y repos. El peso de este documento está ahí. Los datos de estrellas y fechas vienen de la API pública de GitHub consultada hoy.
- Varios resúmenes web los hizo un modelo pequeño sobre el texto de la página. Las citas textuales se limitan a fragmentos que aparecieron tal cual en los resultados o en el texto extraído de los PDF.

## 1. Resumen ejecutivo

1. **Nadie en la comunidad dice que RL gane fácil a max-pressure bien implementado.** El benchmark RESCO (NeurIPS 2021) reporta mejoras de ~11-13 % de MPLight sobre max-pressure en la grilla sintética 4x4, pero en escenarios reales (Ingolstadt, Colonia) varios algoritmos «estado del arte» fallan, divergen o son superados por un simple DQN independiente por intersección (IDQN).
2. **Las redes «coordinadas» (MPLight, FMA2C) son más frágiles que las descentralizadas** en redes irregulares. RESCO: «decentralized control algorithms are more robust compared to coordinated control algorithms when considering realistic traffic scenarios» (parafraseo fiel de sus conclusiones). Con parameter sharing entre intersecciones muy distintas vieron divergencia.
3. **El problema de fondo es sim-to-real y fidelidad del simulador**, no la arquitectura. Un capstone de Berkeley (2026) lo resume: «simulation fidelity proved to be just as important as the learning algorithm itself». Sim2Signal (2026) mide que la transferencia directa degrada en los cuatro tipos de brecha (observación, acción, transición, recompensa) y que **randomizar dominio no es lo que mejor funciona**: funcionan mejor los métodos que *estiman* qué cambió la brecha.
4. **Los ingenieros de tránsito piden explicabilidad, datos confiables y que RL ajuste parámetros que ellos ya entienden** (ciclo, repartos, offsets), no que reemplace la lógica. Tu diseño (±5 s por verde cada ~3 min) cae justo en esa familia, que es la que mejor encaja con lo que se ha podido desplegar (Project Green Light de Google entrega recomendaciones y los ingenieros deciden).
5. **La evaluación suele ser deficiente**: corridas únicas, baselines propios y mal documentados, sin pruebas estadísticas. Los autores de sumoITScontrol (2026) recomiendan reporte consciente de la varianza y pruebas de hipótesis.
6. **Entrenamiento masivo en tu simulador propio es una ventaja**: lo que más duele a los practicantes de SUMO/CityFlow es el costo de simular. RESCO anota que PPO/A2C necesitan ~1.400 episodios frente a ~100 de DQN/MPLight; con un simulador rápido eso deja de ser un problema.

## 2. Temas recurrentes

### 2.1 Max-pressure como vara difícil de superar

- RESCO incluye Fixed Time, Greedy y Max Pressure como baselines y compara IDQN, IPPO, MPLight, FMA2C. Sus conclusiones: «Synthetic scenarios, even if made to be challenging coordination tasks, relate poorly to more realistic scenarios from the perspective of gauging the performance of reinforcement learning algorithms.» y «Deep RL methods should give increased attention to hyper-parameter sensitivity as failing to do so may result in unstable or poor performance when deployed to previously unseen scenarios.» (Ault y Sharon, NeurIPS 2021, https://people.engr.tamu.edu/guni/papers/NeurIPS-signals.pdf)
- IPPO «demonstrates significant instability»: no converge en «Ingolstadt Region» ni «Cologne Corridor» y converge a soluciones mucho peores en «Cologne Single Signal» (mismo paper). Mirando solo los últimos 10 episodios, IDQN gana en casi todos.
- La reseña de Wang, Abdulhai y Sanner (U. Toronto) nota que max-pressure se parece a otras heurísticas usadas como baseline, que max-queue falla en saturación y que max-pressure lo hace mejor ahí. Pide análisis entre dominios (RL vs MPC) porque falta comparación cruzada. https://arxiv.org/pdf/2211.14426
- Un paper de corredores (2026) entrena RL centralizado, descentralizado y con parameter sharing y los compara contra MaxPressure usando «regiones de capacidad»; reporta preliminarmente que el controlador con parameter sharing se extiende a una red más grande que la de entrenamiento y que podrían emerger ondas verdes. https://arxiv.org/abs/2604.02025 (no se leyó el paper completo, solo el resumen).

### 2.2 Recompensa y estado: lo simple suele ganar

- «Diagnosing Reinforcement Learning for Traffic Signal Control» (Zheng et al.) critica que la recompensa típica es «an ad-hoc weighted linear combination of several traffic measures» sin garantía de minimizar el tiempo de viaje, y que nadie ha discutido si los estados complejos (imágenes) son necesarios. Proponen LIT con estado y recompensa muy simples basados en teoría de tránsito. https://arxiv.org/abs/1905.04716
- Un paper de la SUMO User Conference 2023 sobre diseño de recompensa advierte que la desalineación puede aumentar el reward hacking y que el tiempo de viaje es poco efectivo como recompensa directa en la práctica. Listado en https://doaj.org/article/1c22aa0928a646039c604196ed88df41 (el resumen vino del buscador; conviene leer el paper).
- En sumo-rl la recompensa por defecto es la diferencia de tiempo de espera acumulado entre dos pasos (según lo que reportó el buscador sobre un paper que la describe). Tu objetivo (demora total de la red) es compatible con ese enfoque, pero ver trampas en la sección 3.

### 2.3 Sim-to-real y robustez

- Sim2Signal (Rafi et al., ASU, 2026): «direct transfer consistently degrades performance across all four gap sources, but the severity of the degradation does not predict the effectiveness of mitigation» y «the most effective methods generally estimate what the gap changes, rather than make the policy insensitive through domain randomization or invariant representations». 18 métodos, 2 controladores base, 33 configuraciones de brecha, 10 redes calibradas. Código: https://github.com/DaRL-LibSignal/Sim2Signal (paper https://arxiv.org/pdf/2609.01676).
  - Matiz para tu proyecto: tu plan de randomizar todos los parámetros del mundo juntos con rangos amplios no está contradicho (es lo habitual), pero este benchmark sugiere **no confiar solo en eso**: conviene que la política reciba entradas que permitan inferir el régimen (p. ej. demanda reciente, error entre lo predicho y lo observado).
- Kwesiga et al. (2026): un modelo entrenado con **un solo patrón origen-destino** «generalizes well to similar unseen demand patterns but degrades under substantially different demand conditions»; entrenado con muchos patrones supera a control actuado optimizado incluso con demanda muy distinta. Usó entrenamiento distribuido asíncrono. https://arxiv.org/abs/2603.15283
- Reseña «The Real Deal» (Chen, Fang, Sadeh, CMU, 2022): «to our knowledge, RL-based TSC algorithms have never been deployed» (afirmación de 2022) y propone una visión de sistemas que incluya incertidumbre en detectores, brecha sim-real y usuarios heterogéneos. https://arxiv.org/pdf/2206.11996
- Müller y Sabatelli comparan domain randomization con meta-RL para cerrar la brecha (citado en resultados de búsqueda; no se leyó). https://arxiv.org/pdf/2307.11357v1.pdf

### 2.4 Lo que piden los ingenieros y lo que se ha desplegado

- Miovision (proveedor del sector), citando una encuesta AASHTO a DOTs estatales, lista cuatro frenos: calidad de datos («What they lack is data they trust»), defendibilidad de la recomendación (los ingenieros responden personalmente por los cambios), falta de personal y seguridad informática. https://miovision.com/blog/barriers-to-ai-adoption/
- Google Project Green Light: construye un modelo de cada intersección y **recomienda** cambios de tiempos que los ingenieros deciden aplicar; cifras de Google: hasta 30 % menos paradas y 10 % menos emisiones, con críticos que notan que son promedios de ~70 intersecciones (la mayoría sin control adaptativo previo), lo que dificulta comparar. https://www.scientificamerican.com/article/googles-project-green-light-uses-ai-to-take-on-city-traffic/ y https://blog.google/company-news/outreach-and-initiatives/sustainability/google-ai-reduce-greenhouse-emissions-project-greenlight/
- «GuideLight» (2024) enumera tres brechas de practicidad: en campo «only flow can be reliably collected»; los controladores reales siguen ciclos fijos y no admiten fases acíclicas; y la relación ciclo-flujo debe ser predecible (el tiempo de ciclo no baja cuando sube el flujo). Propone imitar soluciones industriales (clonación de comportamiento) y curriculum. https://arxiv.org/abs/2407.10811
- Un artículo de OMRON propone que la salida de RL sean ciclo, repartos y offsets, los parámetros que los ingenieros ya fijan. https://www.omron.com/global/en/technology/omrontechnics/vol58/002.html (visto solo en resultados de búsqueda). Un estudio de offsets con RL (Diaz et al.) redujo demora 13,2 % en la punta de la mañana y solo 2,4 % al mediodía frente a offsets desplegados, solo en simulación. https://ar5iv.labs.arxiv.org/html/2008.02691
- Una sola voz de HN (coautor de un paper de suavizado de tráfico, usuario evinitsky): «In principle, I think a classical controller would have been fine here»; el argumento a favor de RL es de flujo de trabajo: «It trades compute for control engineer time.» Es un hilo de autopistas, no semáforos. https://news.ycombinator.com/item?id=43555994

### 2.5 Reproducibilidad y evaluación

- sumoITScontrol (Riehl, Kouvelas, Makridis, abril 2026): muchos estudios usan corridas únicas y baselines propios; la variabilidad estocástica afecta sustancialmente las métricas; recomiendan reporte consciente de varianza y pruebas de hipótesis. https://arxiv.org/abs/2604.23240
- El benchmark LibSignal observa que datasets, simuladores e incluso métricas cambian el rendimiento del mismo algoritmo, y que RL es sensible a hiperparámetros. https://arxiv.org/pdf/2211.10649v2
- Un estudio de corredores (2026) sostiene que solo debe compararse bajo demandas donde todos los controladores son estables (citado vía buscador, https://arxiv.org/html/2604.02025v1).

### 2.6 Tropiezos de herramientas (issues de GitHub)

- sumo-rl tiene 183 issues; los temas recurrentes son diseño de estado/recompensa (#203, #216), errores al correr ejemplos (PPO 4x4: #205, #218), puertos TraCI ocupados (#198), multiagente (#206, #223) y action space dudoso (#236). Ninguno reporta explícitamente «el agente no aprende». https://github.com/LucasAlegre/sumo-rl/issues
- Issue #199: varios escenarios RESCO «no tenían autos» porque el entorno arrancaba en t=0 pero los vehículos entran más tarde, y faltaba la carpeta `nets` en el paquete pip; se arregló en v1.4.5 (mayo 2024). Lección: **verificar siempre que la demanda realmente se inserta** antes de entrenar. https://github.com/LucasAlegre/sumo-rl/issues/199

## 3. Trampas comunes y recomendaciones prácticas

Cada punto indica si viene de una fuente o es inferencia mía.

| Trampa | Qué hacer | Origen |
|---|---|---|
| Baseline débil (tiempos fijos mal calculados) | Comparar contra: tiempos fijos óptimos (Webster o ajustados por búsqueda), max-pressure, y actuado. Reportar contra el mejor. | RESCO, sumoITScontrol |
| Una sola corrida / una semilla | Varias semillas de entrenamiento **y** de simulación; intervalos y prueba estadística. | sumoITScontrol |
| Resultados en red sintética que no se trasladan | Validar en redes irregulares y con demanda calibrada desde temprano; la red de 44 nodos de La Serena ya lo es. | RESCO conclusiones |
| Divergencia con parameter sharing en nodos heterogéneos | Si se comparten pesos, darle al modelo identificador/características de topología del nodo (tipo de intersección, nº de fases); probar también un modelo por clase de nodo. | RESCO (observado, causa «sospechada» por los autores) |
| Generalizar a una sola demanda | Entrenar con muchos patrones O-D y niveles de demanda, incluyendo saturación y días atípicos. | Kwesiga 2026 |
| Reward hacking | Medir todo con métricas **independientes de la recompensa** (demora total, viajes completados, tiempo máximo de espera, cola máxima). Penalizar o vigilar vehículos atascados/eliminados. | SUMO UC 2023 advierte del riesgo; el detalle de teletransporte/gridlock es **inferencia mía**: en simuladores con vehículos que se eliminan o teletransportan al atascarse, una recompensa de espera solo sobre los vehículos presentes puede premiar el atasco. Verificar cómo trata el simulador propio los autos bloqueados. |
| Recompensa como suma ad hoc de términos | Usar el objetivo real (demora total de la red) o una diferencia de potencial coherente con él; evitar combinaciones lineales sin justificar. | Zheng et al. (LIT) |
| Estado demasiado complejo | Empezar con colas/ocupación por aproximación, fase actual y tiempo transcurrido; añadir complejidad solo si mejora. | Zheng et al. |
| Brecha sim-real | Randomizar, pero además dar a la política señales para inferir el régimen y probar degradación con ruido de sensores, fallas de detectores y acciones que no se ejecutan exactamente. | Sim2Signal |
| Acción irrealizable en campo | Acotar la acción a lo que el controlador real admite (cambios de verde enteros acotados, ciclo respetado, mínimos de verde). Tu ±5 s/verde ya va en esa línea. | GuideLight, OMRON |
| Falta de explicabilidad | Registrar cada cambio propuesto con la razón (qué colas/demoras lo motivaron) y permitir límites duros y reversión a plan base. | Miovision |
| Fidelidad del simulador | Calibrar el simulador propio contra datos reales (aforos, tiempos de viaje) antes de culpar a la red neuronal. | Berkeley capstone |
| Escalar «con redes más grandes» | Invertir en arquitectura de software (observaciones, recompensas y configuraciones intercambiables). | Berkeley capstone: «scalability required software engineering rather than simply larger neural networks» |

### Trucos de entrenamiento (evidencia limitada)

- **Paralelismo**: Kwesiga usó entrenamiento distribuido asíncrono sobre simulación microscópica; LemgoRL usó un framework RL distribuido en un clúster CPU. Con simulador propio rápido, correr muchos entornos en paralelo es la vía natural. https://arxiv.org/pdf/2103.16223
- **Curriculum**: GuideLight combina clonación de comportamiento con curriculum (de condiciones fáciles a difíciles) para cumplir exigencias industriales; un estudio 3D de ciudad lo intentó aumentando el número de vehículos. Es coherente con tu plan de curriculum por rangos de randomización.
- **Normalización y paralelismo detallado**: **no encontré fuentes** específicas de tránsito sobre normalización de observaciones/recompensas ni sobre tamaño de lote de entornos. Aplican las prácticas generales de PPO (normalizar observaciones y retornos), pero eso es conocimiento general, no hallazgo de esta búsqueda.
- **PPO**: varios trabajos de corredores lo eligen por su estabilidad (clipped objective), aunque RESCO mostró IPPO inestable y poco eficiente en muestras en sus escenarios. Con un simulador rápido la eficiencia de muestras pesa menos.

## 4. Repos útiles y su estado

Estrellas y último push, API de GitHub, 09-dic-2026.

| Repo | Estrellas | Último push | Nota |
|---|---|---|---|
| https://github.com/LucasAlegre/sumo-rl | 1.106 | 2026-03-08 | Entorno Gym/PettingZoo sobre SUMO; el más usado; mantenedor responde issues. Incluye redes RESCO. |
| https://github.com/eclipse-sumo/sumo | 4.318 | 2026-12-09 | El simulador SUMO; muy activo. |
| https://github.com/cityflow-project/CityFlow | 1.037 | 2025-08-19 | Simulador rápido multiagente (referencia para el «simulador propio rápido»). |
| https://github.com/DaRL-LibSignal/LibSignal | 205 | 2025-09-19 | Biblioteca unificada SUMO/CityFlow con baselines clásicos y RL (Hua Wei et al.). |
| https://github.com/DaRL-LibSignal/Sim2Signal | 4 | 2026-10-25 | Benchmark sim-to-real; muy reciente, poca comunidad. |
| https://github.com/Pi-Star-Lab/RESCO | 192 | 2025-12-11 | RESCO oficial (el repo de UnivOfAlabama-BittleResearchGroup que aparece en buscadores tiene 0 estrellas y último push 2022; usar el de Pi-Star-Lab). |
| https://github.com/Pi-Star-Lab/epymarl_resco | 9 | 2023-05-08 | RESCO con EPyMARL; sin mantenimiento reciente. |
| https://github.com/tsinghua-fib-lab/moss | 59 | 2025-08-26 | Simulador microscópico acelerado por GPU con benchmark de optimización de tránsito; referencia para velocidad. |
| https://github.com/AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control | 509 | 2026-05-24 | DQN sobre una intersección; didáctico, no investigación seria. |
| https://github.com/cts198859/deeprl_signal_control | 424 | 2022-05-31 | MA2C de Chu et al.; sin mantenimiento. |
| https://github.com/flow-project/flow | 1.191 | 2024-07-27 | Marco de tráfico + RL; sin mantenimiento activo. |
| https://github.com/Traffic-Alpha/iLLM-TSC | 82 | 2026-09-07 | Integra RL con LLM; interés secundario. |
| sumoITScontrol (Riehl et al.) | no consultado | abril 2026 | Controladores clásicos (Max Pressure, SCOOT/SCATS-inspirados) para SUMO; enlace en el paper https://arxiv.org/abs/2604.23240 |
| LemgoRL (RL-INA) | no consultado | — | Simulación realista de Lemgo con unidad lógica de seguridad; ver https://arxiv.org/abs/2103.16223 |

Observación: la mayoría de los repos de RL para semáforos con muchas estrellas son de 2019-2022 y están estancados. Los activos son SUMO, sumo-rl y, de forma más moderada, LibSignal/RESCO.

## 5. Implicaciones para este proyecto

1. **Baseline obligatorio**: implementar max-pressure y un plan fijo optimizado en el simulador propio antes de entrenar. Si la red neuronal no supera a ambos por un margen estadísticamente claro, no hay resultado.
2. **Acción ±5 s por verde cada ~3 min** es coherente con lo desplegable (ajuste de parámetros que los ingenieros entienden) y con la salida que piden GuideLight y OMRON. Es una elección con apoyo, no un riesgo.
3. **Arquitectura**: la evidencia empírica de la comunidad no favorece sofisticación coordinada (MPLight/FMA2C) en redes irregulares; sí favorece aprendices parecidos a IDQN con buen estado local, o parameter sharing con identificadores de nodo. Como la central ve toda la red, vale probar un modelo con **codificador por nodo compartido + contexto global** frente a un MLP plano sobre las 44 intersecciones, pero eso es hipótesis de diseño, no resultado de fuentes.
4. **Randomización**: mantenerla (Kwesiga muestra que entrenar con muchos patrones es lo que da robustez), pero añadir pruebas de brecha controladas (ruido de sensores, demanda fuera de rango, fallas) al estilo Sim2Signal para medir degradación por separado.
5. **Evaluación**: múltiples semillas, demanda de validación nunca vista en entrenamiento, y métricas independientes de la recompensa.
6. **Documentar la auditabilidad** desde el inicio: lo que frena adopción con ingenieros es poder defender cada cambio.

## 6. Fuentes

Benchmarks, reseñas y papers:
- RESCO (Ault y Sharon), NeurIPS 2021: https://people.engr.tamu.edu/guni/papers/NeurIPS-signals.pdf
- The Real Deal (Chen, Fang, Sadeh), 2022: https://arxiv.org/pdf/2206.11996
- Critical Review of TSC (Wang, Abdulhai, Sanner): https://arxiv.org/pdf/2211.14426
- Sim2Signal (Rafi et al.), 2026: https://arxiv.org/pdf/2609.01676
- Robustness of RL ATSC (Kwesiga et al.), 2026: https://arxiv.org/abs/2603.15283
- Systematic analyses de controladores RL en corredores, 2026: https://arxiv.org/abs/2604.02025
- sumoITScontrol, 2026: https://arxiv.org/abs/2604.23240
- GuideLight, 2024: https://arxiv.org/abs/2407.10811
- Diagnosing RL for TSC: https://arxiv.org/abs/1905.04716
- LemgoRL / Towards Real-World Deployment: https://arxiv.org/abs/2103.16223
- LibSignal: https://arxiv.org/abs/2211.10649
- PressLight (max-pressure + RL): https://jhc.sjtu.edu.cn/~gjzheng/paper/kdd2019_presslight/kdd2019_presslight_paper.pdf
- Offsets adaptativos con DRL (Diaz et al.): https://ar5iv.labs.arxiv.org/html/2008.02691
- Domain randomization vs meta-RL (Müller y Sabatelli): https://arxiv.org/pdf/2307.11357v1.pdf
- SUMO UC 2023, diseño de recompensa: https://doaj.org/article/1c22aa0928a646039c604196ed88df41
- MOSS (simulador GPU): https://arxiv.org/pdf/2406.10661
- Capstone Berkeley MIDS 2026: https://www.ischool.berkeley.edu/programs/mids/capstone/2026b-summer/ai-powered-adaptive-traffic-signal-optimization-urban

Comunidad, prensa y industria:
- Hilo de Hacker News sobre RL para suavizado de tráfico: https://news.ycombinator.com/item?id=43555994
- Issues de sumo-rl: https://github.com/LucasAlegre/sumo-rl/issues y #199: https://github.com/LucasAlegre/sumo-rl/issues/199
- Miovision, barreras a la adopción de IA: https://miovision.com/blog/barriers-to-ai-adoption/
- Scientific American sobre Project Green Light: https://www.scientificamerican.com/article/googles-project-green-light-uses-ai-to-take-on-city-traffic/
- Google, Project Green Light: https://blog.google/company-news/outreach-and-initiatives/sustainability/google-ai-reduce-greenhouse-emissions-project-greenlight/
- Planning Magazine (Seattle): https://w1.planning.org/planning/2024/mar/green-means-go-seattles-ai-solution-to-reduce-stoplight-idling
- OMRON, RL con ingeniería de tránsito: https://www.omron.com/global/en/technology/omrontechnics/vol58/002.html

Repos: ver tabla de la sección 4.

## 7. Pendiente / siguientes pasos de investigación

- Acceso real a Reddit/LinkedIn (requiere navegador con sesión; el agente no pudo). Si Simón quiere esa capa, hay que hacerla con el navegador.
- Leer completos: Sim2Signal, el paper de corredores (2604.02025) y el de recompensa de SUMO UC 2023, que solo se vieron en resumen.
- Buscar evidencia concreta sobre normalización y paralelismo en RL de semáforos (no apareció).
