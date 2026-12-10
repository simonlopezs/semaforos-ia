# 05. Paradigmas alternativos o complementarios al RL estándar

Fecha: 2026-12-09. Alcance: solo búsqueda y lectura web (resúmenes de buscador; no se leyeron los PDF completos). No se gastó en APIs de pago.

Caso: central que cada pulso (~3 min) cambia ~88 verdes en pasos enteros de -5..+5 s (verdes 5-60 s); objetivo = demora total de la red; simulador propio en Rust ~200x tiempo real; aleatorización amplia del mundo con currículo.

Advertencia de método: lo que sigue resume lo que dicen los autores en abstracts y resultados de búsqueda. No hay comparaciones directas entre paradigmas en un problema como el nuestro (88 salidas, central, pulso de minutos). Las recomendaciones son juicio de ingeniería, no resultados medidos. Dónde no se encontró evidencia, se dice.

## 1. Resumen ejecutivo

- La literatura de tráfico es casi toda de control por intersección con pasos de segundos (CoLight, MPLight, etc.). Nuestro problema (acción global cada 3 min, 88 salidas, recompensa global) está más cerca de **optimización de planes de red** y de **control regional/perimetral** que del RL clásico por cruce. Hay poca evidencia directa en cualquier paradigma.
- Lo que más cambia el panorama es que **el simulador es barato y rápido**. Eso favorece métodos de muestras abundantes: evolución/ES (insensibles a recompensa retardada y horizonte largo), y también aprendizaje de modelos sustitutos con datos masivos. Reduce el valor del principal argumento del model-based (eficiencia de muestras).
- **Credit assignment (QMIX/COMA)**: con 88 salidas y una sola recompensa, la evidencia en tráfico es mala (QMIX y COMA no convergieron en un benchmark de TSC). Pero si se usa **una sola política central** con salida de 88 dimensiones, el problema de crédito entre agentes no aparece como tal; se transforma en un problema de exploración en espacio de acción grande (ver ficha 7).
- **Simuladores diferenciables** son el paradigma más acorde con la visión "sistémica" del dueño (gradiente a través de todo el sistema), pero exigen reescribir o aproximar el simulador Rust de forma diferenciable; la evidencia existe (Andelfinger 2021: gradiente supera a gradiente-libre en alta dimensión) pero con modelos simplificados y brecha respecto a un simulador micro fiel.
- **Backpressure/MFD** son valiosos no como reemplazo sino como **prior, baseline y observación/recompensa auxiliar** (PressLight/MPLight usan presión como recompensa).
- Combinaciones que vale la pena considerar (sección 5): (A) política central entrenada con **ES/CMA-ES** sobre el simulador, usando episodios masivos, con baselines de max-pressure; (B) **surrogate + optimización** para búsqueda por pulso (MPC con modelo aprendido) y como diagnóstico; (C) **world model tipo Dreamer** como experimento posterior, solo si RL model-free/ES se estanca.

## 2. Tabla comparativa

Escala: + favorable, 0 neutro, - desfavorable para nuestro caso.

| Paradigma | Evidencia en tráfico | Recompensa global retardada | Muchas salidas (88) | Aprovecha simulador rápido | Esfuerzo de implementación | Encaje con idea "sistémica" |
|---|---|---|---|---|---|---|
| Model-based RL / world models (Dreamer, MuZero) | Escasa pero real (DreamerV3 regional, MuJAM, ModelLight) | 0/+ (imaginación) | 0 | - (ahorra muestras que ya sobran) | Alto | + |
| Surrogate del simulador + optimización | Amplia en planes de tiempos (GA/PSO asistidos, BO con redes) | + | 0 (decomposición común) | 0 | Medio | + |
| Simulador diferenciable | Poca (Andelfinger 2021, Makinoshima 2026) | + (BPTT/gradiente) | + | 0 | Muy alto | ++ |
| ES / CMA-ES / neuroevolución | Moderada (planes, VSL), pocas en red completa | ++ (invariante a retardo y horizonte) | 0 (CMA-ES se degrada con dimensión alta; OpenAI-ES escala) | ++ | Bajo | + |
| MPC con modelo aprendido | Koopman/regresión en ramp metering y flujo mixto; MPC en redes | + | 0 | 0 | Medio-alto | + |
| Offline RL | Varios benchmarks (DTRL, DataLight, OffLight) | 0 | 0 | - (el online es barato) | Medio | 0 |
| MARL con crédito (COMA, QMIX, VDN, diff. rewards) | Mala en TSC (no convergen en benchmark CIKM22); SocialLight | 0 | + si descomponible, - en la práctica | 0 | Medio | 0 |
| Redes para sistemas dinámicos (neural ODE, Koopman) | Koopman en tráfico (ramp metering, ACC, semáforos); neural ODE: no encontrado | 0 | 0 | 0 | Medio | + |
| Teoría de control (backpressure, MFD) + aprendizaje | Amplia (PressLight, MPLight, MFD-DRL) | 0 | + (local) | 0 | Bajo-medio | + (prior) |

## 3. Fichas

### 3.1 Model-based RL y world models (Dreamer, MuZero, TD-MPC)

- **Idea.** Aprender un modelo de transición/recompensa (latente) del entorno y entrenar la política "en imaginación" (Dreamer) o planificar con búsqueda sobre el modelo (MuZero), o MPC en espacio latente (TD-MPC).
- **Evidencia en tráfico.**
  - DreamerV3 en control regional de semáforos con un solo agente que elige intersecciones y repartos de fase (Li, Niu, Yu): https://arxiv.org/pdf/2511.00551 y https://arxiv.org/pdf/2511.00549v1
  - Estudio de hiperparámetros de DreamerV3 para TSC: https://arxiv.org/pdf/2503.02279
  - World model basado en imágenes sobre DreamerV2 (Dai et al., FITEE 2022): https://journal.hep.com.cn/ckcest/fitee/EN/10.1631/FITEE.2200323
  - MuJAM (MuZero + GNN, multiagente, inductivo): https://arxiv.org/pdf/2208.00659
  - ModelLight (meta-RL basado en modelo, menos interacciones con el entorno real): citado en resultados de búsqueda; URL no verificada, buscar "ModelLight traffic signal control".
  - No se encontró comparación directa Dreamer vs MuZero en una misma tarea de tráfico.
- **Ventajas para nosotros.** Un modelo latente puede capturar la dinámica retroalimentada de toda la red (encaja con la visión sistémica); el rollout imaginado maneja la recompensa retardada; permite planificar a varios pulsos. La línea de "agente único regional" (DreamerV3) es la más parecida a nuestra central.
- **Desventajas.** Su ventaja principal es eficiencia de muestras, y nosotros tenemos millones de episodios baratos. Mucha complejidad (modelo + política + errores acumulados del modelo). Estado de 44 nodos con colas/ocupación es de alta dimensión pero estructurado: hace falta arquitectura (GNN) a medida. Pocos precedentes a esta escala.
- **Veredicto.** Candidato de segunda fase. Puede ganar valor por otra razón: como modelo sustituto rápido para planificar (ver 3.2/3.5), no por ahorrar muestras.

### 3.2 Modelo sustituto (surrogate) del simulador y optimización sobre él

- **Idea.** Entrenar una red que predice la demora total (o la dinámica) dado plan + condiciones; optimizar los verdes sobre el surrogate (gradiente, BO, GA) y validar en el simulador real.
- **Evidencia en tráfico.**
  - Descomposición de redes grandes en subredes con surrogate RBF + algoritmo de estimación de distribución; menor demora promedio frente a varias metaheurísticas: https://arxiv.org/abs/2103.02107v1
  - Surrogate de red neuronal con SUMO en búsqueda asistida: https://arxiv.org/pdf/2508.07691
  - Surrogate PSO/GA con SUMO (2026): https://arxiv.org/html/2602.06610
  - Ensamble profundo adversarial para optimización de semáforos asistida por surrogate (CACAIE): https://ira.lib.polyu.edu.hk/bitstream/10397/111344/1/Tang_Adversarial_Diverse_Deep.pdf
  - Neural process atencional + optimización bayesiana para diseño adaptativo ante patrones no vistos: https://export.arxiv.org/pdf/2408.07327v1 (no se confirmó que use SUMO).
- **Ventajas.** Con 200x tiempo real podemos generar un dataset enorme (plan, mundo) -> demora. El surrogate es diferenciable, así que da gradientes "gratis" para optimizar los 88 verdes a la vez, respetando interacciones aprendidas. Sirve de MPC por pulso (ver 3.5). Permite análisis de sensibilidad (qué parámetros importan), útil para entender el sistema.
- **Desventajas.** Un surrogate se explota: el optimizador busca errores del modelo (distribution shift); se mitiga con ensambles, penalización de incertidumbre y validación en el simulador. Con dinámica dependiente del estado (colas heredadas entre pulsos) el surrogate debe ser de transición, no solo de costo estático. La mayor parte de la literatura optimiza planes fijos (estáticos), no control cerrado por pulso.
- **Veredicto.** Muy compatible. Usar al menos como herramienta de diagnóstico y como actor de búsqueda.

### 3.3 Simuladores diferenciables de tráfico

- **Idea.** Implementar la dinámica (seguimiento vehicular, colas, semáforos) de modo que se pueda derivar la demora total respecto de los verdes; optimizar por descenso de gradiente, o entrenar una política con gradiente analítico (BPTT).
- **Evidencia en tráfico.**
  - Andelfinger 2021: simulación basada en agentes diferenciable; los métodos con gradiente superan a los libres de gradiente en problemas de tiempos de semáforo con dimensión alta de entrada, y se pueden entrenar semáforos controlados por redes: https://arxiv.org/abs/2103.12476
  - Makinoshima et al. 2026: simulador agente diferenciable para calibración, nowcasting y control; red de Chicago, más de 10.000 parámetros de calibración: https://arxiv.org/abs/2603.25068
  - Simulador IDM diferenciable y paralelizado (hasta 2 millones de vehículos), enfocado en trayectorias, no semáforos: https://arxiv.org/abs/2412.16750v2
  - Link Transmission Model diferenciable en JAX (UNsim, 2026): https://arxiv.org/abs/2604.11380
  - Simulador híbrido macro/micro diferenciable para control con redes neuronales: https://arxiv.org/abs/2210.08046v1
  - Predictive control diferenciable para redes urbanas grandes: https://arxiv.org/html/2406.10433v1
- **Ventajas.** Es el paradigma más fiel a "cambiar un parámetro cambia todo aguas abajo": el gradiente lo mide exactamente. Con 88 variables, el gradiente es muchísimo más informativo que ES. Permite calibrar el mundo (demanda, OD) con los mismos gradientes.
- **Desventajas.** Los eventos discretos (cambio de fase, selección de ruta, cruce de línea de pare) son no diferenciables: hay que relajarlos (suavizados, estimadores, o modelo de flujo tipo cola/LTM). Gradientes por tiempos largos pueden explotar o ser ruidosos. Reescribir el simulador Rust (o mantener una segunda versión diferenciable aproximada) es esfuerzo grande. La brecha entre simulador diferenciable y real/validación se debe medir.
- **Veredicto.** Alto potencial, alto costo. Una vía intermedia: simulador diferenciable **macroscópico/de colas** (tipo LTM o modelo de celdas) como "gemelo aproximado" para obtener gradientes que luego se validen en el simulador Rust.

### 3.4 Optimización caja-negra y evolutiva (CMA-ES, GA, neuroevolución, OpenAI-ES)

- **Idea.** No usar gradientes ni Bellman: se prueba una población de parámetros (de un plan, o de los pesos de una red política), se mide la demora en el simulador y se actualiza la distribución. OpenAI-ES (Salimans et al.) estima un gradiente por perturbaciones gaussianas.
- **Evidencia.**
  - Salimans et al.: ES como alternativa escalable al RL, invariante a la frecuencia de acción y a recompensas retardadas, tolerante a horizontes largos, sin descuento ni función de valor; solo comparte escalares entre trabajadores y escala a más de mil trabajadores: https://arxiv.org/pdf/1703.03864
  - Neuroevolución para semáforos con datos de sensores (ensamble de redes): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6514767/
  - CMA-ES en control de semáforos: un trabajo lo eligió por pocos hiperparámetros y buena paralelización, pero reportó que necesita ~dos órdenes de magnitud más muestras que otros métodos y lo consideró poco práctico online: https://arxiv.org/pdf/1912.11023 (verificar contra el texto: el resumen de búsqueda no nombra el paper con certeza).
  - CMA-ES optimizando pesos de redes para límites de velocidad variable en autopistas (análogo cercano): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10224319/
  - GA potenciado con ML para optimización de control de tráfico: https://arxiv.org/pdf/2103.08317
- **Ventajas.** Muy simple de implementar; recompensa global retardada y horizontes largos no son problema (evalúa el episodio completo); el objetivo "demora total de la red" se optimiza directamente, no un sustituto por cruce; paraleliza trivialmente; con simulador de 16 s por hora simulada, una población de cientos por generación es viable en una máquina grande. Funciona sobre políticas no diferenciables o con acciones enteras (+-5 s, cuantizadas). La aleatorización del mundo se integra evaluando cada candidato en varias semillas (reduce varianza con semillas comunes entre candidatos).
- **Desventajas.** Eficiencia de muestras baja, sobre todo CMA-ES con muchos parámetros (CMA-ES con matriz de covarianza completa escala mal con miles de pesos; variantes separables o OpenAI-ES sí escalan). Ruido por la aleatorización del mundo obliga a muchos episodios por candidato. No aprende de la estructura temporal dentro del episodio (todos los pulsos reciben el mismo crédito), por lo que puede ser peor que RL con gradiente en problemas donde el crédito temporal importa.
- **Variante útil para nosotros.** Optimizar con CMA-ES **un plan fijo por escenario** como baseline "estático óptimo" (cota de referencia: cuánto aporta el control adaptativo vs un plan bien calculado).
- **Veredicto.** Debe ser un baseline fuerte y un método principal posible. Costo mínimo.

### 3.5 MPC con modelos aprendidos

- **Idea.** En cada pulso, resolver una optimización de los próximos verdes usando un modelo predictivo aprendido (red, Koopman, SINDy), aplicar solo la primera acción y repetir.
- **Evidencia en tráfico.**
  - Koopman profundo + MPC en flujo mixto (oscilaciones, vehículos conectados): https://arxiv.org/pdf/2502.00043
  - Descubrimiento de modelo no lineal escalable para ramp metering coordinado en red grande (SUMO): https://arxiv.org/html/2503.06767v1
  - Koopman con observables polinomiales para predicción y control, ramp metering (se reporta ~un orden de magnitud menos costo de evaluación que el PDE no lineal): https://arxiv.org/pdf/2610.19442 (el número de arXiv viene de un buscador y no se verificó).
  - Predictive control diferenciable para redes urbanas grandes: https://arxiv.org/html/2406.10433v1
  - Operadores neuronales para control adaptativo de modelos de flujo: https://arxiv.org/pdf/2505.07353
- **Ventajas.** Planifica explícitamente con la dinámica (aguas abajo y retroalimentación); maneja restricciones (5-60 s, +-5) de forma natural; no necesita entrenar una política (o puede destilar el MPC en una red después, "imitación de MPC"); se actualiza ante nuevos modelos.
- **Desventajas.** Exactitud del modelo aprendido a 3 min con 88 entradas; errores acumulados; costo de optimización por pulso (aunque en nuestro caso hay presupuesto de cómputo, porque el pulso es de minutos). Con demanda y OD desconocidas (aleatorizadas), el modelo debe incluir estimación del estado oculto.
- **Veredicto.** Compatible con surrogate (3.2). Un patrón útil: MPC como "profesor" y destilación a política rápida.

### 3.6 Offline RL

- **Idea.** Aprender de un dataset fijo de transiciones, sin interactuar; con regularización para no salirse del soporte de datos (CQL, IQL, Decision Transformer).
- **Evidencia en tráfico.**
  - DataLight (dataset cíclico + offline RL): https://arxiv.org/abs/2303.10828v1
  - Transformers livianos offline-a-online y benchmark DTRL (16 datasets): https://arxiv.org/pdf/2312.07795
  - OffLight (offline MARL): https://arxiv.org/pdf/2411.06601
  - Aprendizaje de datos con política cíclica y marco basado en modelo: https://arxiv.org/abs/2201.02381v3
- **Ventajas.** Relevante si algún día hay datos reales de La Serena (la política real era de tiempos fijos); permite aprovechar datos acumulados del simulador de forma reutilizable.
- **Desventajas.** Con el simulador barato, el offline RL no aporta en la fase simulada: entrenar online es más sencillo y mejor. Su valor aparece solo en el paso a datos reales. No es una vía principal ahora.
- **Veredicto.** Dejar para la fase de datos reales.

### 3.7 Multiagente con crédito (COMA, QMIX, VDN, recompensas de diferencia)

- **Idea.** Con N agentes y una recompensa global, repartir el crédito: contrafactual (COMA), descomposición de valor monótona (VDN/QMIX), recompensas de diferencia (D = G(z) - G(z sin agente i)).
- **Evidencia en tráfico.**
  - Ault y Sharon (CIKM 2022): QMIX y COMA no convergieron en todas las tareas de TSC multi-intersección del benchmark; atribuyen a sensibilidad de hiperparámetros y limitaciones inherentes: https://people.engr.tamu.edu/guni/papers/CIKM22-MATCS.pdf
  - Zhang et al. (Georgia Tech), IAC vs COMA/VDN/QMIX y propuesta QCOMBO: https://repository.gatech.edu/server/api/core/bitstreams/325863b0-529c-42df-af32-90919c742c95/content
  - SocialLight, contribución marginal estimada de forma distribuida: https://arxiv.org/pdf/2305.16145
  - MARL para perimetro MFD con descomposición de valor (Zhou y Gayah): https://par.nsf.gov/servlets/purl/10403488
  - No se encontró un paper de TSC que aplique recompensas de diferencia directamente.
- **Ventajas.** Escala si cada nodo decide con observación local (ejecución descentralizada), y da robustez ante fallos de comunicación.
- **Desventajas.** Nuestro diseño es central (una acción conjunta). Con una política central, el crédito por intersección no es necesario para ejecutar; sí lo es para el aprendizaje eficiente (la señal "demora total" es ruidosa respecto del efecto de cada +-5 s). La evidencia en tráfico es débil. Una idea más barata y que viene del mismo espíritu: **recompensa de diferencia calculada con el simulador** (como el simulador es rápido y determinista dada la semilla, se puede evaluar el contrafactual "sin el cambio de este verde" re-simulando), o descomposición de la demora por zona (recompensa local con ponderación global) como señal auxiliar.
- **Veredicto.** No usar QMIX/COMA tal cual; considerar factorización de la política central (una cabeza por nodo con parámetros compartidos, estilo MPLight/GNN) y recompensas auxiliares locales.

### 3.8 Redes para sistemas dinámicos (neural ODE, Koopman)

- **Idea.** Modelar la red como sistema dinámico continuo: neural ODE aprende dx/dt = f(x,u); Koopman busca un espacio donde la dinámica es lineal, lo que facilita control (LQR/MPC).
- **Evidencia en tráfico.**
  - Koopman en sistemas de tráfico señalizados (detección de crecimiento inestable de colas, inferencia de parámetros de control): https://arxiv.org/pdf/1902.11289
  - Koopman profundo + MPC: https://arxiv.org/pdf/2502.00043
  - Neural ODE para control de semáforos: no se encontró ningún paper en esta búsqueda. No se afirma evidencia.
- **Ventajas.** Estructura física/continua; interpretabilidad (modos, estabilidad); datos casi ilimitados del simulador para identificarlo.
- **Desventajas.** La dinámica de semáforos es conmutada/híbrida (fases discretas, saturación), que Koopman y neural ODE capturan mal; la validez de la linealización en régimen congestionado es dudosa. Sin evidencia a escala de red urbana con semáforos.
- **Veredicto.** Interesante como herramienta de análisis o modelo de estado de la red; riesgoso como núcleo.

### 3.9 Teoría de control de colas y tráfico (backpressure, MFD) + aprendizaje

- **Idea.** Max-pressure da una ley descentralizada con garantía de estabilidad (maximiza el throughput bajo supuestos); el MFD relaciona acumulación y flujo de una región y permite control regional (perimetral).
- **Evidencia.**
  - PressLight (aprendizaje de max-pressure por RL): https://jhc.sjtu.edu.cn/~gjzheng/paper/kdd2019_presslight/kdd2019_presslight_paper.pdf
  - MPLight/FRAP en red grande (presión como recompensa, red compartida): https://jhc.sjtu.edu.cn/%7Egjzheng/paper/aaai2020_toward/aaai2020_toward_paper.pdf
  - Revisión de algoritmos max-pressure (el número de arXiv viene del buscador y no se verificó): https://arxiv.org/pdf/2611.04029
  - Variantes Efficient/Advanced-MPLight y CoLight: https://arxiv.org/pdf/2112.02336.pdf
  - MFD + DRL para control perimetral (Zhou y Gayah): https://par.nsf.gov//servlets/purl/10220025 ; versión multiagente: https://par.nsf.gov/servlets/purl/10403488 ; MFD-DDPG: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10535160/
- **Ventajas.** Baseline fuerte y barato (max-pressure con ciclo/verdes fijos); la presión es una observación y recompensa auxiliar con sustento teórico; el MFD ofrece un resumen macroscópico (acumulación por región) para el estado de la central y para detectar congestión. Sirve para probar que la IA supera un control clásico sólido.
- **Desventajas.** Max-pressure típico es de fase por fase con cambios de segundos, no de planes por pulso de minutos; el MFD asume homogeneidad que 2x2 km con arterias y calles puede no cumplir; ambos son aproximaciones, no la solución final. Nuestro objetivo es demora total, no estabilidad/throughput.
- **Veredicto.** Incorporar como baseline y como features/recompensas auxiliares, no como paradigma central.

## 4. Observaciones transversales

1. **Qué hace distinto a nuestro caso.** Acción cada 3 min sobre toda la red; la mayoría de los trabajos hacen decisiones de segundos por cruce. No esperar que los resultados publicados se transfieran sin pruebas.
2. **Horizonte y retardo.** La demora de un cambio de verde se manifiesta durante varios pulsos y en nodos vecinos. ES y simulador diferenciable manejan eso sin trucos; RL con descuento requiere cuidado (gamma alto o recompensa de turno).
3. **Aleatorización amplia + currículo.** Con ES o surrogate, usar semillas comunes entre candidatos y evaluar en lote de mundos; con RL, normalizar la recompensa por escenario (demora respecto de baseline max-pressure o plan fijo del mismo mundo) para que la señal sea comparable entre mundos fáciles y difíciles.
4. **Riesgo de explotar el simulador.** Cualquier optimizador fuerte (ES, gradiente a través de un surrogate) encontrará artefactos del simulador. Validar con semillas y escenarios retenidos, y con un segundo simulador si es posible (SUMO como verificación cruzada).
5. **Dimensión de acción.** 88 enteros en [-5,5] = 11^88 acciones. Una política factorizada (cabeza por verde, parámetros compartidos por GNN) o optimización directa por gradiente/ES evita enumerar. Las acciones enteras se manejan con distribuciones categóricas por verde o se redondean en políticas continuas.

## 5. Recomendación: combinaciones que valen la pena

Orden sugerido por relación valor/costo. No es un resultado medido.

1. **Baselines de referencia (costo bajo, obligatorios):**
   - plan fijo optimizado por CMA-ES/GA por escenario (cota "estático óptimo");
   - max-pressure adaptado a nuestros pulsos.
   Sirven para saber cuánto aporta cualquier IA.
2. **Combinación A: política central factorizada + ES (OpenAI-ES o variantes separables) sobre el simulador.**
   - Aprovecha millones de episodios y recompensa global retardada sin crédito explícito. Entrada con presión/colas por nodo (inspiración MPLight) y una cabeza por verde.
   - Comparar contra PPO central con la misma arquitectura: es el contraste honesto "evolutivo vs gradiente".
3. **Combinación B: surrogate de transición (GNN, ensamble) + MPC / optimización por gradiente, con validación en el simulador.**
   - Genera datos masivos del simulador; da gradientes de la demora respecto a los 88 verdes y análisis de sensibilidad (útil para el dueño: ver "qué mueve qué").
   - Puede destilarse a la política de A (imitación de MPC) o usarse como pre-entrenamiento.
4. **Combinación C (investigación, más tarde): simulador diferenciable aproximado (cola/celdas) como gemelo + simulador Rust como verdad.**
   - Es la opción más alineada con la visión sistémica, pero la más cara. Probar primero si el gradiente del gemelo correlaciona con el efecto real en el simulador Rust (experimento barato antes de invertir).
5. **World model (Dreamer/MuZero): solo si A/B se estancan.** El ahorro de muestras no es nuestro cuello de botella.
6. **Descartar por ahora:** QMIX/COMA directos (mala evidencia y diseño central), offline RL (sin datos reales aún), neural ODE/Koopman como núcleo (sin evidencia con semáforos conmutados).

Preguntas abiertas que merecen medirse antes de decidir:
- ¿Qué tan ruidosa es la demora total entre semillas con el mismo plan? Define el costo de ES y la utilidad de recompensas de diferencia.
- ¿Cuánto mejora un plan fijo optimizado por CMA-ES sobre el plan actual y sobre max-pressure? Si la brecha es pequeña, el techo del control adaptativo es bajo.
- ¿El gradiente de un surrogate o gemelo correlaciona con el simulador Rust?

## 6. Fuentes

Model-based / world models
- https://arxiv.org/pdf/2511.00551
- https://arxiv.org/pdf/2511.00549v1
- https://arxiv.org/pdf/2503.02279
- https://journal.hep.com.cn/ckcest/fitee/EN/10.1631/FITEE.2200323
- https://arxiv.org/pdf/2208.00659
- https://arxiv.org/pdf/2405.15083 (MuDreamer, referencia general)

Surrogate
- https://arxiv.org/abs/2103.02107v1
- https://arxiv.org/pdf/2508.07691
- https://arxiv.org/html/2602.06610
- https://ira.lib.polyu.edu.hk/bitstream/10397/111344/1/Tang_Adversarial_Diverse_Deep.pdf
- https://export.arxiv.org/pdf/2408.07327v1

Simuladores diferenciables
- https://arxiv.org/abs/2103.12476
- https://arxiv.org/abs/2603.25068
- https://arxiv.org/abs/2412.16750v2
- https://arxiv.org/abs/2604.11380
- https://arxiv.org/abs/2210.08046v1
- https://arxiv.org/html/2406.10433v1

Evolutivos
- https://arxiv.org/pdf/1703.03864
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6514767/
- https://arxiv.org/pdf/1912.11023
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10224319/
- https://arxiv.org/pdf/2103.08317

MPC / Koopman
- https://arxiv.org/pdf/2502.00043
- https://arxiv.org/html/2503.06767v1
- https://arxiv.org/pdf/2610.19442
- https://arxiv.org/pdf/1902.11289
- https://arxiv.org/pdf/2505.07353

Offline RL
- https://arxiv.org/abs/2303.10828v1
- https://arxiv.org/pdf/2312.07795
- https://arxiv.org/pdf/2411.06601
- https://arxiv.org/abs/2201.02381v3

MARL con crédito
- https://people.engr.tamu.edu/guni/papers/CIKM22-MATCS.pdf
- https://repository.gatech.edu/server/api/core/bitstreams/325863b0-529c-42df-af32-90919c742c95/content
- https://arxiv.org/pdf/2305.16145
- https://arxiv.org/pdf/2007.02529 (LICA, crédito implícito, general)

Backpressure / MFD
- https://jhc.sjtu.edu.cn/~gjzheng/paper/kdd2019_presslight/kdd2019_presslight_paper.pdf
- https://jhc.sjtu.edu.cn/%7Egjzheng/paper/aaai2020_toward/aaai2020_toward_paper.pdf
- https://arxiv.org/pdf/2112.02336.pdf
- https://arxiv.org/pdf/2611.04029
- https://par.nsf.gov//servlets/purl/10220025
- https://par.nsf.gov/servlets/purl/10403488
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10535160/
- https://arxiv.org/pdf/2308.12985

Nota de verificación: los resúmenes provienen de un buscador; no se abrieron los PDF. Antes de citar cualquier cifra o afirmación en un documento formal, abrir el paper. Las URL marcadas "no verificado" (2610.19442, 2611.04029, 1912.11023 como CMA-ES) deben confirmarse.
