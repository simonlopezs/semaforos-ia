# 06. Matriz de virajes, mini simulador y escenarios paralelos (Aguirre)

Fecha: 2026-12-10. Contexto: `docs/supuestos-modelo.md`, sección «Matriz de virajes y escenarios
paralelos» y parámetros A19–A20. Todo medido contra el simulador Rust (verdad exacta).

## 1. Resumen

- **La matriz de virajes es estable.** Entre pulsos de 180 s varía casi solo por el azar de contar
  pocos autos (sobredispersión 1,35 sobre el ruido de muestreo); entre semillas con demanda ×0,86–1,20
  cambia 2,9 % en promedio por acceso. Con demanda estática la memoria lenta predice el pulso siguiente
  igual o mejor que la rápida.
- **Contar solo lo que cruzó subestima el viraje bloqueado** en 4,1 puntos porcentuales (pp). La
  intención real de la fila lo corrige casi del todo (sesgo de −0,2 pp). La intención *estimada* con
  sensores por pista corrige poco (−3,5 pp), porque en Aguirre casi todas las pistas son compartidas y
  el reparto se hace con la misma matriz sesgada.
- **No hay reacción medible a la congestión** en este simulador: β = −0,005 ± 0,008, no significativo.
  Los ajustes por cruce se contraen todos al global (la varianza entre cruces es 0 una vez descontado
  el ruido).
- **Mini simulador (red de colas puntuales, ~0,1 s por pulso):** en los accesos semaforizados mejora
  algo sobre la persistencia en la ocupación por calle (error medio 17,9 m contra 19,9 m a 1 pulso) y
  acierta la dirección del cambio (r = 0,55). En el resto de la red y en el desborde es peor que la
  persistencia. La demora de la red a 1 pulso sale con 2,4 % de error, pero a 2–3 pulsos deriva.
- **Escenarios paralelos:** el clon es exacto (dos clones dan resultados idénticos bit a bit). Pero
  **el efecto de ±5 s en un verde sobre la demora total de la red es ~5 veces menor que el caos**.
  Dos futuros «iguales» (mismo presente, otro azar) difieren en 1.800 veh·s a 1 pulso; un cambio
  mueve en promedio 300 veh·s. Con 4 futuros por escenario solo el 10 % de los efectos se distingue
  del ruido, y el mini simulador correlaciona apenas r = 0,2 con el efecto real.
- **En lo local la señal sí aparece.** La calle más afectada junto al nodo cambia en promedio 22 m de
  ocupación (35 m a 3 pulsos), contra 5,5 m de caos por calle. El mini simulador acierta el signo del
  cambio local en el 76 % de los casos, con r = 0,6.
- **Aditividad:** no se puede rechazar. La diferencia entre «todos a la vez» y «suma de los
  individuales» queda dentro del ruido, pero el ruido es tan grande que la prueba es débil. El mini
  simulador es aditivo casi exacto (r = 0,9999).

**Para la arquitectura:** una recompensa de diferencia calculada sobre la **demora global** con pocos
futuros simulados no sirve para repartir el mérito: es casi todo ruido. Hay dos caminos viables:
(1) una diferencia **local**, con ocupación o demora de los accesos a 1–2 cuadras del nodo, que sí
supera el caos; (2) muchos futuros por cambio (~25 por nodo y pulso para 2 errores estándar), lo
que es caro con 52–88 nodos. El mini simulador, tal como está, no sirve de sustituto para el mérito
global. Sí sirve como guía de dirección local y como base para mejorar.

## 2. Qué se construyó

### Rust (`core/src/probe.rs`, `lib.rs`; solo lectura del estado)

| Método de `Core` | Qué entrega |
|---|---|
| `probe_counters()` | acumulados: cruces por movimiento, cruces por (pista de origen, movimiento), intención al entrar a la calle (`chosen`: próximo movimiento tras elegir ruta), entradas/apariciones/salidas por calle-sentido |
| `lane_intent(bins)` | por pista entrante: vehículos y metros (largo + separación al de adelante, como máximo la deseada; 0 para la moto que filtra), detenidos (< 1,5 m/s) o en marcha, por próximo movimiento real y franja de distancia a la línea |
| `dir_stats()` | por calle-sentido: largo, pistas, almacenamiento (pistas × espacio entre la caja anterior y la línea), metros ocupados detenidos y en marcha, fila más larga, distancia de la cola de la fila al cruce anterior, espacio libre al entrar |
| `signal_plans()` | verdes vigentes y plan pendiente por controlador |
| `clone()` / `copy.deepcopy` | copia profunda: vehículos, semáforos, RNG, rutas, estimaciones de los navegadores, colas de entrada, métricas y contadores |
| `reseed(seed)` | mismo presente, otro azar desde ahí |

En Python, `RustSim.clone()`, `reseed`, `probe_counters`, `lane_intent` y `dir_stats`
(`src/simulation/rust_engine.py`). Los permisos de viraje por pista ya venían en la exportación
(`lanes.turn_mask`). Los contadores solo se incrementan y no consumen el RNG. Hay una prueba que
compara un simulador que consulta todo cada 5 s contra uno que no consulta nada, y dan idénticos.

Pruebas en `tests/test_rust_engine.py` (clon determinista e independiente, `reseed` que cambia solo
el futuro, mediciones de solo lectura, conteos consistentes: por movimiento = por pista = llegadas
por acceso de `metrics`) y en `tests/test_turning.py` (línea de tiempo de verdes idéntica al núcleo,
reparto de intención, conservación del mini simulador). Resultado: 24 de 24 pasan.

### Python (`src/simulation/turning.py`)

- `TurningMatrix`: proporciones por pista (sobre los movimientos que permite) y por acceso. Usa una
  memoria rápida (media exponencial con vida media de 600 s) y una lenta (todo lo visto más lo de
  días anteriores), mezcladas con w = n_rápida / (n_rápida + 30).
- `estimate_stock`: la intención en la fila según lo que vería una cámara por pista. En una pista con
  un solo movimiento es certeza; en una compartida se reparte con la matriz de esa pista. En modo
  «oráculo» usa el próximo movimiento real, para medir el error.
- `green_timeline` / `movement_green`: el verde efectivo de cada movimiento segundo a segundo,
  incluido el plan pendiente que entra al terminar el ciclo (A5). Coincide 100 % con el núcleo.
- `MiniSim`: red de colas puntuales con pasos de 1 s. Cada movimiento tiene una cola en la línea, y
  cada calle tiene vehículos en marcha que llegan a la línea tras el tiempo de viaje libre menos la
  fila. La descarga es min(cola, capacidad × verde efectivo) y se frena si la calle de salida está
  llena. Al llegar a la línea, el vehículo termina su viaje (fracción de sumidero de la calle) o
  elige movimiento según la matriz. Con β, elige lejos de las salidas llenas, con una fracción
  reactiva. La capacidad por movimiento sale del percentil 95 de cruces en ventanas de 30 s (no del
  1.646 veh/h/pista fijo, porque la mayoría de los nodos no tiene semáforo). Las llegadas de borde y
  los sumideros por calle usan memoria rápida y lenta, igual que la matriz.

### Experimentos (`turning_study.py`, `turning_analysis.py`)

- Aguirre / Ruta 5 con motor Rust: 479 nodos (52 con semáforo, 2 etapas, plan base 30/30 s), 1.334
  calles-sentido, 1.335 pistas y 2.071 movimientos.
- Episodios: demanda EOD estática de punta × U(0,8; 1,2), 15 min de calentamiento y 20 pulsos de
  180 s. En cada pulso cada verde se mueve un entero en [−5, +5] s, acotado a ±10 s del plan base y a
  [5, 60] s, con `set_plan`. Se corrieron 6 episodios de entrenamiento (memoria lenta, capacidades,
  calibración) y 6 de prueba (medición). Escalas de demanda: 0,86–1,19 y 0,94–1,20.
- Escenarios paralelos: en los pulsos 3, 7, 11 y 15 de cada episodio de prueba (24 estados) se
  eligieron 6 semáforos al azar, cada uno con ±5 s en una etapa al azar. Desde cada estado se
  corrieron 64 futuros de 3 pulsos:
  - 2 sin cambio y sin re-sembrar (prueba de determinismo);
  - cada cambio con el RNG original;
  - con 4 re-siembras compartidas (números aleatorios comunes): base, cada cambio solo, los 6 juntos
    y los 6 menos uno.
  El plan se mantuvo fijo durante el futuro.
- Reproducir: `PYTHONPATH=build/core-dev .venv/bin/python turning_study.py collect` y luego
  `turning_analysis.py`. Los gráficos se generan con `python3 turning_analysis.py plots`, porque el
  venv no tiene matplotlib. Los resultados completos están en `results/turning-study-aguirre.json`.

## 3. Resultados

### 3a. Matriz de virajes

**Cruzó contra intención.** Error medio de la proporción por acceso y pulso respecto de la intención
real al entrar a la calle (accesos con ≥ 10 autos en el pulso):

| Fuente | Error medio (pp) | Sesgo en movimientos bloqueados (fila que crece ≥ 3) |
|---|---|---|
| solo lo que cruzó | 3,1 | −4,1 pp (n = 8.355) |
| cruzó + cambio de la fila estimada por pista | 2,8 | −3,5 pp |
| cruzó + cambio de la fila real (oráculo) | 1,1 | −0,2 pp |

El sesgo del viraje bloqueado existe y la intención lo elimina, **si se conoce la intención de cada
auto**. En Aguirre el 58 % de las pistas admite 2 o más movimientos (máscaras
«seguir + izquierda + retorno» y «seguir + derecha»), así que la cámara por pista no basta. Para
recuperar la ventaja se necesita ver la intención por vehículo (intermitente, posición dentro de la
pista o seguimiento entre cruces). Esto pesa en A7 y A17.

**Estabilidad.**

| Medida | Valor |
|---|---|
| Variación total media de la matriz de un pulso contra la del episodio | 7,1 % (intención), 7,8 % (cruzó) |
| Sobredispersión entre pulsos (1 = solo azar de muestreo) | 1,35 (intención), 1,73 (cruzó), 1,81 (por pista, cruzó) |
| Variación total entre semillas (429 accesos con ≥ 200 autos) | 2,9 %, sobredispersión 1,97 |

La matriz es casi constante, y lo que se mueve entre pulsos es sobre todo ruido de conteo. Lo que
cruzó varía más que la intención porque el bloqueo depende del semáforo.

**Memoria.** Predicción de la intención del pulso siguiente (pérdida logarítmica por vehículo):
lenta 0,4272, mezcla 0,4274, rápida 0,4309. Con demanda estática la rápida no aporta. Su valor se
verá con demanda que cambia en la hora (punta, salida de colegios), que este estudio no probó.

**Reacción a la congestión (β).** Se ajustó un modelo logit condicional con un efecto fijo por
movimiento y β común sobre la fracción llena de la calle de salida al inicio del pulso. Datos:
107.098 grupos acceso-pulso y 1,29 millones de autos.

| Modelo | β | Error | ¿Significativo? |
|---|---|---|---|
| intención al entrar (verdadero) | −0,005 | ± 0,008 (bootstrap por episodio: IC90 −0,012 a 0,005) | no (LR = 0,37) |
| lo que cruzó | −0,049 | ± 0,008 | sí, pero es artefacto: el bloqueo y el llenado de la salida van juntos |
| mezcla con preferencia = memoria lenta, f = 0,2 | 0,12 | ± 0,03 | LR = 16, pero confundido con la escala de demanda de cada episodio |
| por cruce (227 cruces con datos) | DE cruda 1,34 | error medio 0,79 | τ = 0: todos se contraen al global |

En este simulador los navegadores (20 %) eligen por tiempo de viaje y no por ocupación. Además, las
salidas casi nunca están llenas: la fracción llena tiene mediana 0 y percentil 90 de 0,25. Por eso no
hay señal. Con datos reales conviene mantener el modelo con β global + ajuste contraído, porque el
procedimiento funciona (estimó τ = 0, como corresponde), pero en el simulador actual β = 0.

### 3b. Mini simulador

Calibrado en entrenamiento: velocidad = 0,9 × límite, demora ≈ 0,93 × (veh·s en cola) + 0,79 ×
(veh·s en marcha), umbral de desborde = fila ≥ 0,6 × el espacio de la pista. Costo: 15 ms para armar
el estado y 86 ms por pulso (Python + numpy, 2.071 movimientos).

Ocupación por calle (metros detenidos + en marcha), episodios de prueba:

| Pulsos adelante | Todas las calles: error (m) mini / persistencia | Accesos semaforizados: error (m) mini / persistencia | r del cambio (accesos semaforizados) |
|---|---|---|---|
| 1 | 9,7 / 8,7 | 17,9 / 19,9 | 0,55 |
| 2 | 10,0 / 9,0 | 18,5 / 20,4 | 0,51 |
| 3 | 10,1 / 9,3 | 18,6 / 20,8 | 0,50 |

R² del nivel en los accesos semaforizados: 0,87 / 0,84 / 0,83 (persistencia: 0,87 / 0,85 / 0,85).

| Medida | 1 pulso | 2 pulsos | 3 pulsos |
|---|---|---|---|
| Desborde: acierto / precisión / sensibilidad (tasa base 5 %) | 96,6 % / 0,64 / 0,74 | 95,5 % / 0,58 / 0,38 | 95,5 % / 0,59 / 0,33 |
| Desborde por persistencia | 97,5 % / 0,75 / 0,75 | 97,1 % / 0,71 / 0,71 | 96,8 % / 0,68 / 0,68 |
| Salidas de la red: error % (r) | 39 % (0,51) | 21 % (0,36) | 9 % (0,36) |
| Demora de la red en el pulso: error % / R² | 2,4 % / 0,86 | 15 % / −3,3 | 21 % / −7,0 |

Variantes: con la intención real (oráculo) los resultados son prácticamente iguales, así que el
error no viene de la intención. Con β tampoco cambia nada (β ≈ 0).

Lectura: el modelo de colas puntuales captura la dirección del cambio en los accesos con semáforo,
pero en el resto de las calles (cruces sin semáforo, calles de 25–70 m) es peor que suponer que
nada cambia. Además, se desvía con el horizonte: sobreestima las salidas del primer pulso (vacía
demasiado rápido los autos sin movimiento asignado) y la demora deriva a 2–3 pulsos. Los puntos
débiles identificados son: la capacidad de los cruces sin semáforo (ceda el paso, brecha crítica),
la cola vertical (no ocupa la calle de atrás hasta desbordar) y la falta de una corrección aprendida
del residuo.

### 3c. Escenarios paralelos

**Determinismo:** los 24 pares de clones sin cambio dieron resultados idénticos (demora y ocupación
de cada calle, bit a bit).

**Piso de caos** (desviación estándar de la demora total de la red entre futuros re-sembrados desde el
mismo estado; un pulso acumula 226.652 veh·s ≈ 63 veh·h):

| Horizonte | Caos (veh·s) | % de la demora acumulada | Efecto medio de un cambio de ±5 s | Señal/ruido | Efectos > 2 e.e. (R = 4) |
|---|---|---|---|---|---|
| 1 pulso | 1.792 | 0,8 % | 308 | 0,20 | 11 % |
| 2 pulsos | 5.664 | 1,2 % | 1.749 | 0,37 | 10 % |
| 3 pulsos | 10.070 | 1,5 % | 3.684 | 0,47 | 10 % |

Con el mismo RNG (sin re-sembrar), la diferencia de un solo par con y sin cambio es de 625 veh·s en
promedio y no correlaciona con el efecto medio (r = 0,03). Es decir, **un único contrafactual con
semilla común es casi todo caos**: el cambio desordena el orden en que se usa el azar.

**Mini simulador contra el efecto real** (144 cambios; ver `img/06-escenarios-predicho-vs-real.png`):

| Horizonte | r (Pearson) | r (Spearman) | Acierto de signo (todos) | Acierto de signo (efectos > 2 e.e.) |
|---|---|---|---|---|
| 1 pulso | 0,18 | 0,18 | 54 % | 50 % (n = 16) |
| 2 pulsos | 0,29 | 0,08 | 49 % | 93 % (n = 15) |
| 3 pulsos | 0,23 | 0,04 | 49 % | 36 % (n = 14) |

El mini simulador predice efectos unas 10 veces más chicos que los reales (31 contra 308 veh·s a 1
pulso). En lo global el cambio de un verde se amplifica por rutas y efectos lejanos que el modelo de
colas no ve.

**En lo local** (calles que entran y salen del nodo cambiado):

| Horizonte | r del Δ ocupación predicho/real | Acierto de signo con \|Δ\| > 5 m | Mayor efecto local medio | Caos por calle (DE) |
|---|---|---|---|---|
| 1 pulso | 0,59 | 76 % (n = 294) | 22 m | 5,5 m |
| 2 pulsos | 0,60 | 76 % | 31 m | 6,1 m |
| 3 pulsos | 0,60 | 77 % | 35 m | 6,4 m |

**Aditividad** (efecto de los 6 cambios a la vez contra la suma de los 6 individuales, por estado; ver
`img/06-aditividad.png`):

| Horizonte | r | Pendiente | Brecha media \|todos − suma\| | Error estándar de esa brecha | \|efecto de todos\| medio |
|---|---|---|---|---|---|
| 1 pulso | 0,82 | 0,35 | 975 | 1.409 | 593 |
| 2 pulsos | 0,65 | 0,25 | 5.103 | 6.665 | 2.343 |
| 3 pulsos | 0,50 | 0,21 | 10.233 | 14.437 | 4.384 |

La brecha queda por debajo de su propio error estándar, así que no hay evidencia de interacción. La
pendiente < 1 se explica por la atenuación de sumar 6 estimaciones ruidosas. Pero con este ruido una
interacción del tamaño del efecto tampoco se vería, y la prueba es débil. La recompensa de diferencia
estándar (todos − todos menos i) correlaciona r = 0,24 / 0,17 / 0,08 con el efecto individual, de
nuevo por ruido.

## 4. Qué implica para la arquitectura

1. **Matriz (A19).** Se puede usar como entrada estable de la red. Basta la memoria lenta más una
   rápida para cambios de demanda en el día. La vida media de 10 min queda como valor inicial
   (no se pudo afinar con demanda estática). La intención importa para los virajes bloqueados, pero
   solo si se observa por vehículo: con cámaras por pista en pistas compartidas el beneficio casi
   desaparece. β global con ajuste contraído es el diseño correcto, pero en el simulador actual da
   β = 0. Si se quiere que la red aprenda a anticipar reacciones, el simulador tiene que tenerlas
   (hoy los navegadores responden a tiempos de viaje, no a ocupación).
2. **Mérito (A20).** Con la demora global como medida, ±5 s en un nodo es invisible frente al caos
   (señal/ruido 0,2–0,5). Opciones, de más a menos recomendable:
   - **Diferencia local con números aleatorios comunes**: demora u ocupación de los accesos a 1–2
     saltos del nodo, medida con y sin el cambio en futuros re-sembrados. La ocupación local ya
     supera el caos 4–5 veces. Falta medir la demora local por acceso (el núcleo ya la acumula en
     `approach_stats`), que es el próximo experimento natural.
   - **Muchos futuros**: para 2 e.e. sobre 300 veh·s harían falta ~25 futuros por nodo y pulso. Con
     52–88 nodos son ~2.200 futuros de 1 pulso, unos 30 minutos de CPU por pulso. Es viable solo para
     estudios, no dentro del bucle de entrenamiento.
   - **Crítico central / ES** (doc 05): no necesita repartir el mérito y es insensible a este ruido
     por cambio, porque promedia sobre muchos episodios.
3. **Mini simulador.** Hoy sirve para dar la dirección local del efecto (≈ 76 % de signo) y como
   predicción de corto plazo en los accesos con semáforo. No sirve como sustituto del simulador para
   el mérito global ni para operar a 2–3 pulsos. Para mejorarlo: modelar la capacidad de los cruces
   sin semáforo, colas con extensión espacial (y bloqueo de la pista vecina) y aprender el residuo
   con una red pequeña entrenada sobre estos mismos datos (hay millones de pares estado → pulso
   siguiente gratis).
4. **Escenario paralelo exacto.** `Core.clone()` funciona y es barato (~2,5 s por futuro de 3
   pulsos con la máquina cargada). Es la referencia para todo lo anterior, pero se debe usar siempre
   con varias re-siembras: una sola comparación con y sin cambio mide sobre todo caos.

## 5. Limitaciones

- Una sola red (Aguirre), demanda estática y sensores perfectos (iteración 1, A7/A17 abiertos).
- R = 4 futuros por escenario: alcanza para medir el piso de caos, pero no para clasificar efectos
  individuales.
- Los cambios se aplican desde el ciclo siguiente (A5), así que a 1 pulso el cambio actuó entre 1 y
  2,5 ciclos.
- El mini simulador se calibró con pocos parámetros (velocidad, umbral de desborde, coeficientes de
  demora). Hay margen evidente de mejora.

## 6. Mérito local (demora de los accesos cercanos, con semillas comunes)

Pregunta: la sección 3c mostró que ±5 s en un verde es invisible en la demora global (señal/ruido
0,2–0,5). ¿Sirve como mérito de un semáforo la demora acumulada (veh·s) en los accesos cercanos,
comparando futuros con y sin el cambio con el mismo azar?

### Método (`merit_study.py`, `merit_analysis.py`; resultados en `results/merit-study-aguirre.json`)

- **No hizo falta cambiar Rust.** `Core.approach_stats()["delay_s"]` ya entrega la demora acumulada
  por calle-sentido (la de los vehículos que van por esa calle, entrante o saliente según el nodo).
  Se usó el núcleo de `build/core-dev/` sin instalar nada en el venv.
- **Estados:** Aguirre, demanda EOD estática de punta × U(0,8; 1,2), 4 episodios (semillas 301–304),
  estados a los pulsos 3, 8 y 13 → 12 estados. Plan base 30/30 s.
- **Ensayos:** por estado, 8 nodos semaforizados (4 vecinos entre sí y 4 lejanos entre sí, ver abajo),
  cada uno con ±5 s en una etapa al azar → 96 ensayos.
- **Pareo:** por ensayo y por cada una de **K_MAX = 16 semillas s_k**, se clona el estado, se
  re-siembra con s_k y se corre 3 pulsos de 180 s (plan fijo) dos veces: sin cambio y con el cambio.
  El mérito del par k es la diferencia de demora de la región (cambio − base) con el mismo azar. Las
  semillas son comunes a todos los ensayos del estado, así el ramal base se corre una sola vez por
  semilla. K = 1, 2, 4, 8 usa los primeros K pares; la «verdad» global se mide con los pares 9–16
  (independientes de los usados para el mérito).
- **Regiones** (promedio de calles-sentido; Aguirre tiene 52 semáforos): *accesos entrantes* (4,3),
  *anillo 1* = calles que entran y salen del nodo, 1 cuadra (8,7), *anillo 2* = anillo 1 más las
  calles de los nodos vecinos, 2 cuadras (29,3), y *red completa*.
- **Horizonte:** demora acumulada en la región durante 1, 2 y 3 pulsos desde el estado.
- **Aditividad:** por estado, el conjunto de 4 nodos vecinos («cerca», ≤ 3 saltos del primero) cambiados a
  la vez y el de 4 nodos lejanos («lejos»: anillos 2 disjuntos y ≥ 5 saltos entre sí y del grupo cercano),
  8 pares cada uno, contra los ensayos individuales con las mismas semillas.
- Total 1.920 futuros de 3 pulsos (≈ 3,2 s de CPU cada uno).

### Señal/ruido por anillo y horizonte

Ruido = desviación estándar de la diferencia de un par (raíz del promedio de varianzas entre ensayos).
Señal = efecto real RMS (promedio de μ² menos el ruido de estimarlo con 16 pares). «Ganancia» = ruido
con ramales independientes ÷ ruido con semilla común. «K» = pares necesarios para s/r ≥ 2 con la
señal RMS. «Distinguible» = fracción de ensayos con |media| > 2 e.e. (con K pares; el falso positivo
sobre ruido puro sale 0–5 %).

| Región | Horizonte | Ruido/par (veh·s) | Señal (veh·s) | s/r con K=1 | K=2 | K=4 | K=8 | Ganancia del pareo | K para s/r ≥ 2 | Distinguible K=1/2/4/8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Entrantes | 1 pulso | 91 | 90 | 0,99 | 1,40 | 1,98 | 2,80 | 2,5× | 4,1 | 18/24/39/45 % |
| Entrantes | 2 | 366 | 358 | 0,98 | 1,38 | 1,96 | 2,77 | 1,4× | 4,2 | 19/29/33/45 % |
| Entrantes | 3 | 677 | 751 | 1,11 | 1,57 | 2,22 | 3,14 | 1,3× | 3,2 | 27/38/46/52 % |
| Anillo 1 | 1 | 101 | 89 | 0,89 | 1,25 | 1,77 | 2,51 | 2,8× | 5,1 | 16/22/32/41 % |
| Anillo 1 | 2 | 470 | 374 | 0,80 | 1,13 | 1,59 | 2,26 | 1,5× | 6,3 | 14/24/29/40 % |
| Anillo 1 | 3 | 978 | 821 | 0,84 | 1,19 | 1,68 | 2,37 | 1,3× | 5,7 | 23/29/44/51 % |
| Anillo 2 | 1 | 138 | 64 | 0,46 | 0,65 | 0,92 | 1,30 | 3,6× | 18,9 | 9/14/25/31 % |
| Anillo 2 | 2 | 916 | 607 | 0,66 | 0,94 | 1,32 | 1,87 | 1,6× | 9,1 | 6/16/15/25 % |
| Anillo 2 | 3 | 1.955 | 1.585 | 0,81 | 1,15 | 1,62 | 2,29 | 1,3× | 6,1 | 16/17/29/31 % |
| **Red completa** | 1 | 557 | 117 | 0,21 | 0,30 | 0,42 | 0,60 | 4,9× | 90 | 3/5/7/4 % |
| **Red completa** | 2 | 4.087 | 893 | 0,22 | 0,31 | 0,44 | 0,62 | 2,0× | 84 | 3/2/4/9 % |
| **Red completa** | 3 | 10.328 | 2.320 | 0,22 | 0,32 | 0,45 | 0,64 | 1,5× | 79 | 4/4/3/14 % |

(Gráfico: `img/06-merito-senal-ruido.png`.)

- Con la semilla común el ruido baja 1,3–4,9× frente a ramales independientes. Pero **el cuello de
  botella no es el ruido global sino medir en el lugar correcto**: pasar de la red completa a los accesos
  del nodo multiplica el s/r por 4–5 (0,2 → ~1 con un solo par).
- Para s/r ≥ 2 (efecto RMS) bastan **K ≈ 4** pares en los accesos entrantes (3–4) y **K ≈ 5–6** en
  el anillo 1; el anillo 2 pide K = 19 a 1 pulso (diluye la señal en 29 calles de puro ruido) y ≈ 6–9 a
  2–3 pulsos. En la red completa, K ≈ 80–90.
- Los efectos no son parejos: la mediana por ensayo de los K necesarios es 10–15 en entrantes/anillo 1
  (muchos cambios son casi nulos). Con K = 8, el 40–52 % de los cambios es distinguible en entrantes y
  anillo 1 (4–14 % en la red completa).
- El anillo 2 contiene ~55 % (1 pulso) y ~68 % (2–3 pulsos) de la señal global RMS: el resto del efecto
  está más lejos de 2 cuadras.

### ¿El mérito local predice el efecto global?

Correlación (Pearson, 96 ensayos) del mérito local con K pares (0–K−1) contra el efecto global medido
con otros 8 pares (9–16). La fiabilidad de esa «verdad» global es solo 0,34 / 0,32 / 0,24 (1, 2, 3
pulsos): hasta r máximo ≈ 0,5–0,6 por ruido en la propia verdad. Referencia: el efecto global estimado
con los mismos K pares.

| Estimador (K = 8) | 1 pulso | 2 pulsos | 3 pulsos |
|---|---|---|---|
| Accesos entrantes | 0,31 | 0,17 | 0,17 |
| Anillo 1 | 0,27 | 0,15 | 0,19 |
| Anillo 2 | 0,03 | 0,18 | 0,16 |
| Global (mismos 8 pares) | 0,41 | 0,25 | 0,21 |

Con K = 1 o 2 las correlaciones son ≈ 0 (−0,25…0,17). Acierto de signo con K = 8: 61–66 % (1 pulso), 50–56 %
(2–3 pulsos). **El mérito local solo se parece débilmente al efecto global y no mejor que el propio
efecto global medido con los mismos pares.** Además la parte del efecto global *fuera* del anillo 2
no se correlaciona con el mérito local (r = −0,27…0,0). Con esta verdad tan ruidosa (fiabilidad ~0,3)
no se puede decir si el mérito local es un buen sustituto; sí se ve que es otra cantidad: mide dónde
cae la demora cerca del nodo, no lo que pasa aguas abajo. (Gráfico: `img/06-merito-local-vs-global.png`.)

### Interferencia entre vecinos (aditividad)

Por nodo: mérito local con los 4 cambios a la vez contra el mérito del cambio solo, con las mismas
semillas (8 pares). z = diferencia media / error estándar de esa diferencia; sin interferencia y con
buen error estándar, RMS(z) ≈ 1.

| Conjunto | Región | RMS z 1 pulso | 2 pulsos | 3 pulsos | r (a la vez vs solo) 1/2/3 | pendiente 1/2/3 |
|---|---|---|---|---|---|---|
| Lejos (anillos 2 disjuntos, ≥ 5 saltos) | anillo 1 | 1,25 | 1,09 | 0,99 | 0,79/0,92/0,87 | 0,80/0,96/0,94 |
| Lejos | anillo 2 | 1,29 | 1,10 | 1,04 | 0,82/0,88/0,89 | 0,83/0,94/1,01 |
| Vecinos (≤ 3 saltos) | anillo 1 | 2,65 | 1,81 | 2,71 | 0,77/0,69/0,79 | 0,72/0,95/1,15 |
| Vecinos | anillo 2 | 3,41 | 2,34 | 2,40 | 0,41/0,77/0,76 | 0,70/1,09/1,05 |

- **Nodos lejanos: aditivo.** Cambiar 4 a la vez da el mismo mérito local que cada uno solo (RMS z ≈ 1,
  pendiente 0,8–1,0). Es decir, se pueden medir varios nodos en **un solo ramal**.
- **Nodos vecinos: interfieren.** RMS z de 1,8–3,4 (sesgo medio positivo: con el vecino cambiado la
  demora local sube algo más de lo que dice el efecto solo). Para vecinos hay que medir por separado,
  o aceptar un error de la suma. La suma de los 4 individuales sobre la unión de regiones sí se
  acerca al conjunto (r 0,72–0,96, RMS z 0,7–1,25), pero con pendiente 0,4–0,85 por la atenuación
  de sumar estimaciones ruidosas.

### Costo de CPU (máquina cargada, tiempo de CPU del proceso)

- `clone()` cuesta **1,5 ms**: no es el cuello de botella. El costo es simular: **1,08 s de CPU por
  pulso de 180 s** (1.920 futuros medidos: 3,24 s por futuro de 3 pulsos). Leer `approach_stats` es
  despreciable (1.334 números).
- Mérito de los 52 semáforos por pulso = K × (52 + 1) futuros × h pulsos × 1,08 s:

| Configuración | Un nodo por ramal | Nodos lejanos juntos (12 ramales) |
|---|---|---|
| K = 4, h = 1 | 229 s | 56 s |
| K = 4, h = 2 | 458 s | 112 s |
| K = 8, h = 1 | 458 s | 112 s |
| K = 8, h = 2 | 916 s | 225 s |

  Los 12 ramales salen de agrupar los 52 nodos con anillos 2 disjuntos y ≥ 5 saltos entre sí (con
  anillos 1 disjuntos y ≥ 1 salto bastarían 3; con anillos 2 disjuntos y ≥ 3 saltos, 10; sin garantía de
  aditividad medida más que para 4 nodos a la vez). Los ramales de un mismo K son independientes:
  se pueden repartir entre procesos sin pérdida. Frente a 1,08 s del propio pulso, el mérito
  multiplica el costo de simular por ≈ 50–850.

### Conclusión: ¿sirve para E3?

- **Como señal de aprendizaje local, sí es medible; como estimador del efecto global, no se puede
  validar y es débil.** La demora global de la red es una mala base de mérito (K ≈ 80–90 pares para
  s/r 2). La demora en los **accesos entrantes o en el anillo 1** alcanza s/r ≈ 2 con **K ≈ 4–6** pares
  con semilla común, a **2–3 pulsos** de horizonte (a 1 pulso el efecto es chico y el anillo 2 diluye la señal).
- **Configuración recomendada:** región = anillo 1 (o solo los accesos entrantes: s/r algo mayor,
  pero ignora el efecto sobre las calles de salida), horizonte 2 pulsos, K = 4 (s/r ≈ 1,6–2,0; sube
  a 2,3–2,8 con K = 8), semillas comunes ramal a ramal, y varios nodos lejanos por ramal
  (anillos 2 disjuntos, ≥ 5 saltos) → ≈ 110 s de CPU por pulso para los 52 semáforos. Es viable para
  etiquetar datos o para un crítico/pérdida auxiliar, y no dentro del bucle de cada pulso de
  entrenamiento en línea.
- **Advertencias:** (1) el efecto local explica solo una parte del global (el anillo 2 contiene ~55–68 % de
  su señal) y no lo predice bien (r ≤ 0,3 con K = 8): si E3 premia lo local, la red puede optimizar
  vecindarios a costa de aguas abajo, que este mérito no ve. (2) Los vecinos interfieren: no cambiar
  a la vez nodos a ≤ 3 saltos si se quiere el mérito de cada uno. (3) Una sola red, demanda estática,
  12 estados y 96 ensayos; los intervalos son anchos (p. ej. K necesarios por ensayo: mediana 10–40).
  (4) Todo mide efecto de un cambio de plan sostenido sobre un plan fijo, no de una política.
- Siguiente paso natural: comparar la política entrenada con mérito local contra la entrenada con ES
  /crítico global sobre la demora de la red (la única verdad que sí importa), antes de adoptar el mérito local.

Reproducir: `PYTHONPATH=build/core-dev .venv/bin/python merit_study.py collect --processes N`, luego
`... merit_study.py analyse` y `python3 merit_analysis.py plots` (los futuros quedan en `build/merit/`).

## 7. Predictora mejorada (física nueva + corrección aprendida)

Fecha: 2026-12-10. Decisión de Simón: mejorar la física del mini simulador y sumarle una corrección
aprendida (caja gris, pieza ② de `docs/arquitectura-red.md`). Resultados completos en
`results/predictor-study-aguirre.json`.

### Resumen

- **La física nueva ya le gana a la persistencia en toda la red** a 1–3 pulsos (error medio por calle
  7,7 / 8,4 / 9,0 m contra 8,7 / 9,0 / 9,3 m). El mini simulador viejo perdía (9,8 / 10,0 / 10,1 m).
- **Con la corrección aprendida, el error baja un 25 % respecto de la persistencia** y casi no crece con
  el horizonte: 6,5 / 6,8 / 7,0 m (R² 0,96 / 0,96 / 0,95). En los accesos semaforizados: 13,1 / 13,6 /
  13,9 m contra 19,9 / 20,4 / 20,8 m de la persistencia. Es la única variante que mejora en las calles
  con desborde.
- **Desborde:** física + corrección acierta mejor que suponer que sigue igual (F1 0,82 contra 0,75 a
  1 pulso, 0,76 contra 0,68 a 3 pulsos).
- **Escenarios paralelos (efecto local de ±5 s):** r = 0,65 / 0,74 / 0,74 con el efecto real (viejo:
  0,59 / 0,60 / 0,60), con la escala correcta (pendiente 0,9–1,1; el viejo predecía efectos 1,4–1,7
  veces más grandes). El acierto de signo en los cambios > 5 m no mejora: 72–78 % (viejo 75–76 %).
- **Costo:** la mirada de un paso completa (104 verdes × 11 opciones = 1.144 escenarios) tarda
  **0,5 s por pulso** en una unión de sub-redes, y coincide con la simulación de la red entera
  (r = 0,99995).
- **Lo que no mejora:** la demora de la red a 2–3 pulsos (error 5,1 % / 6,4 %) es algo peor que repetir
  la del pulso anterior (4,6 % / 5,3 %). Además, la dispersión entre copias es chica en metros
  (0,7 m de media), aunque sí señala dónde está el error.

### Física nueva (`src/simulation/mini_physics.py`)

| Pieza | Qué hace | Antes (MiniSim) |
|---|---|---|
| Capacidad de cada movimiento | flujo de saturación por pista que admite el movimiento × factor por viraje × factor sin semáforo, por **exp(−q_p (t_c − t_f/2))** (aceptación de brecha, Siegloch/HCM) y por **exp(−t_box q_c)** (caja ocupada por un conflicto). q_p es el flujo de los movimientos que tienen prioridad sobre él según las reglas del núcleo (`other_has_priority`: calle prioritaria, la izquierda cede y regla de la derecha); t_c es la brecha crítica del núcleo por viraje. Los flujos son una media móvil de lo que despachó cada movimiento. Con semáforo, la misma regla da las izquierdas permisivas | percentil 95 de los cruces observados, igual con o sin semáforo |
| Colas con espacio | **link transmission model** (Yperman): cada calle recibe como máximo su almacenamiento a atasco menos los vehículos que tiene, y el espacio que se libera abajo tarda L/w en llegar a la entrada (onda hacia atrás). Si la calle de salida está llena, el movimiento espera en su línea y la cola sube de cruce en cruce | espacio libre instantáneo |
| Tiempo de viaje por calle | ley de Little en entrenamiento (vehículos en marcha / flujo de entrada), contraído al tiempo libre; la cola lo acorta | 0,9 × velocidad máxima |
| Semáforo | `green_timeline_fast`: intervalos del ciclo rasterizados por paso (0,04–0,09 ms por controlador, unas 4 veces más rápido; mismo resultado en 2.080 casos con planes al azar) | sub-pasos de 0,2 s |
| Sub-redes | la misma simulación corre una sub-red con entradas y capacidad de recepción tomadas de una corrida base (`Boundary`); `Lookahead` arma todas las copias verde × opción como una unión disjunta | — |

Calibración por búsqueda de coordenadas sobre 12 episodios de entrenamiento (error medio de ocupación a
1–2 pulsos: 8,71 m con los valores iniciales y 8,24 m calibrado). Valores: saturación 1.317 veh/h por pista
(0,8 × la medida, porque la descarga real en el simulador es más lenta que el flujo saturado ideal),
× 0,7 sin semáforo, brecha crítica × 1,3 (≈ 6,8 s para seguir), t_box 1,5 s, media de flujos 3 s,
onda hacia atrás 8 m/s y 7 m por vehículo a atasco. Varios valores quedaron en el borde de la grilla
(saturación, brecha), con mejoras ya menores a 0,05 m: se dejó ahí. En el error total, la brecha
crítica mueve 0,1–0,3 m y la caja ocupada menos de 0,05 m; lo que más pesa es la saturación sin
semáforo, el tiempo de viaje por calle y la onda hacia atrás.

Datos: a los 6 episodios de entrenamiento originales se sumaron 42 más con el mismo protocolo
(semillas 107–148, `build/turning-extra/`, 13–55 s cada uno). La evaluación usa solo los 6 de prueba
(201–206) y sus escenarios paralelos.

### Corrección aprendida (`src/ai/predictor.py`)

- **Qué predice:** por calle-sentido y horizonte h = 1, 2, 3, el residuo (real − física) de los metros
  detenidos y en marcha, y la probabilidad de desborde en el pulso.
- **Entradas (36):** geometría y tipo del cruce de llegada (semáforo, calle prioritaria o secundaria,
  sin control, rotonda, borde), estado observado (metros y vehículos detenidos y en marcha, cola, espacio
  libre, tendencia del último pulso, flujos de entrada, salida y cruce, demanda y sumidero en memoria),
  vecinos (ocupación aguas arriba pesada por la matriz de virajes, llenado aguas abajo) y la predicción
  física de esa calle (metros, cambio, desborde y verde efectivo medio de sus movimientos). Solo la
  predicción física de la propia calle cambia con la opción evaluada: por eso la mirada de un paso cuesta
  una corrida de la unión más una pasada de la red.
- **Red:** MLP 36 → 128 → 128 → 3, pérdida de Huber (escala 20 m) más entropía cruzada del desborde.
  Cinco copias por horizonte, cada una con semilla distinta y episodios remuestreados (bagging);
  ~830.000 filas por horizonte, 25 épocas, ~8 min por horizonte con 2 hilos.
- **No usa la percepción de grafo de `TrafficNet`.** Todavía no existe el constructor de `GraphObs` desde
  Rust, y unas pocas agregaciones fijas de vecinos ya rinden. Queda como mejora: un codificador de grafo
  compartido con la decisora.
- **Interfaz:** `GreyBoxEnsemble` (subclase de `PredictorEnsemble`) implementa
  `predict(obs, cambio_de_verdes)`. Supone que el `GraphObs` se armó de la misma red, con verdes =
  (controlador, etapa) en orden y aristas = calles en el orden de `Topology` o mapeadas con `edge_dir`
  (para el `ObsBuilder` de `src/ai/obs.py`, que apareció en paralelo; esa combinación solo se probó
  en una corrida de humo). También ofrece `bind(...)` por pulso,
  `predict_dirs` (por calle, 1–3 pulsos) y `consequence_tensor`, la mirada de un paso vectorizada
  [G, 11, 3] que `consequence_features` usa automáticamente.

### Precisión en episodios de prueba

Ocupación por calle (metros detenidos + en marcha; 913 calles con almacenamiento). Formato: error medio
(m) / R². «Con desborde» son las calles que desbordaron en ese pulso (5 %).

| Pulsos | Variante | Todas | Accesos semaforizados | Con desborde | r del cambio (todas) |
|---|---|---|---|---|---|
| 1 | persistencia | 8,68 / 0,920 | 19,9 / 0,867 | 16,2 / 0,955 | — |
| 1 | mini simulador viejo | 9,76 / 0,811 | 17,9 / 0,873 | 33,1 / 0,768 | 0,35 |
| 1 | física nueva | 7,74 / 0,925 | 15,3 / 0,906 | 23,6 / 0,912 | 0,55 |
| 1 | **física + corrección** | **6,47 / 0,964** | **13,1 / 0,944** | **13,6 / 0,970** | **0,74** |
| 2 | persistencia | 8,99 / 0,913 | 20,4 / 0,855 | 17,5 / 0,938 | — |
| 2 | mini simulador viejo | 10,05 / 0,767 | 18,4 / 0,844 | 37,7 / 0,695 | 0,31 |
| 2 | física nueva | 8,42 / 0,890 | 16,7 / 0,871 | 31,0 / 0,807 | 0,46 |
| 2 | **física + corrección** | **6,82 / 0,957** | **13,6 / 0,937** | **16,3 / 0,946** | **0,71** |
| 3 | persistencia | 9,29 / 0,905 | 20,8 / 0,846 | 19,1 / 0,923 | — |
| 3 | mini simulador viejo | 10,11 / 0,754 | 18,6 / 0,830 | 39,9 / 0,646 | 0,31 |
| 3 | física nueva | 9,04 / 0,858 | 17,8 / 0,823 | 37,9 / 0,677 | 0,42 |
| 3 | **física + corrección** | **6,96 / 0,953** | **13,9 / 0,933** | **17,9 / 0,933** | **0,72** |

![Error de ocupación por variante y horizonte](img/06-predictora-error.png)

Por tipo de cruce a 1 pulso (error medio, m; persistencia / viejo / física / física + corrección):
semáforo 19,9 / 17,9 / 15,3 / 13,1; calle prioritaria 9,9 / 12,0 / 8,8 / 7,4; calle secundaria 5,5 / 7,4 /
6,0 / 4,7; sin control 4,0 / 4,3 / 3,7 / 3,3; borde 6,7 / 7,7 / 6,4 / 5,0. La física nueva arregló sobre
todo las calles prioritarias, que eran el mayor punto débil del viejo. En las secundarias todavía queda
peor que la persistencia; la corrección lo compensa.

**Desborde** (calles con cruce de llegada; tasa base 5 %; umbrales ajustados en entrenamiento):

| Pulsos | Persistencia F1 (prec./sens.) | Viejo | Física nueva | Física + corrección |
|---|---|---|---|---|
| 1 | 0,75 (0,75 / 0,75) | 0,69 (0,64 / 0,74) | 0,70 (0,63 / 0,78) | **0,82 (0,82 / 0,83)** |
| 2 | 0,71 | 0,45 | 0,58 | **0,77** |
| 3 | 0,68 | 0,42 | 0,55 | **0,76** |

**Demora de la red en el pulso** (física con coeficientes ajustados en entrenamiento; la corrección no
la toca): error 2,2 % / 5,1 % / 6,4 % (R² 0,88 / 0,25 / −0,21). El viejo daba 2,4 % / 15 % / 21 %, y
repetir la demora del pulso anterior da 3,2 % / 4,6 % / 5,3 %. A 2–3 pulsos la física ya no deriva como
antes, pero tampoco le gana a la persistencia. Si la decisora o el crítico necesitan la demora, conviene
una cabeza aprendida de demora por acceso.

**Incertidumbre:** la dispersión entre las 5 copias correlaciona r = 0,53–0,55 con el error absoluto.
En el 10 % de calles con más dispersión el error medio es 27–30 m, contra 4,2–4,4 m en el resto. Sirve
para ordenar dónde confiar, pero en metros está subestimada (0,7 m de media contra 6,5 m de error): hay
que leerla como un índice, no como un intervalo.

### Escenarios paralelos (efecto local)

Los mismos 144 cambios de ±5 s de la sección 3c: Δ ocupación en las calles que entran y salen del nodo
cambiado (664 calles-cambio), contra la media de 4 futuros re-sembrados.

| Pulsos | Variante | r | r con \|Δ\| > 5 m | Signo con \|Δ\| > 5 m | Pendiente real ~ predicho | \|Δ\| predicho medio (real) |
|---|---|---|---|---|---|---|
| 1 | viejo | 0,59 | 0,63 | 75 % (n = 294) | 0,71 | 6,4 m (8,6) |
| 1 | física nueva | 0,63 | 0,67 | 72 % | 0,79 | 6,0 m |
| 1 | física + corrección | **0,65** | **0,68** | 72 % | **0,91** | 4,6 m |
| 2 | viejo | 0,60 | 0,65 | 76 % (n = 348) | 0,59 | 11,3 m (11,8) |
| 2 | física nueva | 0,66 | 0,72 | 77 % | 0,68 | 10,6 m |
| 2 | física + corrección | **0,74** | **0,77** | **78 %** | **0,93** | 7,9 m |
| 3 | viejo | 0,60 | 0,62 | 76 % (n = 359) | 0,59 | 11,9 m (12,9) |
| 3 | física nueva | 0,68 | 0,69 | 76 % | 0,71 | 11,0 m |
| 3 | física + corrección | **0,74** | **0,75** | 76 % | **1,07** | 7,6 m |

![Δ ocupación local predicho contra real, 1 pulso](img/06-predictora-escenarios.png)

Una parte del «real» es caos: con 4 futuros, el ruido por calle es ≈ 5,5 / √4 ≈ 2,8 m, así que r ≈ 0,75
está cerca del techo que permite esta medición. El signo se queda en ≈ 75 %: los errores de signo están
casi todos en efectos de 5–10 m, del orden del ruido.

**Mirada de un paso por sub-red.** Para cada verde y opción se simula solo la vecindad de 1 salto del
nodo, con las entradas y la capacidad de recepción de la frontera tomadas de la corrida base. La copia
con Δ = 0 reproduce la corrida completa exactamente en el interior (test). Para los 144 cambios, el
Δ de metros detenidos del nodo calculado así contra la red completa da r = 0,99995, con una diferencia
media de 0,04 m sobre 6,1 m de efecto.

### Tiempo (máquina con la CMA-ES corriendo, torch 4 hilos)

| Paso | Tiempo |
|---|---|
| Armar el estado y la corrida física base de 1 pulso (red completa, 2.071 movimientos) | 0,06–0,16 s |
| Corrección de toda la red (5 copias) | 6 ms |
| Mirada de un paso: 104 verdes × 11 opciones = 1.144 copias (24.244 movimientos, 17.666 calles en la unión) + corrección | **0,51 s por pulso** |
| Armar la unión (una vez por red) | 0,16 s |

Cabe en el presupuesto de ≲ 1 s por pulso, del orden del propio pulso de Rust (≈ 0,6–1,1 s).

### Lectura: ¿sirve para la decisora?

- **Sí, como predictora de estado a 1–3 pulsos.** Es la primera variante que le gana claramente a la
  persistencia en todos los grupos (todas las calles, semáforos y desborde) y no se degrada con el
  horizonte. La red puede usarla como entrada del estado futuro.
- **Como mirada de un paso por opción, es usable con cautela.** Ordena bien el efecto local (r ≈ 0,65
  a 1 pulso y ≈ 0,74 a 2–3) y ya tiene la escala correcta, pero el signo sigue en ≈ 72–78 % y el efecto
  de una opción a 1 pulso es chico frente al ruido (la sección 3c y el mérito local de la sección 6 dicen
  lo mismo). Conviene darle a la decisora las consecuencias a 2 pulsos (corre igual, con el doble de
  tiempo) y la incertidumbre de las copias, y seguir entrenando la decisora en el simulador real (ES),
  como estaba previsto, para que no explote los errores de la predictora.
- **No sirve para la demora global.** La demora del pulso no mejora a la persistencia a 2–3 pulsos.
  El crítico debe salir del simulador real, no de la predictora.

### Limitaciones

- Una red (Aguirre), demanda estática, 48 episodios de entrenamiento con el mismo protocolo (planes que
  se mueven ±5 s). Con otra ciudad hay que recalibrar el tiempo de viaje por calle (sale del historial)
  y comprobar la generalidad de la corrección (A18). Las entradas son físicas, pero el tipo de cruce y los
  tamaños se aprendieron en una sola red.
- La corrección por horizonte no es recursiva (h = 3 corrige la física a 3 pulsos, no la predicción
  corregida a 2).
- La dispersión del conjunto está subestimada en metros.
- La pista compartida no se modela como fila FIFO: un movimiento bloqueado no frena a los otros de su
  pista (hoy lo absorbe la corrección).
- No hizo falta tocar Rust. Lo único que faltaría del núcleo para una física más fiel es la demora por
  acceso de cada pulso (`approach_stats` ya la acumula) en los snapshots, para aprender una cabeza de
  demora.

### Reproducir

```
PYTHONPATH=build/core-dev .venv/bin/python predictor_study.py calibrate   # build/predictor/calibration.json
PYTHONPATH=build/core-dev .venv/bin/python predictor_study.py dataset     # física desde cada pulso
PYTHONPATH=build/core-dev .venv/bin/python predictor_study.py train       # build/predictor/residual.pt
PYTHONPATH=build/core-dev .venv/bin/python predictor_study.py evaluate    # results/predictor-study-aguirre.json
python3 predictor_study.py plots
```

Los episodios extra salen de `turning_study.run_episode((semilla, "train"))` con `OUT = build/turning-extra`.
Tests: `tests/test_turning.py` (semáforo rápido igual al lento, pares de prioridad del núcleo,
conservación y efecto de la brecha, calle llena que bloquea aguas arriba, sub-red exacta con Δ = 0) y
`tests/test_ai_predictor.py` (tipos de cruce, features, predicción por calle y dispersión, tensor de
consecuencias, interfaz `Predictor`).
