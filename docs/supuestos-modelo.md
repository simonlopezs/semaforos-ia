# Supuestos del modelo

Lo que entendemos del problema y de lo que sale la arquitectura del sistema
(simulador y control de semáforos). Cada supuesto termina en parámetros
bien definidos; el peso o la prioridad de cada uno se decide después.

Estado: en conversación con Simón desde el 09-12-2026. Ningún supuesto está
implementado todavía, salvo donde dice «Hoy».

---

## Principio general. Todo parámetro de conductor o vehículo es una distribución

Ningún parámetro de comportamiento (ruta, distancias, reacción, impulsividad)
ni de tamaño es un número fijo: cada vehículo saca sus valores de una
función de probabilidad al entrar a la simulación. Así se «perilla» la
población, no un conductor promedio.

1. **Tipos de conductor como mezcla.** La población es una mezcla de tipos
   (p. ej. normal, impulsivo, cauteloso, distraído) con su proporción como
   perilla. Cada tipo define la distribución de cada parámetro (media y
   dispersión).
2. **Parámetros correlacionados.** Un impulsivo deja menos distancia,
   reacciona más rápido y se pasa más amarillas: dentro de un tipo, los
   parámetros se sacan juntos (correlacionados), no por separado. Así no
   aparecen combinaciones absurdas, como un conductor pegadísimo y lentísimo.
3. **Rasgo frente a estado.** Algunas cosas son del conductor y no cambian
   en el viaje (impulsividad, distancia que deja, uso de navegador). Otras
   son momentáneas: el celular no distrae todo el viaje, sino a ratos. Para
   esas, la perilla es la probabilidad de estar distraído en un momento dado
   (p. ej. al detenerse en rojo) y cuánto dura.
4. **Reproducible.** Misma semilla, misma población; otra semilla, otra
   muestra de la misma distribución. Los resultados se dan como media ±
   dispersión sobre varias semillas.
5. **Se calibra con lo observable.** Las distribuciones no se miden
   directamente; se ajustan hasta que la simulación reproduzca lo que sí se
   mide en video y conteos: autos por cuadra en un taco, tiempo perdido al
   inicio del verde, vehículos por segundo de verde, velocidades.

**Hoy:** existe una «impulsividad» por conductor (0–1) con cinco perfiles
(cauteloso a temerario) de la que se derivan todos los demás parámetros con
fórmulas fijas y algo de ruido. Es una sola perilla acoplada; no hay estados
momentáneos ni proporciones de tipos configurables.

---

## Supuesto 1. Cada vehículo tiene un destino y decide su ruta en cada cruce

- Un destino por vehículo. Un viaje con paradas son viajes encadenados
  (llega, espera X, parte una ruta nueva); para la red, un auto estacionado
  no existe. La matriz EOD ya trae los viajes así.
- La ruta no está fija: en cada cruce el vehículo vuelve a decidir por dónde
  seguir hacia su destino.
- La regla de decisión depende del perfil del conductor, en proporciones
  configurables:

| perfil | regla |
|---|---|
| navegador | Waze / Google Maps: ruta más rápida con la congestión actual |
| apegado al plan | sigue la ruta inicial aunque esté congestionada |
| errático | elige con algo de azar o por gusto, a veces peor |

**Parámetros:** fracción de cada perfil (suman 1).

**Definido (09-12-2026):**
- El navegador usa el tiempo de cada tramo promediado en los últimos
  minutos (perilla, ~3 min), como el Waze real, que va atrasado.
- Umbral mixto: cambia de ruta solo si la nueva ahorra más de X % y más de
  Y s (perillas; partida 10 % y 30 s).
- Escala: solo dentro del recorte. Los que pasan de largo entran y salen por
  los puntos de borde de la matriz de cordón.
- Proporción inicial de perfiles: 20 % navegador, 70 % apegado al plan,
  10 % errático.

**Implementado (09-12-2026, `route_choice.py`):** cada vehículo sale con la
ruta más rápida sin tráfico y recibe un perfil en las proporciones de
`SimulationConfig.route_profile_shares`. Decide el cruce siguiente al entrar
a cada calle (necesita tiempo para elegir pista). El navegador ve el tiempo
de cada tramo promediado en `route_info_window_s` y actualizado cada
`route_refresh_s`; un tramo bloqueado cuenta al menos lo que lleva el auto
más antiguo en él. Primera medición en Aguirre (15 min de punta): los
desvíos bajan la demora por viaje de 113 a 88 s, pero suben los bloqueos de
cola de 5.900 a 8.300 s, porque los navegadores llenan las alternativas.

**Consecuencia:** el semáforo no solo despacha colas, también mueve la
demanda (más verde atrae a los navegadores). Todo control se evalúa con
este comportamiento activo.

---

## Supuesto 2. El tamaño de vehículos y tramos es la materia prima de la congestión

### Vehículos: modelo en dos niveles

1. **Clase:** distribución por categorías (los porcentajes), que puede
   variar por tipo de viaje (urbano / interurbano), hora y calle.
2. **Largo dentro de la clase:** distribución con media y desviación por
   clase (normal truncada o lognormal).

Algunas clases son en realidad varias: «auto» mezcla citycar (~3,7 m), sedán
(~4,5 m) y camioneta o SUV (~5,2 m); «camión» mezcla rígido (8–12 m) y
semirremolque (16–18,5 m). Se modelan como subclases o como una mezcla de
dos campanas.

**Datos para calibrar:** parque vehicular de la región de Coquimbo (INE),
conteos clasificados de la concesión de la Ruta 5, largos de los modelos
más vendidos en Chile.

**Hoy:** 5 clases (moto 2,2 m, auto 4,5 m, furgón 5,5 m, bus 12 m, camión
16,5 m), ±5 % uniforme; mezcla urbana 82/10/5/3 (auto/moto/furgón/camión),
interurbana con 25 % de pesados según el mes.

### Tramos

Lo que importa de cada tramo es **cuántos vehículos caben** entre la línea
de detención y el cruce anterior: define cuándo una cola bloquea el cruce
de atrás. Largo y pistas vienen de OSM; las pistas de los tramos clave se
verifican en terreno (docs/plan-conteos.md). Ancho de pista: 3,5 m fijo.

---

## Supuesto 2b. Espacio con el vehículo de adelante y motos entre pistas

### Distancias, separadas en tres perillas

| parámetro | qué es | referencia Chile |
|---|---|---|
| distancia detenido (m) | parachoque a parachoque en un taco | 0,5–1 m («pegadísimos») |
| separación en marcha (s) | tiempo al de adelante | por calibrar |
| arranque | qué tan rápido arranca cuando se abre el espacio | por calibrar |

Cada uno con su distribución, y no derivados de la impulsividad.

**Datos para calibrar (video):** vehículos por cuadra en un taco, y
vehículos que pasan por segundo de verde.

**Hoy:** todo sale de la impulsividad; un conductor normal queda a ~2,1 m
detenido, uno agresivo a ~1,3–1,6 m.

### Motos entre pistas

- La fracción de motos que filtra es una perilla.
- Las que filtran no ocupan espacio en la cola: avanzan por un carril
  virtual entre pistas hasta la línea de detención y salen primero con el
  verde.
- Las demás se comportan como un vehículo más de la cola.
- No se simula el paso físico entre autos (más complejo y aporta poco para
  medir congestión).

**Hoy:** la moto hace cola como un auto chico.

---

## Supuesto 3. Tiempos de reacción

El retardo de reacción es lo que vuelve inestable al tráfico denso: con ~1 s
de reacción, cada conductor frena algo más fuerte que el de adelante, la
perturbación crece hacia atrás y aparecen olas de para-y-sigue («tacos
fantasma»). Sin retardo, las ondas se amortiguan y el simulador subestima
la congestión cerca de la capacidad.

| parámetro | qué es | hoy |
|---|---|---|
| retardo de arranque al verde (1.º de la fila) | reacción al cambio de luz | 0,3–1,5 s, sin distraídos |
| retardo de arranque en cola | reacción al moverse el de adelante | el mismo valor |
| reacción a la amarilla | demora entre ver la amarilla y empezar a frenar | 0 s (frena al instante) |
| reacción en marcha | demora en responder al de adelante | 0 s (IDM instantáneo) |
| fracción de distraídos | conductores con retardo largo (celular, 3–4 s) | no existe |

Cada uno con su distribución, sin colgar de la impulsividad.

**Hoy:** el arranque en cola ya se encadena (la onda de arranque recorre la
fila); el tiempo de reacción a la amarilla solo entra en el cálculo de si
alcanza a frenar.

**Datos para calibrar (video):** tiempo perdido al inicio del verde (segundos
hasta que pasa el primer vehículo) e intervalo entre vehículos al descargar
la cola (la norma ronda 2 s por vehículo).

---

# Iteración 1: qué entra y qué no

Primera iteración lo más simple posible, solo con las variables que más
pesan. Lo descartado queda anotado para iteraciones siguientes.

| # | consideración | decisión iteración 1 |
|---|---|---|
| 1 | Variación de la demanda en el tiempo | **Escenario estático de máxima congestión**: demanda constante al nivel de la punta más crítica (punta mañana laboral). Sin variación dentro del episodio. Día completo, valle y temporada: iteraciones siguientes. *Implementado:* `EnvSpec(demand="eod", demand_options={"static": True})` fija la demanda en la hora más cargada (Aguirre: 7:00–8:00, 14.398 veh/h). |
| 2 | Peatones | **Descartado.** Sin peatones ni verde peatonal mínimo. Riesgo anotado: el control puede aprender verdes cortos que en la calle no son legales; se revisa antes de llevarlo a terreno. |
| 3 | Transporte público | **Detenciones aleatorias.** Una fracción de los vehículos (colectivos, buses) se detiene en la pista derecha con cierta probabilidad por cuadra y durante un tiempo aleatorio. Perillas: fracción de vehículos que se detienen, probabilidad por cuadra, distribución de la duración. Sin rutas ni paradas reales. |
| 4 | Fricción lateral (estacionar, doble fila, carga) | **Mismo mecanismo que el punto 3**: detenciones aleatorias en la pista derecha, con su propia frecuencia y duración por tipo de calle. |
| 5 | Capacidad real por movimiento | **Emergente y calibrada**: sale del comportamiento de los conductores (supuestos 2b y 3); sus perillas se ajustan hasta reproducir valores de referencia (~1.800–2.000 veh/h por pista recta, menos en virajes). Sin pendiente. Lluvia descartada también en iteraciones siguientes: en La Serena casi no llueve. *Medido (`python -m src.simulation.capacity`, cruce aislado saturado, todos derecho):* solo autos 1.834 veh/h/pista (1.987 sin distraídos), tiempo perdido al inicio del verde 2,8 s; con la mezcla real 1.646. Ya dentro de la referencia sin ajustar perillas. |
| 6 | Incidentes (choques, obras, semáforo apagado) | **Descartado.** Las detenciones de los puntos 3 y 4 ya meten algo de perturbación; los incidentes grandes entran cuando se pruebe la robustez. |
| 7 | Cruces sin semáforo y rotondas | **Como están hoy**: simulados con sus reglas de preferencia (ceda el paso, pare, rotonda); forman parte del tráfico pero no son controlables. |
| 8 | Qué puede ver el sistema (sensores) | **Información perfecta**: el control conoce todo lo que sabe la simulación (posición, velocidad, ruta y destino de cada vehículo). Sirve para medir el techo de lo alcanzable; para llevarlo a la calle habrá que restringirlo a sensores reales (cámaras, espiras, GPS) en una iteración siguiente. **Reemplazado el 09/10-12-2026** por la sección «Contrato del entorno» (pulso central, ±5 s por verde; sensores al final). |
| 9 | Qué puede hacer el control (acciones) | **Elegir la etapa en verde cada pocos segundos (~5 s)** en cada cruce. El controlador sigue imponiendo amarillo, todo rojo y verdes mínimo y máximo, así que ninguna acción produce una señal insegura. **Reemplazado el 09/10-12-2026** por la sección «Contrato del entorno» (pulso central, ±5 s por verde; sensores al final). |
| 10 | Qué se optimiza (objetivo) | **Travel Time Index (TTI) de la red**, en dos versiones que se reportan siempre: **B** `tti_total` = Σ tiempo real ÷ Σ tiempo óptimo (cada viaje pesa según su tiempo óptimo; equivale a minimizar la demora total) y **A** `tti_mean` = promedio simple de real ÷ óptimo (cada viaje pesa igual). Cuál optimiza la red se decide al ver resultados. Tiempo óptimo = ruta más rápida sin otros autos. El reloj parte cuando el auto quiere salir (incluye la espera para entrar) y los viajes no terminados cuentan con su tiempo hasta el final. **La demanda nunca se descarta** (10-12-2026): lo que excede la cola física de entrada (50) espera en una cola virtual y su espera sigue contando, así que tapar entradas no mejora la métrica (núcleo Rust; Python, congelado, aún descarta). Para entrenar se premia en cada paso la demora acumulada (real − ideal), cuya suma es el mismo objetivo. El PTI (percentil 95 de real ÷ óptimo) solo se reporta, para vigilar los viajes pésimos. |
| 11 | Borde del mapa / zona simulada | **Recorte Aguirre / Ruta 5** (2×2 km, 44 grupos de semáforos, demanda EOD con matriz de cordón). Cómo cuenta la espera para entrar se define con el objetivo (punto 10). |
| 12 | Escala y horizonte de las decisiones | **Jerárquico, dos niveles**: un nivel de red, cada pocos minutos, ve toda la zona y fija metas o prioridades por corredor; un nivel de cruce, cada ~5 s, decide las fases de cada semáforo respetando esas metas. Los dos persiguen el TTI de la red. **Reemplazado el 09/10-12-2026** por la sección «Contrato del entorno» (pulso central, ±5 s por verde; sensores al final). |
| 13 | Robustez frente a los parámetros | **Variar parámetros por episodio**: en cada episodio se vuelven a sortear las perillas de la población (fracción de distraídos, distancias, % de motos, demanda ±10–20 %) dentro de rangos razonables, para que la red no dependa de una sola calibración. |
| 14 | Explicabilidad y respaldo | **Solo límites duros** del controlador (amarillo, todo rojo, verdes mínimo y máximo). La explicabilidad y la vuelta al plan fijo se diseñan cuando haya una red que funcione. |
| 15 | Cómputo | **Acelerar el simulador primero**: perfilar y optimizar (PyPy, partes críticas compiladas) con meta de 30–50× tiempo real antes de entrenar. |

## Definiciones para implementar (09-12-2026)

- **Vehículos (supuesto 2): subclases explícitas.** Moto, citycar (~3,7 m),
  sedán (~4,5 m), camioneta/SUV (~5,2 m), furgón, bus, camión rígido
  (8–12 m) y semirremolque (16–18,5 m). Proporciones como perillas; largo
  con distribución normal dentro de cada subclase.
- **Conductores (principio general): tres tipos de rasgo**, normal /
  impulsivo / cauteloso (60/25/15 de partida), cada uno con sus
  distribuciones de distancia detenido, separación en marcha, retardo de
  arranque y conducta ante la amarilla. La distracción por celular es un
  estado momentáneo que le puede tocar a cualquiera al detenerse en rojo.
- **Reacción (supuesto 3): solo arranque y amarilla.** Retardo al arrancar
  (ya existe, ahora con distribución propia) y retardo antes de empezar a
  frenar con la amarilla. El seguimiento en marcha sigue instantáneo: sin
  olas de para-y-sigue en esta iteración.

**Implementado (09-12-2026, `population.py` y `SimulationConfig`):**
- Subclases de vehículo con largo normal truncado (`vehicle_subclasses`).
- Tipos de conductor normal / impulsivo / cauteloso (`driver_types`), con
  distancia detenido, separación en marcha, retardo de arranque y reacción a
  la amarilla propios de cada conductor.
- Distracción en rojo: `distraction_prob` (15 %) por detención, con un
  retardo extra lognormal de mediana 2,5 s.
- Reacción a la amarilla: el que decide detenerse empieza a frenar tras su
  `yellow_reaction_s`.
- Detenciones en la pista derecha (puntos 3 y 4): una fracción de cada clase
  hace paradas (`stopper_share`: colectivos 5 % de los autos, 50 % de los
  buses, 20 % de los furgones) con un 30 % de probabilidad por calle,
  ~20 s; además, cualquiera con un 1 % por calle, ~30 s (estacionar, doble
  fila).
- Motos que filtran (`moto_filter_share`, 60 %): con un auto lento a menos
  de 25 m adelante, avanzan entre pistas a 4 m/s hasta la línea de
  detención, sin ocupar lugar en la cola; nadie las sigue mientras filtran.
- La red de seguridad contra solapamientos actúa bajo 0,2 m (antes 1 m), por
  debajo de la distancia mínima en taco (0,3 m).

## Contrato del entorno (antes de la arquitectura, 09-12-2026)

Interfaz entre el simulador y cualquier controlador (la red o los de referencia). No
dice cómo piensa la red por dentro.

| Punto | Decisión |
|---|---|
| Sensores | **Se define al final** (Simón, 09-12-2026): todo lo que tiene que ver con llevarlo a la realidad (sensores, alcance, ruido, caídas) se parametriza cuando haya un modelo estudiado. Mientras tanto, lo que ve la red se define junto con la arquitectura, sin restringirlo a sensores reales. |
| Acción | **Un solo nivel central por pulso** (reemplaza los dos niveles del punto 12). Cada pulso, la central cambia **solo los verdes de cada etapa de todos los semáforos a la vez**; nada de ciclo ni desfase como decisión (el ciclo es la suma de verdes + amarillo + todo rojo; la coordinación queda implícita en la decisión conjunta). Orden de etapas fijo; dentro del pulso el plan se ejecuta fijo, sin ajuste local. El plan nuevo entra al terminar el ciclo en curso. |
| Límite de cambio | **Acción = cambio entero en segundos por verde, entre −5 y +5 s por pulso** (11 opciones por verde; p. ej. A +1, B +3, F +5, G −4), decidido para cada verde de cada semáforo a la vez. Así cada semáforo se mueve distinto en cada pulso y la suavidad queda garantizada. La suavidad es restricción de diseño (09-12-2026, Simón): el conductor en la fila se acostumbra al ritmo del semáforo y un corte brusco del verde puede provocar accidentes; además filtra el ruido de los sensores y evita que los navegadores cambien de ruta en masa. El plan parte del fijo actual (o Webster) y la red lo corrige. Como la acción es relativa, la red ve también los verdes vigentes. |
| Largo del pulso | **Parámetro de arquitectura** (1–10 min). La prueba con regla simple apunta a 3–5 min. |
| Episodios | **1 h de punta con 15 min previos** de calentamiento con plan fijo, igual que la comparación de controles (~16 s por episodio en Rust). |
| Límites duros | **Verde mínimo 5 s, máximo 60 s**; amarillo y todo rojo como en el plan actual. |

### Prueba de pulsos con regla simple (09-12-2026)

Esquema por pulso: cada T minutos una central fija a la vez, en todos los nodos, los **verdes por etapa**
(orden de etapas fijo; el ciclo sale de la suma de verdes + amarillo + todo rojo; sin desfase). Dentro del pulso
el plan corre fijo. Cada nodo adopta el plan nuevo al terminar su ciclo en curso (`Core.set_plan`, regla en
`docs/nucleo-rust.md`). Regla de la central (`PulseWebsterPolicy`): Webster con los flujos por etapa del pulso
anterior, ciclo común 60–120 s, verdes acotados a 5–60 s; el primer pulso corre el plan fijo de la red.
Motor Rust, Aguirre, punta estática, warm-up 900 s + 3.600 s, 5 semillas, media ± sd. Archivos:
`results/controls-la-serena-aguirre-ruta5-rust-g5-60.json` (controles de referencia con verdes 5–60) y
`results/pulse-webster-aguirre-rust.json`.

| control | demora/viaje s | demora total veh-h | TTI A | TTI B | PTI | desborde s | espera entrada veh-h | viajes | detenc./viaje | cambios etapa | vs fixed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed | 251,8 ± 6,1 | 1177 ± 30 | 5,63 ± 0,16 | 5,53 ± 0,09 | 9,10 ± 0,43 | 44278 ± 3618 | 179,8 ± 23,7 | 8243 ± 114 | 8,7 ± 0,4 | 6500 | 0 % |
| webster (5–60) | 239,5 ± 3,8 | 1261 ± 24 | 5,59 ± 0,19 | 5,52 ± 0,12 | 9,33 ± 0,47 | 57420 ± 2159 | 188,7 ± 25,5 | 8333 ± 285 | 8,6 ± 0,2 | 7800 | -4,9 % |
| actuated (5–60) | 239,4 ± 3,7 | 1215 ± 39 | 5,70 ± 0,16 | 5,50 ± 0,13 | 9,94 ± 0,50 | 54150 ± 2358 | 186,7 ± 13,3 | 8296 ± 272 | 7,5 ± 0,3 | 7745 | -4,9 % |
| max_pressure (5–60) | 242,6 ± 7,3 | 1371 ± 30 | 6,05 ± 0,18 | 5,85 ± 0,14 | 9,73 ± 0,60 | 62455 ± 2992 | 169,8 ± 22,1 | 7304 ± 213 | 10,3 ± 0,4 | 9325 | -3,7 % |
| pulso 60 s | 243,9 ± 7,0 | 1281 ± 35 | 5,78 ± 0,10 | 5,58 ± 0,10 | 9,67 ± 0,17 | 58105 ± 1972 | 166,8 ± 8,5 | 8054 ± 314 | 8,4 ± 0,4 | 6620 | -3,1 % |
| pulso 180 s | 236,3 ± 6,0 | 1308 ± 16 | 5,64 ± 0,13 | 5,55 ± 0,08 | 9,16 ± 0,31 | 60070 ± 2607 | 168,3 ± 15,7 | 8108 ± 141 | 8,9 ± 0,2 | 7361 | -6,2 % |
| pulso 300 s | 238,9 ± 3,4 | 1297 ± 28 | 5,70 ± 0,13 | 5,57 ± 0,09 | 9,37 ± 0,64 | 58956 ± 2808 | 179,6 ± 16,3 | 8115 ± 220 | 8,8 ± 0,4 | 7589 | -5,1 % |
| pulso 600 s | 244,6 ± 7,0 | 1306 ± 36 | 5,61 ± 0,17 | 5,53 ± 0,14 | 9,09 ± 0,43 | 58886 ± 4454 | 171,0 ± 19,1 | 8305 ± 125 | 8,8 ± 0,3 | 7589 | -2,9 % |

Lectura: la demora por viaje mejora 3–6 % con cualquier pulso, pero **todas las demás medidas quedan dentro del
ruido** (TTI A y B, PTI, viajes, espera de entrada), la demora total sube (1.180 → 1.300 veh-h, porque la demora
por viaje solo cuenta viajes terminados) y el desborde crece ~30 %. El mejor es 180 s (-6,2 %), seguido de 300 s,
pero la diferencia entre pulsos (≈ 8 s) es del orden de una desviación entre semillas: no se puede afirmar que uno
rinde mejor. Con 60 s el flujo medido en una ventana tan corta es ruidoso y el plan oscila; con 600 s el plan se
parece al Webster fijo y reacciona poco. Una regla de Webster por pulso no supera al Webster fijo ni al actuated;
sirve de piso para lo que debería mejorar una red con coordinación.

## Parámetros de arquitectura (lista viva)

Todo lo decidido para el entorno y la red es **valor inicial**, no definitivo: cada
parámetro se puede modificar y probar. Esta tabla es la única lista; cuando se
cambie un valor, se cambia aquí y en la configuración del código.

| # | Parámetro | Valor inicial | Rango a explorar | Origen |
|---|---|---|---|---|
| A1 | Largo del pulso | 180 s | 60–600 s | prueba con regla simple: 180–300 s rinde mejor |
| A2 | Cambio máximo por verde y pulso | ±5 s, enteros (11 opciones) | ±2 a ±8 s | suavidad para el conductor |
| A3 | Verde mínimo / máximo | 5 s / 60 s | — | límite duro |
| A4 | Amarillo / todo rojo | los del plan actual | — | límite duro |
| A5 | Momento de aplicar el cambio | al terminar el ciclo en curso | — | no cortar un verde |
| A6 | Plan de partida | plan fijo actual | fijo / Webster | la red corrige alrededor de él |
| A7 | Alcance de los sensores | se define al final | 50–150 m | aplicación real, después del modelo estudiado |
| A8 | Qué ve la red | **Base: la geometría de las filas** (premisa de Simón): por calle (arista del grafo) largo, pistas, capacidad de almacenamiento en metros, metros ocupados por detenidos y por vehículos en marcha (largos reales + espacios; motos que filtran no ocupan fila), fracción llena y su tendencia, distancia de la cola de la fila al cruce anterior; por nodo los verdes vigentes. Sin conteos crudos ni identificadores: magnitudes físicas, iguales en cualquier ciudad. El resto se define con la arquitectura. | — | diseño de la red; generalidad |
| A9 | Episodio | 15 min de calentamiento con plan fijo + 60 min controlados | — | igual que la comparación de controles |
| A10 | Objetivo de entrenamiento | demora acumulada (≡ TTI B) | TTI A | punto 10; ambos se reportan, más PTI |
| A11 | Demanda total por episodio | ×U(0,8; 1,2) sobre la punta EOD | ±10 a ±30 % | punto 13 |
| A12 | Reparto origen-destino | cada celda OD × lognormal(σ = 0,2), renormalizada al total | σ 0,1–0,3 | punto 13 |
| A13 | Población de conductores | distraídos 10–20 %; impulsivos/cautelosos ±50 % de su fracción; motos ±50 %; navegadores 10–30 %; distancias entre autos ±15 % | — | punto 13 |
| A14 | Detenciones en la orilla | probabilidad por calle y fracción de detenedores ×U(0,5; 1,5) | — | punto 13 |
| A16 | Currículo de aleatorización | rangos que parten cerca del escenario calibrado y se ensanchan a medida que la red mejora, hasta los rangos completos | ritmo de ensanche | aprendizaje más rápido y estable |
| A17 | Condiciones de los sensores | se define al final | ruido ±10–20 %, accesos caídos, alcance 50–150 m | aplicación real, después del modelo estudiado |
| A18 | Generalidad | requisito de diseño: la misma red debe funcionar en cualquier ciudad (pesos compartidos por cruce/calle, nada atado a La Serena); se entrena con recortes de La Serena y Coquimbo y se prueba en un recorte nunca visto | otras ciudades chilenas, de otros países, grillas sintéticas | Simón, 09-12-2026 |
| A19 | Matriz de virajes | por pista, con intención; memoria rápida (~10 min) + lenta; β global + ajuste por cruce | ventana, β, fracción reactiva | sección «Matriz de virajes» |
| A20 | Uso del escenario paralelo | entrenamiento (mérito) → después operación | horizonte 1–3 pulsos | sección «Matriz de virajes» |
| A21 | Sesgo inicial de la opción «0 s» | +0,5 en el logit de la opción central, aprendible (e2-c usa 0,2) (un sesgo por opción en la decisora); el resto parte en 0 | 0–1 | prior suave hacia el plan fijo; reemplaza el bono fijo `keep_bonus` (e2-b colapsó por él) |
| A22 | Arranque por imitación (DAgger-light) | maestro = plan de Webster del mundo (flujos del calentamiento); acción por verde `clip(round(objetivo − actual), −5, +5)`; 3 iteraciones con β = 1,0 → 0,75 → 0,5 (β = prob. de que el verde lo maneje el maestro en el rollout, el resto el argmax del alumno); 42 episodios por iteración en mundos aleatorizados (c ~ U(0, 1)); entropía cruzada con Adam lr 2e-3, lotes de 7 episodios desenrollados en los 20 pulsos; 60 épocas en la primera iteración y 40 en las siguientes, sobre todo lo acumulado | 2–3 iteraciones; β 1,0 → 0,5; 40–60 épocas por iteración; σ de ES 0,05 tras el arranque (e2-d) | punto de partida bueno para ES, que desde «no hacer nada» no logró salir (e2-c) |
| A23 | Frecuencia del escenario paralelo | `predictor.every_pulses` = 1 (cada pulso, comportamiento actual); con k > 1 el predictor corre cada k pulsos y en los pulsos intermedios la decisora reutiliza las últimas consecuencias calculadas (no ceros: serían una entrada fuera de distribución). Ahorra ~(k−1)/k del costo del predictor | 1–3 | ahorro de cómputo, `docs/investigacion/07-ahorro-computo.md` |
| A24 | Mérito local de E3 | demora acumulada (veh·s, `approach_stats().delay_s`) en el **anillo 1** del cruce (calles que entran y salen), horizonte **2 pulsos** con los verdes sostenidos, **K = 4** semillas comunes; mérito = ramal con la alternativa − ramal con la opción elegida | región: anillo 1 / accesos entrantes; h 1–3; K 2–8 | doc 06, sección 6 (s/r ≈ 1,6–2 con K = 4) |
| A25 | Presupuesto de ramales de E3 | por episodio **3 pulsos de decisión**; por pulso 1 ramal base + **3 grupos** de cruces lejanos (anillos 2 disjuntos y ≥ 5 saltos), un verde por cruce y por ramal; solo verdes cuya alternativa cambia el verde efectivo, en cruces con ≥ 2 etapas | 1–6 pulsos; 1–6 grupos; 3–5 saltos | costo ≈ 96 pulsos simulados por episodio |
| A26 | Estimador de ventaja de E3 | alternativa b **uniforme** sobre las 11 opciones, independiente de la elegida a: ventaja +Δ/2 para a y −Δ/2 para b, este término pesado por π(b)/q(b) = 11 π(b) (tope 3); Δ dividido por el RMS móvil del mérito (media exponencial 0,9) y recortado a ±3 | b ~ π (RLOO de 2 muestras); tope 1–5 | con b ~ π la política, muy concentrada, casi siempre elige b a ±1 s de a y el efecto se pierde en el ruido (humo 11-12-2026) |
| A27 | Actualización de E3 | solo la cabeza decisora (23.716 parámetros); Adam lr 2·10⁻⁴; PPO con recorte 0,2 y 4 pasadas por lote; + 0,1 × KL(π ‖ π_E2) − 0,003 × entropía; 14 episodios por actualización, c ~ U(0, 1); muestreo al entrenar, argmax al evaluar; parte de `runs/e2-head-long` | lr 5·10⁻⁵–10⁻³; KL 0,01–1; cabeza / todo | `docs/arquitectura-red.md`, «Entrenamiento E3» |
| A28 | Crítico de mérito local | MLP de 3 capas (ancho 64) sobre [contexto del verde (sin gradiente), opción, consecuencias] → demora local; pérdida sobre q(b) − q(a) contra Δ, Adam lr 10⁻³, 20 pasadas por lote; da la ventaja −(q(a) − Σ π q) de los verdes no ramificados con peso 0,5 **solo si su r fuera de muestra (media móvil) ≥ 0,3** | peso 0–1; umbral 0,2–0,5 | repartir el mérito sin ramificar cada verde |
| A29 | Opciones del control predictivo (MPC) | cada verde cambia **−15…+15 s en pasos de 5 s (7 opciones)** por pulso de 180 s, recortado a 5–60 s (`mpc.max_delta_s`, `mpc.step_s`); la variante `mpc-5` usa las 11 opciones −5…+5 en pasos de 1 s | ±10, ±20 s; paso 2,5–10 s | decisión del dueño 13-12-2026: ampliar la acción tras una semana en que todo lo aprendido quedó en Webster ± 2 % — **valor inicial, ajustable** |
| A30 | Objetivo robusto J | J = media(TTI B abierto) + 0,5 × (p90 − media) sobre las 10 semillas retenidas (3001–3010) de cada escenario; menor es mejor (`mpc.robust_weight`, solo para validar, no entra al controlador) | peso 0–1 | tiempo de viaje con robustez ante semillas malas (decisión del dueño 13-12-2026) — **valor inicial, ajustable** |
| A31 | Costo de desborde λ_sb del MPC | costo de una opción = demora predicha (veh·s en la región) + `lambda_sb_s` × Σ calles (rampa 0–1 de la razón de cola, de `spill_theta` = 0,6 a 1) × (vehículos en cola de la calle); λ_sb = **60 s**: un desborde completo cuesta como 60 s de demora de cada vehículo de la cola afectada | 30–180 s | que el desborde, que la demora integrada no ve a un pulso, pese del orden de un minuto de espera por vehículo — **valor inicial, ajustable** |
| A32 | Rondas de descenso por coordenadas | **2**: la ronda 1 evalúa cada verde con los demás en su valor actual; la ronda 2 vuelve a predecir con la elección de la ronda 1 en todos los demás verdes (`mpc.rounds`) | 1–4 | las decisiones de cruces vecinos se afectan entre sí — **valor inicial, ajustable** |
| A33 | Región y horizonte del MPC | región = el cruce y los nodos a **1 salto** (`mpc.hops`); horizonte **1 pulso** (`mpc.horizon_pulses`; el diagnóstico de E3 mostró que 1–3 pulsos dan igual información); la cola se muestrea cada 30 s para integrar la demora (`mpc.report_s`) | saltos 0–2; horizonte 1–3 | costo y fidelidad de la predicción local — **valor inicial, ajustable** |
| A34 | Costo del MPC con la predictora gris (`mpc.predictor = "greybox"`) | los residuos corrigen el estado **al final** del horizonte (metros detenidos y probabilidad de desborde por calle entrante al cruce), no una demora integrada; el costo es: vehículos detenidos corregidos de la región (metros detenidos ÷ 6,5 m, `fp_stopped`) × horizonte (180 s) como proxy de demora + λ_sb (A31) × P(desborde) × vehículos detenidos; en las calles de la región que no entran al cruce (sin residuos entrenados) se usa la física y la rampa de A31. `"physics"` (por defecto) conserva el costo de A31–A33. Pesos: `build/predictor/residual.pt` (ya entrenados, sin reentrenar) | — | usar el estado corregido de forma consistente, sin integrar lo que el residuo no corrige — **valor inicial, ajustable**; resultado: peor que la física (ver «Control predictivo (MPC)») |
| A35 | Escenarios de demanda que sigue el reloj (`punta-sube`, `punta-baja`) | demanda EOD por hora **sin congelar** (`static` apagado: tasas interpoladas entre los puntos medios de cada hora de la encuesta); misma estructura 15 min de calentamiento con el plan de la red + 60 min controlados: `punta-sube` ventana 7:00–8:00 (calentamiento desde 6:45), `punta-baja` ventana 8:15–9:15 (desde 8:00) | otras ventanas, p. ej. 17:00–19:00 | pedido del dueño 13-12-2026: con demanda constante un plan fijo optimizado es casi óptimo; el control adaptativo solo puede ganar si la demanda cambia — **valor inicial, ajustable** |
| A36 | Pico dentro de la hora punta (`pico`) | demanda estática de la hora más cargada ×1,0 con un aumento **×1,3 del minuto 20 al 40** de la hora controlada, y luego ×1,0; se aplica con `Core.set_traffic_level` entre pasos (cambia la tasa de entrada de todos los puntos por igual, no las proporciones origen–destino) | ×1,15–×1,5; 10–30 min; aumentos locales a una sola entrada | un pico breve que un plan por horario no puede prever — **valor inicial, ajustable** |
| A37 | Incidente (`incidente`) | demanda estática; **una pista bloqueada** (la de la orilla, de las 2 de la acera) en la aproximación de la Av. Francisco de Aguirre con más llegadas a la línea de detención en el calentamiento, **del minuto 15 al 35**: un vehículo detenido a 55 % del largo de la calle (`Core.block_lane`, el mecanismo de detención en la pista de orilla; sin tiempo óptimo, así que no entra a ninguna métrica de viaje, y su edad parte en −duración para que la regla de 300 s no lo retire). Es −50 % de capacidad en esa aproximación, sin semáforo ni calle cerrados | 1 de 3 pistas; 10–30 min; otra calle; bloqueo total | un evento local no previsto por el plan — **valor inicial, ajustable** |
| A38 | Webster por horario (`webster-tod`) | un plan Webster por hora del reloj, con el mismo método del Webster normal (calibración sobre el plan fijo de la red, semillas 1–5, 900 + 3600 s, demanda congelada en esa hora de la encuesta con `static_hour`, verdes limitados a 5–60 s) y cambiado **a la hora en punto**: `punta-sube` usa solo la hora 7; `punta-baja` la 8 hasta las 9:00 y la 9 después; `pico` e `incidente` (demanda estática) usan el plan de la hora 7. La hora 7 es el plan Webster ya almacenado (al recalcularlo con el núcleo actual difiere hasta 2,3 s en un verde); las horas 8 y 9 se calcularon ahora (`scripts/webster_tod.py`, `results/webster-tod-aguirre.json`) | bloques de 15 min; más horas | un planificador de horario realista, el rival justo del control adaptativo — **valor inicial, ajustable** |
| A39 | Demanda de la Ruta 5 con el TMDA (corredor v2) | las entradas de la Ruta 5 del recorte se escalan para que su demanda de la hora punta sea **TMDA × K × D**: TMDA = **12.149 veh/día** en ambos sentidos (Vialidad 2018, Ruta 5 Coquimbo–La Serena), **K = 0,10** (fracción del día en la hora punta), **D = 0,60** (sentido punta). Cuenta: 12.149 × 0,10 = 1.215 veh/h en ambos sentidos → 729 veh/h el sentido punta y 486 el otro, contra 3.974 y 2.700 de la asignación: factores **0,183** y **0,180**, de 6.674 a 1.215 veh/h por los dos accesos (`data/demand/la-serena-aguirre-ruta5-calibracion.json`, `eod_demand._calibrate_entries`) | K 0,08–0,12; D 0,55–0,65 | el dueño eligió no pedir conteos (13-12-2026) y calibrar solo con el TMDA, la única referencia del repo — **valor inicial, ajustable** |
| A40 | Sentido punta de la Ruta 5 en la mañana | la entrada **sur** (desde Coquimbo, hacia el norte) lleva D = 0,60 y la norte 0,40: es la mayor en la asignación (3.974 contra 2.700 veh/h) y el viaje al trabajo va de Coquimbo a La Serena | al revés; D = 0,5 | sin conteo por sentido — **valor inicial, ajustable** |
| A41 | Alcance del factor TMDA | el mismo factor de cada entrada se aplica a **todas las horas** y a todos los destinos (conserva el perfil horario y los destinos de la EOD); **sin crecimiento** 2018→2026 (como el interurbano, A-punto 2 de la revisión); el TMDA es del tramo interurbano y se aplica al tramo urbano, que debería cargar más: es probablemente un **piso**. Las demás entradas no se tocan: ninguna pasa de 0,35 de su capacidad (auditoría 2.2) | crecimiento ×1,2–1,3; factor por hora | sin conteos urbanos — **valor inicial, ajustable** |
| A42 | Hora del escenario estático en el corredor v2 | `c0` congela la **hora 7** (`Setup.static_hour = 7`, `compare_controls.py --static-hour 7`): tras escalar la Ruta 5 la hora más cargada de la tabla pasa a ser la 18 (11.266 contra 8.939 veh/h) y se quiere comparar la misma punta de la mañana que antes | hora 18 | comparabilidad con el diagnóstico v1 — **valor inicial, ajustable** |
| A43 | Verificaciones en terreno sobre OSM | `data/osm/verificacion-terreno.json` corrige el mapa: Amunátegui / Ruta 5 Norte con semáforo; Solari Magnasco y **Eduardo de la Barra / Ruta 5 Norte solo entrada y salida por la derecha**. En Eduardo de la Barra OSM dibuja una abertura del bandejón con viraje a la izquierda de entrada y de salida permitido; se aplica lo visto en Street View (solera en el bandejón), que el agente líder calificó de «muy probable» | aplicar OSM (abertura con 2 restricciones) | Street View del 13-12-2026; **Eduardo de la Barra / Ruta 5 Norte confirmado por el dueño (conocimiento del terreno, 13-12-2026)**: solo derecha, contra la abertura de OSM; ya no es «probable» |
| A44 | Semáforos de un solo eje y distancia de asociación | un cruce con semáforo cuyas aproximaciones quedan en un eje se parte en 2 etapas por calle (las de una misma calle juntas, la mayor separación angular entre grupos) en vez de descartarse; un semáforo de aproximación se asocia al cruce de adelante hasta 35 m, o 50 m si no es de un cruce peatonal señalizado | una etapa por aproximación; 40–60 m | semáforos reales que el importador v1 perdía (8 en el recorte) — **valor inicial, ajustable** |
| A45 | Movimientos prohibidos (restricciones de giro, entrada y salida por la derecha) | solo los respeta el **núcleo Rust** (no exporta el movimiento; las rutas buscan sobre calles dirigidas y lo evitan; la elección de ruta en el camino también). El simulador Python de referencia y la **asignación estática** del cordón (`assignment.py`) los ignoran | asignación con giros | el cordón se calculó antes; el efecto en qué entradas usa cada viaje es menor — **valor inicial, ajustable** |
| A46 | Ciclo mínimo de Webster 40 s | `control.MIN_CYCLE_S = 40` (era 60 s fijo en `webster_greens`): el ciclo común del plan es `max(40, ciclos de Webster por grupo)`, con 6 s de tiempo perdido por etapa (`lost_per_stage`) y verde mínimo de 5 s por etapa (`min_green`; con 4 etapas el piso efectivo sube a 44 s). Es el único piso de ciclo del repo: `set_plan` y los controladores adaptativos (max-pressure, `ActuatedPolicy`, la red) solo acotan el verde por etapa a 5–60 s (A3), sin piso de ciclo; no hay fase peatonal modelada, así que no hay otro mínimo que ajustar. `compare_controls.py --min-cycle 60` reproduce los planes de v1; las redes ya entrenadas no cambian (su objetivo de imitación usaba el piso de 60 s) | 30–60 s | decisión del dueño 13-12-2026 (Webster pide 23–39 s con la demanda calibrada: el piso de 60 s era lo que fijaba el plan) — **valor inicial, ajustable** |
| A47 | Escenarios de la tarde (`punta-tarde`, `punta-tarde-sube`) | tras calibrar la Ruta 5 (A39) la hora más cargada de la tabla es la **18** (11.266 veh/h; la 17 tiene 6.123 y la 19 7.673). `punta-tarde`: demanda estática congelada en la hora 18 (`static_hour = 18`), mismo calentamiento de 15 min con el plan de la red + 60 min controlados. `punta-tarde-sube`: demanda que sigue el reloj, ventana 17:30–18:30 (calentamiento desde 17:15): sube de 6.123 a 11.266 veh/h entre los puntos medios de la 17 y la 18 (tasas interpoladas, A35). Webster de la tarde: un plan por hora (`results/webster-tod-aguirre-v2.json`, horas 7, 17, 18, 19; ciclos 40 / 40 / 49 / 58 s), el de la 18 para `punta-tarde` y el de la 17 cambiando a la 18 a las 18:00 en `punta-tarde-sube`. El factor TMDA de las entradas de la Ruta 5 es el mismo en todas las horas (A41): **la inversión del sentido punta de la tarde no está modelada** (la entrada norte sigue siendo la del 40 %) | otra hora; ventana 17:00–19:00 | pedido del dueño 13-12-2026 — **valor inicial, ajustable** |
| A48 | Entradas de un recorte con tramo de amortiguación | `osm_import --entry-buffer 200`: cada calle que cruza el bbox se prolonga 200 m más allá del borde por su geometría real (siguiendo su vía OSM y, al terminar, la continuación más recta de igual nombre hasta 12 empalmes), de modo que el vehículo nace a ≥ ~150–200 m del primer cruce y no a 10–21 m (un tramo donde caben 2–4 autos hacía que la espera de entrada fuera un artefacto del recorte). El nodo de borde queda al final de la prolongación y guarda `anchor` (x, y) = donde la calle cruza el bbox: lo usan la asignación (`assignment.py`), el cordón y la calibración TMDA (`eod_demand.py`), así que el cordón no cambia | 100–300 m; 0 (comportamiento anterior, por defecto) | pedido del dueño 14-12-2026; calles menores cuya vía OSM termina antes (cul-de-sac) siguen con tramos cortos (4 de 64 entradas en Coquimbo centro < 50 m) — **valor inicial, ajustable** |
| A49 | Asignación de entradas por capacidad | `eod_demand._cap_entries` (tras la calibración TMDA): cada entrada del recorte emite como máximo **0,3 × carriles × saturación** (1.800 veh/h/carril; 2.000 trunk/motorway) por hora; el exceso va, con los mismos destinos, a las entradas más cercanas (≤ 1.500 m) de igual o mayor jerarquía vial con espacio. Se activa con `data/demand/<red>-capacidad.json` (existe para centro-este, Coquimbo centro y Aguirre v2; **no** para Aguirre v1 ni las redes de E1–E3, que se reproducen igual); `entry_capacity_path=False` la apaga | frac 0,2–0,5 (0,5 deja Justo Donoso con 507 en cola y mueve el exceso a una calle residencial); alcance 1.000–2.000 m | pedido del dueño 14-12-2026; centro-este baja la espera de entrada de 49 % a 15 %, Coquimbo y Aguirre v2 no mejoran (`docs/busqueda-sector-e4.md`, sección 8) — **valor inicial, ajustable** |
| A50 | Opciones de la red: paso de 5 s (A29 para la red) | `EnvParams.step_s` (1 por defecto: las 11 opciones −5..+5 de E2); con `max_delta_s = 15`, `step_s = 5` la red tiene 7 opciones (−15..+15 de 5 en 5, las del MPC). `options_to_deltas = (idx − half_options) × step_s`; el maestro de imitación redondea `(Webster − actual) / paso`; `train_es.py` y `pretrain_imitation.py` aceptan `--max-delta 15 --step 5` | ±5 paso 1; ±10 paso 5 | pedido del dueño 14-12-2026 — **valor inicial, ajustable** |
| A51 | Configuración de la corrida `e4-ce` (banco de pruebas en centro-este) | imitación DAgger sobre Webster en centro-este (`runs/imitation-e4-ce`, 3 iteraciones × 42 episodios, mundos aleatorizados) y luego ES solo de la cabeza (`--train-subset head`, 23.680 de 114.241 parámetros), 48 candidatos, 700 generaciones, currículo lineal hasta la 500, sigma 0,05, hora estática 7, fitness TTI B abierto, evaluación cada 5 generaciones con J (A30, w 0,5) contra Webster en 5 semillas (2001–2005, c = 0 y 1). **Predictor gris desactivado** (`predictor.use=false`, consecuencias = 0): su prior (`build/predictor/online-prior.npz`, tasas y tiempos por dirección) y su calibración son de la red de Aguirre y no valen en otra topología; reentrenarlos queda fuera del alcance. No se parte de `e2-head-long` (se entrenó con consecuencias) | otra ciudad; predictor reentrenado | pedido del dueño 14-12-2026 — **valor inicial, ajustable** |
| A52 | Coordinación entre semáforos: ciclo común y desfases | grupos de coordinación = semáforos unidos por un camino de ≤ **400 m** por las calles (componentes conexas; los miembros de un mismo grupo Webster van como una unidad); cada grupo tiene un ciclo común C y cada controlador un desfase φ (instante, módulo C, en que parte su etapa 0 en el reloj de la simulación). Acciones por pulso: ΔC del grupo y Δφ del controlador en **{−10, −5, 0, +5, +10} s**; C acotado a **[40, 120] s** (y a lo que permiten verdes de 5–60 s). Transición: los verdes se reescalan a C − tiempo perdido (`Core.set_plan`, entran al terminar el ciclo en curso) y el núcleo corrige el desfase alargando o acortando el verde de la etapa 0 en **≤ 10 s por ciclo** (`Core.set_sync`, lazo cerrado; nunca recorta un verde en curso ni toca amarillo/todo rojo). Regla de onda verde: velocidad de progresión **35 km/h**, tiempo de viaje = proyección sobre el eje dominante de los enlaces. Cabezas de la red solo con `env.coordination=True` | grupo = todo el sector; 300/600 m; ±5/±15 s; 25–45 km/h | pedido del dueño 14-12-2026 — **valor inicial, ajustable**; medida del valor de la palanca en `docs/coordinacion-desfases.md` |
| A53 | Webster con el tiempo perdido y la saturación del núcleo (`signal_realism.webster_lost`, `webster_sat` = `"measured"`) | tiempo perdido por etapa = amarillo + todo rojo + 2,5 s = **8,5 s** (medido en el cruce saturado: 8,4 s autos, 9,4 s con la mezcla en 1 pista, 6,1 s en 2 pistas; arranque 2,7–2,9 s, amarillo usado 0,2–0,8 s) y saturación **1.646** veh/h/pista (la medida con la mezcla). Solo cambia Webster (`compare_controls.py`, `diag_demora.py`) y la x del diagnóstico (verde efectivo g + Y + TR − 8,5); la dinámica no. Apagado por defecto (6 s, 1.800) | 6–9,4 s; 1.520–1.810 veh/h | `docs/capacidad-semaforos.md`: ciclo de Webster 41 → 54 s y TTI −12 % en centro-este; recomendado para la próxima corrida — **valor inicial, ajustable** |
| A54 | Verde mínimo peatonal (`signal_realism.ped_min_green`) | los peatones caminan con la etapa paralela y cruzan las calles no paralelas (> 30°); verde de la etapa ≥ **7 s + W / 1,2 m/s**, W = pistas totales × 3,5 m (+ `ped_extra_m`). Piso en los verdes fijos, en el verde mínimo de los controladores adaptativos, en `Core.set_plan` (la red no baja de él) y en Webster (el ciclo crece hasta dar a cada etapa su piso y a las demás el grado de saturación de Webster). Centro-este: pisos 12,5–18,7 s, ciclo común 69 s. Apagado por defecto | caminata 5–7 s; 1,0–1,2 m/s; estacionamiento 0–2,5 m | `docs/capacidad-semaforos.md`; recomendado para la próxima corrida — **valor inicial, ajustable** |
| A55 | Conflicto de virajes con peatones (`signal_realism.ped_conflict`, `ped_flow_h`) | los virajes (derecha e izquierda) esperan en la línea mientras el paso de su calle de salida está ocupado, solo durante los primeros 7 + W / 1,2 s del verde: el pelotón que esperó en rojo ocupa 2 s + W / 1,2 (si llegó alguien), después ocupación del HCM v_pedg / 2000 por segundo (tope 0,9). **300 peatones/h** por paso. Sorteos por hash (no toca la secuencia aleatoria). Cruce de prueba, 20 % a la derecha: −11 % de capacidad (HCM ≈ −7,5 %). Apagado por defecto | 100–1.000 peatones/h; pelotón más corto | `docs/capacidad-semaforos.md`: +25 % de TTI en centro-este, mejor plan fijo C120; **sin calibrar** (faltan conteos de peatones) — **valor inicial, ajustable** |
| A56 | Entreverde 4 + 2 s | se mantiene 4 s de amarillo + 2 s de todo rojo en todos los controladores; `signal_realism.intergreen` permite otro (p. ej. 3 + 2, práctica chilena habitual, a confirmar en el Manual de Señalización de Tránsito, cap. 4), que **sube** la capacidad ~5 % por etapa (tiempo perdido 9,4 → 7,9 s) | 3 + 1 a 4 + 2 | `docs/capacidad-semaforos.md` — **valor inicial, ajustable** |
| A57 | Demanda 2026 por crecimiento del parque (`SEMAFOROS_DEMAND`, `eod_demand.DEMAND_SCENARIOS`) | factor de la EOD 2010 a 2026 = parque motorizado de La Serena + Coquimbo (INE, «Parque de vehículos en circulación») **78.084 (2010) → 168.923 (2025) = ×2,163**, elevado a una elasticidad viajes/parque: `demanda-2026` **1,0 → ×2,16** (cota alta), `demanda-2026-e075` 0,75 → ×1,78, `demanda-2026-e05` 0,5 → ×1,47 (≈ el 1,5 de siempre). Solo crece la demanda urbana de la EOD; las entradas de la Ruta 5 siguen calibradas al TMDA (A39, A41), sin el factor. Por defecto sigue 1,5 (sin la variable) | elasticidad 0,5–1,0; aplicar ×1,2 al TMDA 2018 → 2025 | pedido del dueño 14-12-2026; `docs/escenario-2026.md` — **valor inicial, ajustable** |
| A58 | Webster con el conflicto peatonal (`signal_realism.ped_conflict` + `webster_sat`) | la saturación que usan Webster y la x del diagnóstico baja a `sat × (1 − 0,55 × s)`, con `s` = proporción de virajes de una pista (**0,25**, `ped_turn_share`); 0,55 sale de medir −11 % de capacidad con 20 % de virajes a la derecha y 300 peatones/h (A55), y crece con el logaritmo del flujo peatonal (0,65 a 600/h). Con `abc`: 1.646 → 1.420 veh/h/pista | s 0,15–0,35 | pedido del dueño 14-12-2026; la proporción real de virajes no se midió — **valor inicial, ajustable** |
| A59 | La coordinación respeta los verdes mínimos peatonales | el ciclo común C de cada grupo nunca baja de `pérdida + Σ pisos de etapa` del miembro que más pide (piso = max(5 s, piso peatonal de A54)); al reescalar los verdes cada etapa conserva su piso (`fit_greens` con un piso por etapa) y el lazo de desfase no baja el verde de la etapa 0 de su piso. Sin `ped_min_green` los pisos son 5 s (igual que antes) | — | `docs/escenario-2026.md` — **valor inicial, ajustable** |
| A15 | Validación de Rust | dispersión de Python o ±10 % | — | cumplido 09-12-2026 |

**Cómo se varían (Simón, 09-12-2026):** los parámetros del mundo (A11–A14 y cualquier
otra perilla de la población, la demanda o las detenciones) se sortean **todos juntos
en cada episodio, en el rango más amplio razonable**, para que la red no se ajuste a
una configuración y extraiga los patrones de fondo del tráfico. Los rangos de la tabla
son el punto de partida y se pueden ensanchar.

## Matriz de virajes y escenarios paralelos (idea de Simón, 10-12-2026)

**Qué es.** En cada cruce, para cada pista que llega, la proporción de autos que hace
cada viraje. Son porcentajes, iguales en cualquier ciudad (calza con A18). Con la fila
en metros (A8) y los verdes, permite un **mini simulador** que predice el próximo pulso
en milisegundos y responde «¿qué pasa si este semáforo no cambia?» o «si le doy más
verde, ¿por dónde se van los autos?».

**Medición.**
- **Intención, no solo lo que cruzó:** se cuentan los que cruzaron por cada viraje y los
  que esperan en la fila según su pista. Una pista exclusiva da certeza; una compartida,
  probabilidad según la matriz medida para esa pista. Cerca de la línea la intención es
  más confiable (los cambios de pista obligatorios ya ocurrieron). Así se evita
  subestimar el viraje bloqueado. El simulador ya modela que cada auto busca la pista de
  su próximo viraje; una cámara real también lo ve.
- Combinado con A8 da la **fila de cada movimiento en metros**, y permite ver venir el
  bloqueo de pista (una fila exclusiva que crece y tapa la pista vecina).
- **Dos memorias:** rápida (promedio con más peso a los últimos ~10 min) y lenta (lo
  típico del cruce), mezcladas según cuántos autos se observaron. En la iteración 1 la
  memoria lenta es una sola; la distinción por hora y tipo de día entra con la
  aplicación real.

**Reacción a la congestión.** Viraje hacia k ∝ preferencia_k × e^(−β × ocupación_k),
con una fracción de conductores que reacciona (los navegadores) y el resto que mantiene
su preferencia. **β global para la ciudad más un ajuste por cruce** que solo se aleja de
la base con datos suficientes.

**Alcance.** Encadenando matrices se ve adónde llega el flujo 2–3 cruces más allá.
Horizonte de 1–3 pulsos (lo que tarda una onda de cola en cruzar la zona).

**Uso.** Primero en el entrenamiento, para **repartir el mérito** entre los ~88 cambios
(comparar la red con y sin el cambio de cada semáforo: recompensa de diferencia).
Si el mini simulador acierta bien, en una etapa siguiente **la red también lo usa en
operación** para imaginar antes de decidir.

**Validación.** En Rust se puede correr el escenario paralelo de verdad (congelar,
correr con y sin el cambio): es la referencia exacta contra la cual se mide el mini
simulador, en el próximo pulso y en los escenarios paralelos.
