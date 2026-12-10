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
| 8 | Qué puede ver el sistema (sensores) | **Información perfecta**: el control conoce todo lo que sabe la simulación (posición, velocidad, ruta y destino de cada vehículo). Sirve para medir el techo de lo alcanzable; para llevarlo a la calle habrá que restringirlo a sensores reales (cámaras, espiras, GPS) en una iteración siguiente. |
| 9 | Qué puede hacer el control (acciones) | **Elegir la etapa en verde cada pocos segundos (~5 s)** en cada cruce. El controlador sigue imponiendo amarillo, todo rojo y verdes mínimo y máximo, así que ninguna acción produce una señal insegura. |
| 10 | Qué se optimiza (objetivo) | **Travel Time Index (TTI) de la red**, en dos versiones que se reportan siempre: **B** `tti_total` = Σ tiempo real ÷ Σ tiempo óptimo (cada viaje pesa según su tiempo óptimo; equivale a minimizar la demora total) y **A** `tti_mean` = promedio simple de real ÷ óptimo (cada viaje pesa igual). Cuál optimiza la red se decide al ver resultados. Tiempo óptimo = ruta más rápida sin otros autos. El reloj parte cuando el auto quiere salir (incluye la espera para entrar) y los viajes no terminados cuentan con su tiempo hasta el final. Para entrenar se premia en cada paso la demora acumulada (real − ideal), cuya suma es el mismo objetivo. El PTI (percentil 95 de real ÷ óptimo) solo se reporta, para vigilar los viajes pésimos. |
| 11 | Borde del mapa / zona simulada | **Recorte Aguirre / Ruta 5** (2×2 km, 44 grupos de semáforos, demanda EOD con matriz de cordón). Cómo cuenta la espera para entrar se define con el objetivo (punto 10). |
| 12 | Escala y horizonte de las decisiones | **Jerárquico, dos niveles**: un nivel de red, cada pocos minutos, ve toda la zona y fija metas o prioridades por corredor; un nivel de cruce, cada ~5 s, decide las fases de cada semáforo respetando esas metas. Los dos persiguen el TTI de la red. |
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
| Sensores | **Realistas**: solo lo que mediría una cámara o espira en cada acceso: autos detenidos y en movimiento hasta ~100 m, ocupación, estado del semáforo y tiempo en la fase. Nada de rutas ni destinos de los vehículos. Lo aprendido debe poder instalarse en un cruce real. |
| Acción del nivel de cruce | **Por conversar** (Simón: «esto tenemos que conversarlo bien»). |
| Episodios | **1 h de punta con 15 min previos** de calentamiento con plan fijo, igual que la comparación de controles (~16 s por episodio en Rust). |
| Límites duros | **Verde mínimo 5 s, máximo 60 s**; amarillo y todo rojo como en el plan actual. |
