# Supuestos del modelo

Lo que entendemos del problema y de lo que sale la arquitectura del sistema
(simulador y control de semáforos). Cada supuesto termina en parámetros
bien definidos; el peso o la prioridad de cada uno se decide después.

Estado: en conversación con Simón desde el 09-12-2026. Ningún supuesto está
implementado todavía, salvo donde dice «Hoy».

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

**Por definir:**
- qué sabe el navegador: congestión instantánea de toda la red, o un promedio
  de los últimos minutos, como el Waze real;
- umbral para cambiar de ruta: cambia solo si gana más de X % o Y s;
- escala: decisión dentro del recorte (2×2 km) o elección de corredor en
  toda la conurbación.

**Hoy:** ruta por distancia más corta, fija desde que entra; solo cambia si
queda atascado en una pista. En la práctica, todos son «apegados al plan».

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
