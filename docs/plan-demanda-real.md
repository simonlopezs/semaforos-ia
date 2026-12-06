# Plan: demanda real de La Serena–Coquimbo en el simulador

Fecha: 06-12-2026. Complementa `docs/datos-trafico-la-serena-coquimbo.md`
(inventario de fuentes). Alcance: realismo de la simulación; el agente de
IA queda en espera.

## 1. Qué datos hay hoy (verificado el 06-12-2026)

| Dato | Estado | Qué aporta | Limitación |
|---|---|---|---|
| Red vial OSM | En el repo | Calles, sentidos, carriles, semáforos (ubicación) | Sin tiempos de semáforo |
| EOD 2010 Gran La Serena–Coquimbo (SECTRA) | **Descargable sin login.** Base `.mdb` (Access, 138 MB descomprimida; tablas Hogar, Persona, Viaje, Modo, Zonas externas) y zonificación en shapefile (`LaSerenaCoq_zonas.shp`) | Matriz origen-destino por zona, hora de inicio y modo; reparto horario real del día laboral | Es de 2010. No se confirmaron aún las columnas (falta lector de `.mdb`) |
| Serie mensual de la concesión Ruta 5 Los Vilos–La Serena (dípticos MOP, `Diptico_LVLS_AAAA_MM.pdf`, 2016–2022) | **Verificado** | Estacionalidad anual: febrero ≈ 2,2 × junio, enero segundo, julio sube por vacaciones de invierno, abril–junio y octubre–noviembre son el valle | Tráfico interurbano y total de la concesión, no urbano ni por plaza; terminó el 12-2022; 2020–21 distorsionados por Covid |
| Concesión La Serena–Vallenar (díptico 2025) | Existe; no leído | Estacionalidad reciente, al norte de la conurbación | Por verificar |
| MOP Vialidad (TMDA) | Solo agregados | Ruta 5 Coquimbo–La Serena ≈ 12.149 veh/día; Ruta 41 ≈ 3.904 veh/día (2018) | Sin variación horaria ni mensual pública |
| EOD 2022 | No publicada | Sería la mejor fuente de OD | Pedir por Transparencia (borrador en el inventario) |
| Conteos urbanos y programaciones de semáforos (UOCT) | No los tenemos | Calibración y tiempos reales | De pago o por Transparencia |

Respuesta corta: **no tenemos conteos urbanos reales ni datos a lo largo
del año dentro de la ciudad.** Lo que existe gratis hoy es la EOD 2010, que
da *dónde* y *a qué hora* viaja la gente, y la serie de la Ruta 5, que da
*cómo cambia el volumen en el año*. Con las dos se arma una demanda
creíble; para que sea *realista* hacen falta conteos (UOCT o propios).

## 2. Cómo se modela hoy y qué cambia

Hoy (`src/simulation/demand.py`, `osm_city.py`): cada nodo de borde emite
autos a una tasa fija por clase de vía, más puntos «residenciales» al azar;
el perfil horario es genérico y el destino es uniforme. En un recorte,
casi todo es tráfico de paso entre bordes elegido al azar.

Objetivo: la demanda sale de una **matriz OD por zona EOD**, con **reparto
horario por tipo de día**, un **factor estacional por mes** y, en un recorte,
la **matriz del cordón** que resulta de asignar la conurbación completa.

```
EOD 2010 (.mdb + .shp) ─┐
                        ├─► matrices OD por zona y período (laboral/sábado/domingo × hora)
factor de crecimiento ──┘                    │
serie mensual Ruta 5 ──► factor por mes      │
                                             ▼
                 asignación en la red completa (rutas más cortas con congestión simple)
                                             │
                     ┌───────────────────────┴──────────────────────┐
                     ▼                                              ▼
        conurbación: puntos de origen/destino            recorte (p. ej. Ruta 5 / Aguirre):
        por zona (dentro del polígono EOD)               OD del cordón = por dónde entran
                                                         y salen los viajes que lo cruzan
                                                                    │
                                     conteos (cuando lleguen) ─► calibración (GEH)
```

## 3. Fases

### Fase A: leer la EOD 2010 (1–2 días)
- Descargar base y zonificación a `data/eod/` (fuera de git, como el Overpass grande; documentar en un README).
- Lector de `.mdb`: `mdbtools` (apt, requiere sudo) o `access-parser` (Python puro). Convertir las tablas a CSV una vez.
- Confirmar columnas: zona origen y destino, hora de inicio, modo, propósito, factor de expansión, tipo de día.
- Leer el shapefile con `pyshp` (Python puro) y reproyectar al sistema de metros del importador (mismo origen que `origin_latlon`).
- Salida: `data/demand/eod2010_od.json` con viajes expandidos por (zona origen, zona destino, hora, tipo de día), solo modos que usan la calzada (auto, taxi, colectivo, bus, moto, camión si aparece).

### Fase B: escalar a 2026 y al año (1 día)
- Factor de crecimiento 2010→2026 a partir del parque automotriz de la región (INE, permisos de circulación) y de la serie TMDA del MOP. Un solo número global por ahora, documentado.
- Factor mensual: media 2016–2019 de la serie de la concesión, normalizada a 1,0 en el mes medio. Se aplica a la demanda **interurbana** (bordes en Ruta 5 / Ruta 41) completa y a la urbana con un peso menor (el verano en La Serena es turístico, pero la serie mide la carretera). Ese peso queda como parámetro hasta tener conteos urbanos de enero y febrero.
- Perfiles horarios por tipo de día desde la EOD (reemplazan `WEEKDAY_PROFILE`).

### Fase C: llevar la OD al simulador (2–3 días)
- `DemandModel` recibe matrices por hora en vez de tasas fijas: tasa de cada origen y pesos `od_weights` que cambian con la hora (ya existe `od_weights`; falta que varíe en el tiempo).
- Cada zona EOD se convierte en puntos de origen y destino sobre las calles que caen dentro de su polígono, repartidos por largo de calle residencial. Las zonas externas de la EOD van a los nodos de borde de Ruta 5 y Ruta 41.
- Escenario por CLI: `--month 2 --day-type laboral --start-hour 7.5` en lugar de `--profile weekday`.

### Fase D: matriz de cordón para recortes (2 días)
- Asignar la OD completa en la red de la conurbación: rutas más cortas por tiempo, en varias pasadas con una función de demora simple por tramo (BPR). Es estático y rápido, no necesita la microsimulación.
- Para un recorte: cada viaje que cruza el polígono entra por un nodo de borde y sale por otro, o empieza o termina dentro. Eso da la OD del cordón y las tasas de entrada por borde. Reemplaza las tasas por clase de vía (`DEFAULT_ENTRY_RATE`).

### Fase E: calibración y validación (cuando haya conteos)
- Fuentes posibles: conteos de la UOCT (pago o Transparencia) o **conteos propios por video** en 10–20 cruces clave (Aguirre / Ruta 5, Balmaceda, Amunátegui, Cuatro Esquinas, Av. del Mar) en punta mañana, valle y punta tarde.
- Ajuste: corrección iterativa de la OD hasta cuadrar los conteos por movimiento.
- Criterio estándar: GEH < 5 en al menos el 85 % de los conteos horarios. Se valida con conteos que no se usaron para calibrar.
- Con las programaciones de la UOCT, reemplazar los planes de 30/4/2 s por los reales en los cruces que las tengan.

### Fase F: composición vehicular
- Camiones en Ruta 5: ~19–30 % de pesados según la concesión (varía por mes). Hoy `osm_city` mezcla 85 % autos, 10 % motos y 5 % vans.
- Buses: GTFS de 2016 como base de recorridos y frecuencias, actualizado con la DTPR. Es una fase aparte, porque los buses siguen una ruta fija y paran.

## 4. Riesgos

- **EOD de 2010:** la ciudad creció hacia el oriente y el sur (p. ej. Las Compañías y el sector Peñuelas–San Joaquín). Zonas nuevas aparecen subrepresentadas; el factor global no lo corrige. Mitigación: pedir la EOD 2022 ya.
- **La estacionalidad es interurbana:** sin conteos urbanos de verano, el factor de febrero para las calles de la ciudad es una suposición.
- **Calibración sin conteos:** hasta tenerlos, el modelo es «plausible», no «realista». Para la prueba de concepto ANID basta con plausible y documentado.

## 5. Avance

- 06-12-2026, fase A: `src/simulation/cities/eod_import.py` → `data/demand/eod2010-laboral.json`
  (214.609 viajes en vehículo en un día laboral de 2010).
- 06-12-2026, fases B y C: `src/simulation/eod_demand.py` y `--demand eod --month N --growth X`.
  Crecimiento 1,5 (supuesto), factor de cada mes según la concesión (febrero 1,96 en
  carretera, 1,29 en la ciudad). Hay tráfico interurbano por los accesos principales
  de la conurbación (TMDA del MOP). En un recorte, los viajes entre zonas de afuera
  cruzan el mapa solo si les queda de camino en línea recta, hasta la fase D.
- De paso: el importador ahora incluye los tramos `motorway` (la Ruta 5 entre las dos
  ciudades y la Ruta 43 se perdían).

- 06-12-2026, fase D: `src/simulation/assignment.py` asigna la demanda (encuesta + interurbano)
  en la conurbación, hora por hora con BPR incremental, y saca la matriz del cordón del
  recorte (`data/demand/la-serena-aguirre-ruta5-cordon.json`). En la punta de 7:00 a 8:00,
  la Ruta 5 recibe ~6.700 veh/h de entrada al recorte, contando los dos sentidos, cerca de
  su capacidad: hay que contrastarlo con conteos.

- 06-12-2026, fase F (camiones): el tráfico interurbano lleva 25 % de pesados en los meses
  normales (85 % camiones, 15 % buses interurbanos). Los pesados siguen solo la mitad del alza
  de temporada, así que su proporción baja en verano: febrero 19 %, junio 27 %, dentro del
  rango 19–30 % de la concesión. El tráfico urbano lleva 3 % de camiones livianos (la encuesta
  de hogares no ve carga). Cada punto de origen mezcla las dos según cuánto tráfico interurbano
  emite. En el recorte quedan ~5,5 % de pesados en total. Supuestos a fijar con la columna
  `pesados` de los conteos. Buses urbanos con recorrido y paradas: pendiente.
- `--max-vehicles` ahora es 3000 por defecto.

## 6. Siguiente paso concreto (original)

Fase A: descargar la EOD 2010, abrir el `.mdb` y confirmar columnas. Es lo
que destraba todo lo demás. En paralelo, Simón decide si presentar las
solicitudes de Transparencia (EOD 2022 a SECTRA, programaciones y conteos a
la UOCT); los borradores están en el inventario.
