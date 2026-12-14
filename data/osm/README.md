# Datos de OpenStreetMap

© OpenStreetMap contributors, licencia ODbL (https://www.openstreetmap.org/copyright).

`la-serena-centro.json`: respuesta de Overpass API del 04-12-2026 para el
centro de La Serena, bbox `-29.9110,-71.2640,-29.8950,-71.2400` (sur, oeste,
norte, este). Consulta:

```
[out:json][timeout:60];
(way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$"](S,W,N,E);
 node["highway"="traffic_signals"](S,W,N,E););
(._;>;);
out body;
```

Se convierte a red del simulador con:

```bash
.venv/bin/python -m src.simulation.cities.osm_import data/osm/la-serena-centro.json \
    --bbox=-29.9110,-71.2640,-29.8950,-71.2400 -o data/cities/la-serena-centro.json \
    --name "La Serena centro"
.venv/bin/python run_simulation.py --city data/cities/la-serena-centro.json --max-vehicles 3000
```

## Conurbación La Serena - Coquimbo (no está en git: 8,7 MB + 5,9 MB)

```bash
.venv/bin/python -m src.simulation.cities.osm_import data/osm/la-serena-coquimbo.json --fetch \
    --bbox=-30.0100,-71.3700,-29.8550,-71.1800 -o data/cities/la-serena-coquimbo.json \
    --name "La Serena - Coquimbo"
```

Resultado el 04-12-2026: 11.190 cruces, 17.002 calles, 160 cruces con
semáforo, 1.443 señales PARE/CEDA. El 06-12-2026, con bandejones y la Ruta 5 /
Ruta 43 como `motorway` (antes se descartaban): 13.748 cruces, 20.173 calles,
198 cruces con semáforo, 67 nodos de borde, 2.943 km. Con `build_osm_city(...,
residential_total_veh_h=15000)` (~21.600 veh/h en total a nivel 1) mantiene
~5.500 vehículos y corre a ~0,6× tiempo real por proceso.

## Recorte 2×2 km: Ruta 5 / Av. Francisco de Aguirre

Centrado en el cruce de la Ruta 5 con Francisco de Aguirre (aprox.
`-29.9058, -71.2570`), ±1 km. Sale del Overpass ya descargado de la
conurbación (sin `--fetch`):

```bash
.venv/bin/python -m src.simulation.cities.osm_import data/osm/la-serena-coquimbo.json \
    --bbox=-29.91475,-71.26733,-29.89677,-71.24661 -o data/cities/la-serena-aguirre-ruta5.json \
    --name "La Serena - Ruta 5 / Francisco de Aguirre (2x2 km)"
.venv/bin/python run_simulation.py --city data/cities/la-serena-aguirre-ruta5.json \
    --profile weekday --start-hour 7.5 --traffic 1.0
```

Resultado el 06-12-2026 (cada calzada de un bandejón es un cruce propio y
se incluyen los tramos `motorway` de la Ruta 5): 479 cruces, 52 con semáforo
en 44 complejos (8 bandejones con los dos lados coordinados), 667 calles,
64 nodos de borde, 77,7 km. El tope de vehículos simultáneos es 3000 por
defecto (`--max-vehicles`); con el antiguo 200 se acumulaban más de 1.000
autos esperando entrar.

Demanda real (encuesta EOD 2010, ver `data/eod/README.md`):

```bash
.venv/bin/python run_simulation.py --city data/cities/la-serena-aguirre-ruta5.json \
    --demand eod --month 3 --start-hour 7.5
```

## Importador corregido (v2, 14-12-2026)

`docs/revision-realismo-2026-12.md`, sección «Corredor corregido (v2)». Cambios de
`osm_import.py`:

- Los cruces con semáforo cuyas aproximaciones quedan en un solo eje ya no se descartan:
  se parten en dos etapas por calle (`_split_fallback`, `signals[].split = "fallback"`).
- Un semáforo en la aproximación se asocia al cruce de adelante hasta 35 m, o hasta 50 m si
  no es de un cruce peatonal (sin etiqueta `crossing` y sin un nodo `crossing=traffic_signals`
  a menos de 15 m).
- Restricciones de giro de OSM (`type=restriction`) y verificaciones en terreno
  (`verificacion-terreno.json`: semáforo forzado, entrada y salida solo por la derecha) →
  `intersections[].banned` = [calle de entrada, calle de salida]. El núcleo Rust no exporta
  esos movimientos y las rutas los evitan. La consulta de `--fetch` ya pide las relaciones;
  para los archivos bajados antes, `--restrictions` lee (o baja, solo el bbox) un archivo
  aparte: `restricciones-<recorte>.json` (Overpass del 14-12-2026).

```bash
.venv/bin/python -m src.simulation.cities.osm_import data/osm/la-serena-coquimbo.json \
    --bbox=-29.91475,-71.26733,-29.89677,-71.24661 -o data/cities/la-serena-aguirre-ruta5.json \
    --name "La Serena - Ruta 5 / Francisco de Aguirre (2x2 km)" \
    --restrictions data/osm/restricciones-la-serena-aguirre-ruta5.json
```

El archivo anterior quedó como `data/cities/la-serena-aguirre-ruta5-v1.json` (con su cordón
`data/demand/la-serena-aguirre-ruta5-v1-cordon.json`): lo usan por defecto los scripts y tests
de E1–E3 y las redes entrenadas, para que sus resultados se puedan reproducir.

## Recorte 2×2 km: Coquimbo centro (E4, 14-12-2026)

```bash
.venv/bin/python -m src.simulation.cities.osm_import data/osm/la-serena-coquimbo.json \
    --bbox=-29.97154,-71.34667,-29.95345,-71.32594 -o data/cities/coquimbo-centro.json \
    --name "Coquimbo centro (2x2 km)" --restrictions data/osm/restricciones-coquimbo-centro.json
.venv/bin/python -m src.simulation.assignment data/cities/la-serena-coquimbo.json \
    --cutout data/cities/coquimbo-centro.json -o data/demand/coquimbo-centro-cordon.json
```

## Prolongación de las entradas (`--entry-buffer`, 14-12-2026)

Un recorte que corta una calle justo antes de su primer cruce deja una entrada de 10–21 m, donde el vehículo
nace detenido (la espera de entrada se vuelve un artefacto, `docs/busqueda-sector-e4.md`). Para todo recorte
nuevo se usa `--entry-buffer 200`: cada calle se prolonga 200 m más allá del bbox y el nodo de borde guarda el
cruce con el bbox como `anchor` (A48). Ejemplo, los sectores de la búsqueda de E4:

```bash
.venv/bin/python -m src.simulation.cities.osm_import data/osm/la-serena-coquimbo.json \
    --bbox=-29.91727,-71.26115,-29.89917,-71.24042 -o data/cities/la-serena-centro-este.json \
    --name "La Serena centro-este (2x2 km)" --restrictions data/osm/restricciones-la-serena-centro-este.json \
    --entry-buffer 200
.venv/bin/python -m src.simulation.assignment data/cities/la-serena-coquimbo.json \
    --cutout data/cities/la-serena-centro-este.json -o data/demand/la-serena-centro-este-cordon.json
scripts/screen_sector.sh la-serena-centro-este     # planes de Webster, M1-M8, max-pressure (~25 min, 2 procesos)
```
