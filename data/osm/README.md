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
    --profile weekday --start-hour 7.5 --traffic 1.0 --max-vehicles 3000
```

Resultado el 06-12-2026 (cada calzada de un bandejón es un cruce propio y
se incluyen los tramos `motorway` de la Ruta 5): 479 cruces, 52 con semáforo
en 44 complejos (8 bandejones con los dos lados coordinados), 667 calles,
64 nodos de borde, 77,7 km. Usar `--max-vehicles 3000`: con el valor por
defecto (200) se acumulan más de 1.000 autos esperando entrar.

Demanda real (encuesta EOD 2010, ver `data/eod/README.md`):

```bash
.venv/bin/python run_simulation.py --city data/cities/la-serena-aguirre-ruta5.json \
    --demand eod --month 3 --start-hour 7.5 --max-vehicles 3000
```
