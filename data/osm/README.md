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
semáforo, 1.443 señales PARE/CEDA. Con `build_osm_city(...,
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

Resultado el 06-12-2026 (con cada calzada de un bandejón como cruce propio):
473 cruces, 52 con semáforo en 44 complejos (8 bandejones con los dos lados
coordinados), 658 calles, 62 nodos de borde, 75,7 km. Ruta 5 queda como
`trunk` y Francisco de Aguirre como `primary`. La demanda del recorte es
casi toda de paso entre bordes. Con `--max-vehicles 200` (el valor por
defecto) se acumulan más de 1.000 autos esperando entrar: usar
`--max-vehicles 3000` (llega a ~850 simultáneos a las 7:50).
