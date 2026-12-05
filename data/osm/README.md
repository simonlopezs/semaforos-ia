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
