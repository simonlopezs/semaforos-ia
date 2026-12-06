# Encuesta Origen Destino de Hogares 2010, Gran La Serena–Coquimbo (SECTRA)

Fuente: SECTRA, https://www.sectra.gob.cl/info-territorial/region-de-coquimbo/
(enlaces a Google Drive en esa página; se descargan sin login, verificado el
06-12-2026). Los archivos crudos no van a git:

- `EODH_2010_LaSerena_Coquimbo.zip` → `EODH_2010_LaSerena_Coquimbo.mdb` (Access, 138 MB).
  Tablas usadas: `Viaje` (zona origen/destino, hora de inicio, modo), `Persona`
  (`Factor`: expansión a un día laboral; reproduce los 928.209 viajes oficiales).
- `Zonificacion_EOD_2010_LaSerena_Coquimbo.zip` → `LaSerenaCoq_zonas.shp` (107 zonas, UTM 19S).

La encuesta cubre de lunes a viernes (mayo 2010 a diciembre 2011): no hay
datos de sábado ni domingo.

Se convierte a demanda vehicular (`data/demand/eod2010-laboral.json`, sí en git) con:

```bash
uv run --no-project --with access-parser --with pyshp python -m \
    src.simulation.cities.eod_import data/eod -o data/demand/eod2010-laboral.json
```

Resultado el 06-12-2026: 926.493 viajes expandidos, 214.609 viajes en vehículo
(auto como conductor, taxi, colectivo a 2,5 pasajeros por auto y transporte
escolar a 8 pasajeros por vehículo), 6.937 celdas origen-destino-hora. La
punta es de 7:00 a 8:00, con ~22.000 vehículos/h saliendo en toda la conurbación.

## Matriz del cordón de un recorte

Para un recorte, los viajes que entran, salen o lo cruzan se sacan de una
asignación sobre la conurbación completa (`data/cities/la-serena-coquimbo.json`,
que no está en git: ver `data/osm/README.md`). Tarda ~10 min en PyPy:

```bash
pypy3.11 -m src.simulation.assignment data/cities/la-serena-coquimbo.json \
    --cutout data/cities/la-serena-aguirre-ruta5.json \
    -o data/demand/la-serena-aguirre-ruta5-cordon.json
```

`eod_demand` la usa sola si existe `data/demand/<recorte>-cordon.json`. Hay que
regenerarla si cambia el importador o la red del recorte.
