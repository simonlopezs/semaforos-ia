# Revisión de realismo del modelo (13-12-2026)

Auditoría y propuesta. **No se cambió el simulador, el archivo de ciudad ni la demanda**: cada cambio de modelo lo
co-diseña el dueño (las decisiones que le tocan están en la sección 6). Contexto: el diagnóstico de
`docs/arquitectura-red.md` («¿Dónde se pierde el tiempo?») mostró que en el recorte
`data/cities/la-serena-aguirre-ruta5.json` los semáforos mueven solo ~12 % de la demora (56 % es espera de entrada,
~32 % cruces sin semáforo). Esta revisión busca si eso es realidad o artefacto del modelo.

Scripts de apoyo (sin simulación salvo el primero): `scripts/audit_top_nodos.py` (los 25 nodos con más demora; 3 episodios,
~1 min), `scripts/audit_semaforos_osm.py` (compara con Overpass; solo envía el bbox del recorte),
`scripts/audit_demanda_entradas.py` (demanda por entrada contra capacidad). Salidas en `results/audit-*.json`
y `results/overpass-signals-cut.json` (respuesta de Overpass del 13-12-2026).

## 0. Resumen

1. **Semáforos.** El conjunto modelado coincide con OSM en 44 de 49 cruces con semáforo del recorte, y no hay ningún
   semáforo modelado que OSM no tenga. Los 5 que faltan son **defectos del importador, no del mapa**: 4 se marcan como semaforizados y luego se descartan si todas sus
   aproximaciones quedan en un solo eje (fusiones, rampas, Y), y 1 por estar el semáforo a 45 m del cruce (umbral de 35 m). Pasa en 8
   cruces del recorte (46 en la conurbación). El más caliente es **Amunátegui / Ruta 5 Norte (2,9 % de la demora de la red)**.
   Los cruces de mayor demora (Eduardo de la Barra / Ruta 5 Norte, 16 %; Solari Magnasco / Ruta 5 Norte; Amunátegui / Estadio…)
   **no tienen semáforo en OSM**: el modelo es coherente con el mapa, pero el mapa no está verificado en terreno.
   Además el importador ignora las 25 relaciones de giro prohibido del recorte.
2. **Demanda.** «18.000 solicitudes/h» es un malentendido: son las solicitudes de **75 min** (calentamiento 15 + ventana 60).
   La demanda es **~14.300 veh/h** (hora 7, crecimiento 1,5), contra ~8.000–8.400 viajes terminados por hora. Ninguna entrada
   excede la capacidad física de su propio enlace (máximo 0,66, Ruta 5 Norte sur), pero el total no cabe en la red, y
   **no hay ni un conteo real** en el repo. La única referencia, el TMDA de Vialidad de la Ruta 5 (12.149 veh/día en ambos sentidos),
   es incompatible con 6.700 veh/h entrando por la Ruta 5 en la punta (ver 2.4).
3. **Aborto.** Existe desde el simulador Python: un vehículo se elimina tras 300 s de vida **y** más de 6 × su tiempo óptimo + 120 s
   (`core/src/sim.rs`, `despawn`). Se aborta el 5 % de los viajes ya con demanda ×0,4 y el 29 % con ×1,0. Es una válvula que
   mantiene ~1.500 vehículos dentro y manda el exceso a la cola de entrada, que no tiene tope (cola virtual).
4. **Sectores para E4.** Procedimiento reutilizable en 4.1; candidatos: Coquimbo centro, norte de La Serena (con reservas)
   y el centro-este de La Serena (solapa con el recorte actual).

## 1. Semáforos en la Ruta 5 y el corredor

### 1.1 Cómo se construyó el archivo de ciudad

`src/simulation/cities/osm_import.py`, recorte del Overpass de la conurbación descargado el **04-12-2026**
(`data/osm/la-serena-coquimbo.json`, consulta de `data/osm/README.md`, solo `highway=traffic_signals`; los
`crossing=traffic_signals` no se piden ni se usan). Reglas relevantes:

- Un nodo `traffic_signals` semaforiza el cruce si está **en** el cruce, o si está en una aproximación a **≤ 35 m**
  (`SIGNAL_SNAP_M`) del cruce de adelante (en calles de un sentido solo cuenta el extremo aguas abajo). Si no, es de medio tramo y
  se ignora (3 en el recorte).
- Se exige `legs >= 3` y no ser nodo de borde.
- Un cruce a ≤ 40 m de uno semaforizado (`COMPLEX_M`), con 2 entradas y 2 salidas, se **extiende** al complejo (2 en el recorte).
- **Etapas**: las aproximaciones se parten en dos grupos por eje (≥ 45° de diferencia con el eje principal). Si un grupo queda vacío,
  el cruce **se descarta como semáforo** (`signals_dropped_one_axis`; el cruce queda con prioridad). 8 en el recorte, 46 en la conurbación
  (de 244 cruces con semáforo en OSM, 19 %).
- No se leen `bridge/layer` (no hace falta: los pasos a desnivel no comparten nodo), **ni relaciones** (`type=restriction`): el
  Overpass del importador no las pide. En el recorte hay **25 relaciones de giro** (no_left_turn, only_straight_on, no_u_turn; varias
  `implicit=yes`) que el modelo ignora.

### 1.2 Contraste con OpenStreetMap (consulta en vivo, 13-12-2026)

Overpass, solo el bbox `-29.91475,-71.26733,-29.89677,-71.24661`: 104 nodos `highway=traffic_signals` (95 simples, 9 con
`traffic_signals=signal`) que agrupados a ≤ 45 m dan **49 cruces reales**; 81 nodos `crossing=traffic_signals` (semáforos
peatonales). El modelo tiene 52 nodos con semáforo en 44 complejos: **44 de los 49 cruces están modelados**, 0 controladores sin
respaldo en OSM, y de los 81 semáforos peatonales solo 9 caen a más de 60 m de un controlador (todos en torno a Amunátegui,
dentro de los cruces ya listados abajo), así que ignorarlos casi no importa aquí. (Nota: algunos nodos tienen ids de 2025–26; el
archivo del modelo es de 04-12-2026 y ya hay nodos más nuevos, p. ej. los 8 junto a Aguirre / Ruta 5.)

**Cruces con semáforo en OSM que el modelo no tiene** (los 5 grupos de la auditoría; 4 por «un solo eje», 1 por la distancia):

| # | Cruce (calles OSM) | lat, lon | Nodos OSM | Causa en el importador | Demora en el modelo |
|---|---|---|---|---|---|
| 1 | Av. Amunátegui / Ruta 5 Norte (2 nodos del modelo: `n583085235`, `n583085168`) | -29,90997, -71,25874 / -71,25899 | 5 | un solo eje: aproximaciones a 205°, 30° y 69° (Ruta 5 y Amunátegui a < 45°) | **2,9 %** de la red (n.º 8 de la lista) |
| 2 | Av. Libertad / Av. Puerta del Mar (`n991536434`, `n1914594735`) | -29,90209, -71,25997 y -29,90261, -71,26001 | 3 y 4 | un solo eje (calles de un sentido, 2–3 pistas) | fuera del top 25 |
| 3 | José Baró / Larraín Alcalde (`n583093521`) | -29,91261, -71,24903 | 1 | un solo eje (enlace `secondary_link`) | fuera del top 25 |
| 4 | Av. Amunátegui / Solari Magnasco (nodo del modelo `n10587505832`) | -29,90998, -71,25724 | 3 | el semáforo está a 45 m aguas arriba del cruce (> 35 m): se toma por medio tramo | 3,1 % (n.º 7) |
| – | Los otros 3 «un solo eje»: Aguirre / Libertad (-29,90561, -71,25886), Solari Magnasco (-29,91353, -71,25926), Cienfuegos (-29,90197, -71,24703) | | 4–9 | un solo eje, pero hay otro nodo del complejo con semáforo a < 60 m, así que el cruce cuenta como modelado | – |

Pesa sobre todo la fila 1: Amunátegui / Ruta 5 Norte es un nodo **sin semáforo por el que pasan 3.057 (Ruta 5) + 709 (Amunátegui) veh/h**
(flujos a nivel de encuesta, hora 7, `junction_flows_survey_level`) y está n.º 8 de la demora. Las filas 1–3 y la de abajo son el mismo defecto del importador (la fila 4 es otro umbral).

**Los 25 nodos con más demora** (Webster, c0, semillas 3001–3003; % de la demora dentro de la red; `results/audit-top-nodos.json`;
«señal OSM» = nodos `traffic_signals` a ≤ 30 m / a ≤ 80 m):

| # | Nodo (calles OSM) | Tipo en el modelo | lat, lon | % demora red | Señal OSM a ≤30 m / ≤80 m |
|---|---|---|---|---|---|
| 1 | Eduardo de la Barra / Ruta 5 Norte | prioridad (sin semáforo) | -29.90298, -71.25656 | 16.0 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 2 | Avenida Francisco de Aguirre / Ruta 5 Norte | semáforo | -29.90562, -71.25715 | 7.9 % | (modelado con semáforo) |
| 3 | Ruta 5 Norte / trunk_link | prioridad (sin semáforo) | -29.91041, -71.25893 | 4.8 % | 0 / 5 (cruces peatonales señalizados: 0 a ≤30 m) |
| 4 | Alberto Solari Magnasco / Ruta 5 Norte | prioridad (sin semáforo) | -29.91215, -71.25968 | 3.6 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 5 | Avenida Amunátegui / Avenida Estadio | prioridad (sin semáforo) | -29.90992, -71.25328 | 3.5 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 6 | Huanhualí / Ruta 5 Norte / trunk_link | semáforo | -29.91363, -71.26032 | 3.4 % | (modelado con semáforo) |
| 7 | Alberto Solari Magnasco / Avenida Amunátegui | prioridad (sin semáforo) | -29.90996, -71.25781 | 3.1 % | 0 / 4 (cruces peatonales señalizados: 0 a ≤30 m) |
| 8 | Avenida Amunátegui / Ruta 5 Norte | prioridad (sin semáforo) | -29.90997, -71.25874 | 2.9 % | 5 / 5 (cruces peatonales señalizados: 4 a ≤30 m) |
| 9 | Brasil / Parque Pedro de Valdivia | prioridad (sin semáforo) | -29.90220, -71.25617 | 2.8 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 10 | Eduardo de la Barra / Parque Pedro de Valdivia | prioridad (sin semáforo) | -29.90299, -71.25626 | 2.7 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 11 | Ruta 5 Norte / trunk_link | prioridad (sin semáforo) | -29.90622, -71.25671 | 1.9 % | 1 / 7 (cruces peatonales señalizados: 1 a ≤30 m) |
| 12 | Ruta 5 Norte | prioridad (sin semáforo) | -29.90822, -71.25755 | 1.8 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 13 | Juan de Dios Pení / Ruta 5 Norte | prioridad (sin semáforo) | -29.90720, -71.25680 | 1.5 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 14 | Camino Lateral Ruta 5 / Huanhualí | prioridad (sin semáforo) | -29.91372, -71.25983 | 1.5 % | 1 / 7 (cruces peatonales señalizados: 0 a ≤30 m) |
| 15 | Avenida Francisco de Aguirre / Avenida José Manuel Balmaceda | semáforo | -29.90597, -71.25015 | 1.4 % | (modelado con semáforo) |
| 16 | Alberto Solari Magnasco / Ruta 5 Norte | prioridad (sin semáforo) | -29.91181, -71.25954 | 1.4 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 17 | Ruta 5 Norte / trunk_link | prioridad (sin semáforo) | -29.91337, -71.26047 | 1.4 % | 2 / 3 (cruces peatonales señalizados: 1 a ≤30 m) |
| 18 | Avenida El Santo / Huanhualí | semáforo | -29.91407, -71.25661 | 1.2 % | (modelado con semáforo) |
| 19 | Avenida Estadio / Huanhualí | prioridad (sin semáforo) | -29.91443, -71.25444 | 1.1 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 20 | Avenida Francisco de Aguirre / Pedro Blanquier | prioridad (sin semáforo) | -29.90568, -71.25562 | 1.0 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 21 | Avenida Francisco de Aguirre / Ruta 5 Norte | semáforo | -29.90594, -71.25670 | 0.9 % | (modelado con semáforo) |
| 22 | Alberto Solari Magnasco / Huanhualí | semáforo | -29.91375, -71.25940 | 0.8 % | (modelado con semáforo) |
| 23 | Andrés Bello / Avenida Francisco de Aguirre | prioridad (sin semáforo) | -29.90595, -71.25326 | 0.8 % | 0 / 1 (cruces peatonales señalizados: 0 a ≤30 m) |
| 24 | Juan Antonio Ríos / Wenceslao Vargas | prioridad (sin semáforo) | -29.91337, -71.25367 | 0.7 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |
| 25 | Almirante Riveros / Avenida Estadio | prioridad (sin semáforo) | -29.91255, -71.25390 | 0.6 % | 0 / 0 (cruces peatonales señalizados: 0 a ≤30 m) |

Lectura:

- **19 de los 25 son nodos sin semáforo** y suman ~53 % de la demora (los 25 juntos, ~69 %) de la red. En 12 de ellos OSM **tampoco** tiene
  semáforos cerca (Eduardo de la Barra, Solari Magnasco, Amunátegui / Estadio, Pedro de Valdivia…): ahí el modelo reproduce
  lo que dice el mapa.
- Excepciones: **n.º 8** (semáforo OSM a ≤ 10 m, descartado por «un solo eje»), **n.º 7** (semáforo a 44 m, descartado por el
  umbral de 35 m) y los nodos de rampa **n.º 3, 11, 14, 17** (`Ruta 5 Norte / trunk_link`, Camino Lateral / Huanhualí), que
  quedan dentro de complejos con semáforo pero sin semáforo propio por la regla de fusión/divergencia: hay que mirarlos uno a uno.
- **Eduardo de la Barra / Ruta 5 Norte** (n.º 1, 16 %; y el n.º 10 pegado, 2,7 %): en OSM es una calle terciaria de 2 pistas que cruza a
  nivel, sin semáforo, la calzada norte de la Ruta 5 (3 pistas, un sentido, 60 km/h). Sus semáforos más cercanos están a > 80 m.
  **No pude verificar la realidad**: la búsqueda web no encontró nada de ese cruce. Sí encontré (sin fecha clara) una nota municipal
  que dice que se retiraron semáforos de Av. Aguirre, incluido el cruce con la Ruta 5, y la modernización de la Ruta 5 de Vialidad / concesión
  que plantea retirar todos los semáforos y hacer pasos bajo nivel (trincheras de Huanhualí a Aguirre). Pero OSM (hoy) sigue mostrando semáforos
  en Aguirre / Ruta 5 con nodos de 2025–26, lo que sugiere que existen. Hace falta **verificar en terreno o con Street View** los 4–5
  cruces de la Ruta 5 Norte de la tabla (n.º 1, 3, 4, 8, 16): si en realidad tienen semáforo, calle cortada o giros prohibidos
  (hay relaciones de giro en OSM que el importador ignora), el 16 % de demora es un artefacto.

### 1.3 Propuestas

| Propuesta | Esfuerzo | Impacto esperado |
|---|---|---|
| **S1.** Arreglar el descarte «un solo eje» en `osm_import.py`: si un grupo de etapas queda vacío, partir por calle/clase (vía principal contra el resto) o dar una etapa por aproximación; recuperar los 8 cruces (46 en la conurbación). Re-importar el recorte y repetir el diagnóstico (7 min). | 0,5–1 día | Alto para la pregunta de fondo: recupera Amunátegui / Ruta 5 (2,9 %) y sus vecinos; sube la fracción de demora en semáforos; cambia el archivo de ciudad (decisión del dueño). |
| **S2.** Subir `SIGNAL_SNAP_M` de 35 a 50–60 m solo para calles de ≥ 2 pistas, o medir el largo de la cola de almacenamiento. | 2 h | Medio-bajo (recupera Amunátegui / Solari Magnasco, n.º 7, 3,1 %); riesgo de semaforizar medios tramos. |
| **S3.** Verificación en terreno / Street View de los cruces n.º 1, 3, 4, 8, 16 de la Ruta 5 Norte (semáforo, giros permitidos, cierres de mediana). Anotar el resultado en una tabla del repo. | 2–3 h | **Decide si el 16 % de Eduardo de la Barra es real.** Es la acción de mayor palanca de toda la revisión. |
| **S4.** Leer las relaciones `type=restriction` (agregar `rel[type=restriction]` a la consulta y aplicar al `Movement`), 25 en el recorte. | 1–2 días | Medio: quita giros imposibles que hoy generan conflicto en cruces sin semáforo. |
| **S5.** Repetir la auditoría con el Overpass actual (nodos nuevos) cada vez que se re-importe. `audit_semaforos_osm.py` ya lo hace. | 0 | Mantenimiento. |

## 2. Demanda

### 2.1 De dónde sale el número

1. **EOD 2010** (SECTRA, Gran La Serena–Coquimbo): `src/simulation/cities/eod_import.py` → `data/demand/eod2010-laboral.json`:
   926.493 viajes expandidos, **214.609 viajes en vehículo** en un día laboral, 107 zonas. Perfil horario del vehículo: 10,4 % del día
   entre 7 y 8 h, 9,7 % entre 8 y 9, 8,3 % en la hora de almuerzo (13), 8,2 % a las 18.
2. **Crecimiento 2010→2026 = 1,5** (supuesto, `GROWTH_2010_2026`, sin conteos; parque automotriz nacional 2,96 → 6,73 M).
   Se aplica a los viajes urbanos; el tráfico interurbano (TMDA del MOP, 6.075 veh/día por sentido en la Ruta 5 y 1.952 en la
   Ruta 41, **sin** crecimiento) se suma por los accesos de la ciudad.
3. **Asignación estática** en la conurbación (`src/simulation/assignment.py`: caminos más cortos, BPR incremental por hora,
   capacidad = pistas × 1.800, la mitad en semáforos) y **matriz de cordón** del recorte
   (`data/demand/la-serena-aguirre-ruta5-cordon.json`): qué viajes entran, salen, cruzan o nacen dentro.
4. El escenario `c0` congela la **hora punta (7–8 h)** y la repite toda la corrida; la ventana controlada son 60 min tras 15 min de calentamiento.
5. **Las 18.000 solicitudes** (`requests` de `results/diag-demora.json`: 17.956–18.252) son las de **75 min**
   (900 s + 3.600 s). Por hora son **14.400**, y el cordón da 14.262 (12.878 entran por el borde + 1.386 nacen dentro). El
   «18.000/h» del encargo no es una tasa horaria.

Composición a las 7 h (veh/h, crecimiento 1,5; `scripts/audit_demanda_entradas.py`):

| Tipo | Urbano | Interurbano | Total |
|---|---|---|---|
| Entran y terminan dentro (inbound) | 6.699 | 172 | 6.871 |
| Cruzan el recorte (through) | 4.572 | 1.434 | 6.006 |
| Nacen dentro y salen (outbound) | 1.034 | 172 | 1.206 |
| Dentro a dentro | 180 | – | 180 |
| **Total** | **12.485** | **1.778** | **14.262** |

Relación entrada/salida de 6,5 : 1 (típico de punta de mañana hacia el centro, pero con crecimiento 1,5 incluido). Solo 10 zonas reciben todo
lo que entra; la zona 46 (centro, 52 ha) recibe 2.669 veh/h y la 56 1.795, repartidos en 4 puntos de destino cada una. El recorte es
el 3 % del área de la conurbación y toca (como origen, destino o paso) el 37 % de los viajes urbanos de esa hora.

### 2.2 Por entrada contra capacidad

Capacidad = pistas × 2.000 veh/h (motorway/trunk) o × 1.800 (resto; la medida con la mezcla es 1.646). Hora 7, crecimiento 1,5.

| Entrada | Pistas | Demanda veh/h (urb. / interurb.) | Cap. | Demanda/cap. |
|---|---|---|---|---|
| Ruta 5 Norte, sur (-29,91475, -71,26081) | 3 (trunk) | 3.974 (3.334 / 640) | 6.000 | 0,66 |
| Ruta 5 Norte, norte (-29,89677, -71,25608) | 3 (motorway) | 2.700 (2.048 / 652) | 6.000 | 0,45 |
| Diego de Almagro (E) | 2 | 1.209 | 3.600 | 0,34 |
| Anfión Muñoz (E) | 2 | 853 | 3.600 | 0,24 |
| Camino Lateral Ruta 5 (SO) | 2 | 649 | 3.600 | 0,18 |
| Isabel Bongarot (SE) | 1 | 631 | 1.800 | 0,35 |
| Av. Estadio (S) | 1 | 526 | 1.800 | 0,29 |
| Av. F. de Aguirre (E) | 2 | 450 | 3.600 | 0,13 |
| otras 15 entradas | 1–2 | 1–381 cada una | – | ≤ 0,21 |
| **Total entradas** | | **12.878** | 71.400 | – |

Salidas: Ruta 5 Norte sur (sale) 2.389 veh/h en 2 pistas (0,60), Ruta 5 Norte norte 1.201 (0,20); el resto ≤ 0,22.

**Ninguna entrada excede la capacidad de su propio enlace.** El problema no es el enlace de entrada sino que los vehículos tienen que
cruzar el recorte: los dos accesos de la Ruta 5 suman **6.674 veh/h** (5.382 urbanos + 1.292 interurbanos), y a la salida del cordón la Ruta 5 Norte (sur)
absorbe 2.389. Con cruces a nivel sin semáforo (Eduardo de la Barra, Solari Magnasco, Amunátegui / Estadio…) los 14.262 veh/h no caben: el modelo termina **7.800–8.400 viajes por hora** (8.900 con ×1,2: la red se satura en ~8.000–9.000), por eso quedan ~3.000 solicitudes
sin entrar y se aborta el 28 %. Con demanda ×0,6 la espera de entrada desaparece (4 % del total) y el TTI B abierto baja a 4,4.

### 2.3 Referencias reales en el repo

| Fuente | Qué dice | Uso |
|---|---|---|
| TMDA Vialidad, Ruta 5 Coquimbo–La Serena (2018) | 12.149 veh/día (dos sentidos) | contra 6.674 veh/h de entrada en la punta (2.4) |
| Concesión Ruta 5 Los Vilos–La Serena (2016–2019) | Estacionalidad mensual (febrero ≈ 2,2 × junio) | factor mensual, no nivel |
| `data/counts/plantilla-conteos.csv` | **vacía**: plantilla sin filas | – |
| EOD 2010 | 214.609 viajes/día, perfil horario | origen de la demanda |

**No hay conteos urbanos, ni de la UOCT ni propios.** `docs/plan-conteos.md` define el plan, pero nadie ha contado.

### 2.4 Banderas

1. **Ruta 5 contra su TMDA.** Si el TMDA del tramo es ~12.000 veh/día en ambos sentidos y la hora punta pesa 8–10 %, el flujo punta sería
   ~1.000–1.200 veh/h en ambos sentidos. El modelo mete 6.674 veh/h solo por los dos accesos, el 55 % del TMDA de **todo el día**. El tramo
   del TMDA (interurbano, 2018) no es el mismo que el urbano, que debe cargar más, pero el factor es de 5 o más: la **asignación estática**
   (cada viaje toma el camino más rápido y la Ruta 5 es la vía más rápida; BPR con 3 × 1.800 pistas casi no la penaliza, y los cruces a nivel de la Ruta 5 Norte no se modelan en la asignación) probablemente la sobrecarga.
   Es la bandera n.º 1 y se arregla con un conteo en la Ruta 5.
2. **Crecimiento 1,5 sin respaldo**: con demanda ×0,67 (equivale a crecimiento 1,0) la espera de entrada queda entre 4 % (×0,6) y 40 % (×0,8) de la demora. El crecimiento decide si hay
   saturación o no, y es un supuesto.
3. **Destinos concentrados**: 4 puntos por zona y 2.669 veh/h a la zona 46, sin estacionamiento ni búsqueda de él.
4. **Interurbano sin crecimiento y con el perfil horario de la EOD** (el perfil urbano), que no es el de una carretera.
5. **El recorte incluye el centro**: es un recorte con casi todo el tráfico «de paso» o «de llegada», lo que lo hace muy sensible a la
   asignación de la Ruta 5.

### 2.5 Calibración propuesta

**Sin datos nuevos (rápida).**
- **D1.** Barrido de crecimiento (1,0 / 1,2 / 1,5) con el diagnóstico de 7 min: mide cuánto cambia la fracción de demora en semáforos y la espera de entrada.
  No fija el valor, solo muestra el rango donde el modelo es operable. 2 h, bajo riesgo.
- **D2.** Cargar la Ruta 5 con una capacidad efectiva menor en la asignación (penalizar con su verdadera velocidad con cruces a nivel y dejar
  que los viajes urbanos se repartan por Aguirre / Amunátegui). 1 día. Impacto alto: cambia cuánto entra por la Ruta 5 (6.674 veh/h hoy).

**Con conteos (lo correcto).**
- **D3.** Factor por entrada: conteo horario de cada acceso (7–9 h, 12:45–14:15, 17:30–19:30) → escalar la tasa de cada entrada y de cada
  zona, por IPF (*iterative proportional fitting*) sobre la matriz de cordón, hasta GEH < 5 en 85 % de los conteos (`src/simulation/calibration.py` ya mide GEH;
  falta el ajuste de la matriz, ver `docs/plan-conteos.md` §6.4). 2–3 días tras recibir los datos.
- Un conteo mide el flujo servido, no la demanda: en un enlace congestionado subestima. Contar **aguas arriba de los cuellos** o sumar la cola observada.
- **Datos necesarios**: (a) conteos UOCT por movimiento a 15 min en los 7 cruces del recorte de `plan-conteos.md` (pago en UF o Transparencia, borrador en
  `docs/datos-trafico-la-serena-coquimbo.md`); (b) conteo en sección de la Ruta 5 (estaciones de la concesión/Vialidad, o desde una pasarela, ambos sentidos);
  (c) EOD 2022 de SECTRA (5.000 encuestas; por Transparencia); (d) tiempos de viaje reales (Google/TomTom, muestreo manual) para validar el TTI;
  (e) un martes de febrero en los cruces 1, 2, 8 y 9 para el factor de verano.
- **Mínimo**: 2 conteos de la Ruta 5 y 2 de Aguirre ya permiten D2/D3 a escala del recorte.

## 3. Regla de aborto y cola de entrada

### 3.1 Cómo es hoy

- **Aborto** (`core/src/sim.rs`, `despawn`, heredado de `Simulator._despawn_vehicles`): un vehículo se elimina si lleva más de `MAX_TRIP_S`
  = 300 s vivo **y** más de `TRIP_TIMEOUT_FACTOR` × tiempo óptimo + `MAX_TRIP_S/2,5` = **6 × óptimo + 120 s**; y también si queda fuera del mapa.
  El viaje abortado **sí entra** al TTI (`trip_timed`, con su tiempo hasta el aborto), pero desaparece de la red de golpe.
- **Entrada** (`core/src/spawn.rs`): cada punto de entrada tiene una cola física de hasta 50 (`MAX_ENTRY_QUEUE`) y reintenta cada 0,5 s; el exceso
  espera en una **cola virtual sin tope**. «La demanda nunca se descarta» (supuesto 10). `max_vehicles` = 3.000 no es el límite activo
  (dentro hay ~1.550).
- **TTI B abierto** = (tiempo de los terminados + abortados + en camino + espera de los que no han entrado) / (tiempo óptimo de los que ya
  salieron o van en camino). Los que esperan para entrar suman al numerador y **no tienen denominador** (su tiempo óptimo no se cuenta hasta entrar).

### 3.2 Efecto (datos de `results/diag-demora.json`, c0, Webster)

| Demanda | Entran/h | Terminan/h | Abortan/h | % abortados de los que entran | Cola virtual | TTI B abierto | TTI B cerrado |
|---|---|---|---|---|---|---|---|
| ×0,4 | 5.667 | 5.479 | 266 | 4,7 % | 0 | 2,49 | 2,48 |
| ×0,6 | 8.543 | 6.995 | 1.345 | 15,7 % | 45 | 4,42 | 4,32 |
| ×0,8 | 10.404 | 7.916 | 2.265 | 21,8 % | 955 | 7,02 | 6,06 |
| ×1,0 | ~11.400 | ~8.100–8.400 | ~3.300–3.600 | ~29 % | ~2.600 | 10,0 | – |
| ×1,2 | 12.823 | 8.898 | 3.730 | 29,1 % | 4.404 | 13,21 | 8,76 |

1. **Es una válvula de escape.** Los abortos mantienen los vehículos dentro en ~1.500 (con 6.000 de tope el TTI casi no cambia: 9,75 contra 10,02),
   empujan el exceso a la cola de entrada, y es esa cola la que domina el TTI B abierto (56 % de la demora). El control apenas mueve el
   TTI porque lo que decide el valor es la demanda y la espera para entrar, no los verdes.
2. **Esconde bloqueos.** Se abortan viajes incluso con demanda ×0,4 (5 %), con TTI de 2,5: hay vehículos que quedan atascados en lugares concretos.
   Un vehículo atrapado 30 min en Eduardo de la Barra se «resuelve» desapareciendo. No sabemos dónde se abortan.
3. **Los abortos cortan el tiempo de los peores viajes** (su razón real/óptimo queda en ~6–8): el TTI de los terminados y abortados subestima
   la congestión real, y como el aborto libera pista, el TTI de los terminados puede mejorar porque se abortan más viajes (el TTI abierto lo penaliza, el cerrado no).
4. **El numerador de la espera sin denominador** hace que el TTI B abierto mezcle dos cosas distintas: la lentitud de la red y el exceso de demanda.

### 3.3 Propuestas

| Opción | Qué hace | Esfuerzo | Impacto / riesgo |
|---|---|---|---|
| **A1.** Reportar por separado (sin tocar el núcleo) | Junto al TTI B abierto: TTI de **terminados**, razón de terminación (terminados / solicitudes), abortados, **cola de entrada** (vehículos y veh·h) y «demora por solicitud». El objetivo sigue siendo TTI B abierto, pero las comparaciones entre controles y entre sectores se hacen sobre el vector. | 0,5 día (Python: `env.py`, `validate_policy.py`) | Bajo riesgo; no cambia resultados, aclara cuándo un empate es real. **Recomendada primero.** |
| **A2.** Localizar los abortos | Muestrear cada 5 s los vehículos con `time_alive` > 240 s y guardar el nodo / calle (o registrar la posición al abortar en el núcleo). | 0,5 día | Dice si son bloqueos locales (Eduardo de la Barra) o saturación general; **decide si hay un error de red.** |
| **A3.** Quitar el aborto de congestión | Conservar solo «fuera del mapa» y un seguro de 1 h para vehículos muertos (se cuentan como fallo). Con demanda calibrada el aborto casi no ocurre (a ×0,4 hoy son 5 %, lo que A2 debe explicar). | 0,5 día en Rust + recompilar | Con la demanda actual la red se llena hasta 3.000 y se bloquea: **solo vale tras D1/D2 (demanda calibrada)**; si no, se vuelve gridlock. |
| **A4.** Desvío / renuncia en la entrada | Una solicitud que espera más de T (p. ej. 5–10 min) renuncia o toma otra entrada (los viajes de paso por la Ruta 5 pueden usar otro acceso); se cuenta como «demanda perdida» (métrica propia) y **no** se esconde. | 1–2 días | Más realista (los conductores no esperan 30 min en un borde, cambian de ruta/hora/modo); hay que definir T y el costo de la demanda perdida en el objetivo (decisión del dueño). |
| **A5.** Elección de ruta dentro de la red | Ya existe (`route_choice.py`, perfil *navigator*). Revisar su parámetro de ganancia mínima y el porcentaje de navegantes: es la forma realista de vaciar un cuello sin abortar. | 0,5 día de pruebas | Medio; ya está implementada. |

Recomendación: **A1 + A2 ahora**, A3 después de D1/D2, y A4 solo si el dueño quiere modelar renuncia (cambia el significado del objetivo).

## 4. Filtro para elegir el sector de E4

### 4.1 Prueba de sensibilidad (procedimiento reutilizable)

Dado un recorte de ciudad `city.json` con su cordón (`assignment.py`), demanda calibrada (al menos con la sección 2 resuelta) y 3 semillas
**pareadas** (las mismas en todos los planes: la desviación entre semillas es ~8 % del TTI, mayor que muchas diferencias entre planes):

1. **Recorte**: importar con `osm_import` y repetir `audit_semaforos_osm.py` (**sin semáforos descartados** y 0 cruces de la tabla de 1.2 sin explicar).
2. **Demanda**: `apply_eod_demand` + cordón; correr `audit_demanda_entradas.py` y confirmar ninguna entrada > 0,8 de su capacidad.
3. **Plan de referencia**: episodio con el plan de la ciudad (`fixed`) para medir los flujos por fase (`control.stage_lane_flows`).
4. **Planes**: Webster (ciclo mínimo 60), Webster ciclo 40 / 90 / 120, Webster con flujos sin ahogo (demanda ×0,6 ÷ 0,6), plan fijo de la red,
   **verdes iguales** y **verdes intercambiados** (el malo a propósito, como techo).
5. **Corridas**: cada plan × 3 semillas × 2 escenarios (`c0` y `punta-sube`), con el episodio de `env.py` (calentamiento 900 s + 3.600 s).
   El diagnóstico completo (72 episodios) tomó 7 min con 2 procesos; uno reducido (plan fijo, Webster, iguales, intercambiados, C=90: 15 episodios + 3 de detalle)
   toma ~2–3 min.
6. **Descomposición** de la demora (`scripts/diag_demora.py`, clases a–e, d1/d2 por tipo de nodo) y los 25 nodos con más demora (`audit_top_nodos.py`).
7. **Métricas del filtro** (todas sobre `c0` y `punta-sube`):

| Métrica | Definición | Aguirre hoy |
|---|---|---|
| M1. Espera de entrada | a / total | **56 %** (c0), 32 % (punta-sube) |
| M2. Demora en semáforos | (b + d1 + d2 en nodos con semáforo) / total | **12 %** (c0), 21 % (punta-sube) |
| M3. Demora en semáforos dentro de la red | igual / (total − a) | 28–36 % |
| M4. Rango razonable | (máx − mín) / TTI de Webster entre {Webster, C40, C90, C120, sin ahogo, CMA} | c0 8,7 %, punta-sube 11 % |
| M5. Holgura de mejora | (TTI Webster − mejor plan) / TTI Webster | 1,9 % / 2,6 % |
| M6. Perdedor | (TTI de «verdes iguales» − Webster) / Webster | +16 % / +20 % |
| M7. Saturación | percentil 90 de x en las fases de Webster | 0,43 |
| M8. Nodos calientes | n.º de los 10 con más demora que tienen semáforo | 2 de 10 |

   **Criterio sugerido** (el dueño lo fija; valores iniciales ajustables): pasa si **M1 ≤ 25 %** (si no, es un problema de demanda, no de semáforos),
   **M2 ≥ 40 %**, **M5 ≥ 5 %** (hay con qué ganarle a Webster; el rango M4 ≥ 10 % por sí solo no basta, porque lo inflan los planes malos),
   **M7 ≥ 0,6** y **M8 ≥ 5 de 10**. El del encargo (señal ≥ 40 % y rango ≥ 10 %) queda como M2 y M4/M5. **Aguirre hoy no pasa M1, M2, M5, M7 ni M8**: es lo que
   cuenta el diagnóstico, y el procedimiento lo dice con números.
8. **Reporte**: una tabla por sector con M1–M8 y el veredicto; si pasa en `c0` y `punta-sube`, entra a la lista.

Para reutilizar `diag_demora.py` en otro recorte hacen falta tres cambios menores (no hechos, es código de control): el parámetro `--city` (hoy
`Setup.city` = Aguirre), la ruta del plan de Webster (hoy `results/controls-la-serena-aguirre-ruta5-rust-g5-60.json`) y que `Topo` no asuma 52 controladores. ~0,5 día.

### 4.2 Candidatos (preselección con conteos estáticos del archivo de la conurbación, sin simular)

Mediciones en ventanas de ~2 × 2 km de `data/cities/la-serena-coquimbo.json` (198 semáforos modelados, 46 descartados por «un solo eje»):

| Ventana | Semáforos (modelados + descartados) | Cruces sin semáforo con vía troncal | Comentario |
|---|---|---|---|
| Aguirre / Ruta 5 (actual) | 52 + 8 | 21 | referencia |
| **Coquimbo centro** (S -29,97154, O -71,34667, N -29,95345, E -71,32594) | 35 + 12 | 5 | Casi sin Ruta 5: los pocos cruces sin semáforo son locales; trama densa (544 cruces de ≥ 3 ramas); Regimiento Arica / Miramar y Balmaceda / Talca están entre los cruces de más flujo del modelo (`plan-conteos.md` n.º 11 y 12). **Mejor candidato por limpieza del filtro**; cuidado con la topografía del centro y que los flujos de la EOD no se han contrastado. |
| **Norte de La Serena** (S -29,9037, O -71,25856, N -29,8856, E -71,23783) | 29 + 3 | 18 | Av. Islón / Los Libertadores (n.º 15 de flujo), cerca de la Ruta 5 y la salida norte: 18 cruces sin semáforo con troncal es el mismo riesgo que Aguirre. Candidato solo si se confirma en terreno que esos cruces son así. |
| **Centro-este de La Serena** (S -29,91727, O -71,26115, N -29,89917, E -71,24042) | 73 + 12 | 21 | La mayor densidad de semáforos (73 en 4 km²), con el eje Amunátegui (UOCT) y Balmaceda. **Solapa ~70 % con el recorte actual**: no es un sector nuevo sino una ampliación; útil si se quiere más semáforos sin cambiar de zona (bbox propio, mismas calles). |

Una ventana vecina de 2 × 2 km al este del centro (cuatro esquinas / Av. del Mar) tiene solo 16 semáforos: no sirve. Estos son los candidatos a
**pasar por 4.1**; ninguno se construyó. La corrida del filtro (`osm_import` + cordón + diagnóstico) cuesta ~1 día por sector con el cambio de `--city`.

## 5. Plan consolidado (esfuerzo e impacto)

| # | Acción | Esfuerzo | Impacto esperado | Orden |
|---|---|---|---|---|
| S3 | Verificar en terreno / Street View los cruces de la Ruta 5 Norte (Eduardo de la Barra, Solari Magnasco, Amunátegui) | 2–3 h | Decide si el 16 % de un solo cruce es real | 1 |
| A1 | Reportar TTI terminados, razón de terminación, aborto y cola de entrada por separado | 0,5 día | Claridad; sin cambio de modelo | 1 |
| A2 | Localizar dónde se abortan los vehículos | 0,5 día | Revela bloqueos locales | 1 |
| S1 | Arreglar el descarte «un solo eje» (8 cruces; 46 en toda la conurbación) | 0,5–1 día | Alto (cambia semáforos, y el re-diagnóstico) | 2 |
| D1 | Barrido de crecimiento 1,0 / 1,2 / 1,5 con el diagnóstico | 2 h | Rango operable de la demanda | 2 |
| D2 | Asignación con Ruta 5 más cargada de lo real: revisar capacidad / reparto | 1 día | Alto: baja la demanda en la Ruta 5 (6.674 veh/h hoy) | 3 |
| S4 | Leer relaciones de giro prohibido | 1–2 días | Medio | 3 |
| D3 | Calibración con conteos (IPF, GEH) | 2–3 días tras datos | Cierra el realismo; depende de conteos o UOCT | cuando haya datos |
| A3 / A4 | Quitar el aborto / desvío en la entrada | 0,5–2 días | Alto, pero cambia el objetivo | tras D1/D2 |
| F | Preparar `diag_demora.py` con `--city` y correr el filtro en 2–3 sectores | 0,5 día + 1 día por sector | Elegir E4 con datos | tras S1, D1 |

Si hay que ordenar por «qué cambia la conclusión»: S3 y S1 (¿los semáforos están bien en la red?), D1/D2 (¿la demanda es real?) y A2 (¿qué se atasca?)
pueden dar la vuelta al diagnóstico, y cuestan menos de 2 días en total.

## 6. Decisiones del dueño

1. **Verificación en terreno** de los cruces n.º 1, 3, 4, 8 y 16 de la Ruta 5 Norte (¿se hace por Street View, en terreno o se asume OSM?).
2. **Arreglo del importador (S1/S2)**: qué hacer con los cruces de un solo eje (partir por calle, por aproximación) y si el archivo de ciudad se regenera ya (cambia los resultados de E1–E3).
3. **Demanda**: ¿barrido de crecimiento (D1) y revisión de la asignación de la Ruta 5 (D2) ahora, o esperar a conteos? ¿Se piden los conteos (UOCT por pago o Transparencia, o video propio)? ¿Se pide la EOD 2022?
4. **Aborto y cola de entrada**: ¿A1 + A2 ahora? ¿Se quiere A4 (renuncia/desvío en la entrada, con «demanda perdida» en el objetivo) o se mantiene «la demanda nunca se descarta»?
5. **Criterio del filtro** (M1–M8): umbrales y cuáles son obligatorios.
6. **Sector E4**: cuáles de los 3 candidatos pasan a la prueba (recomendado: Coquimbo centro primero).
7. **Orden**: ¿filtro de E4 después de S1 + D1 (recomendado) o antes?

## 7. Límites de esta revisión

- Un solo recorte, 3 semillas; los nodos calientes son de episodios con Webster y c0.
- La comparación con OSM supone que OSM está bien: contiene errores y retrasos, y el archivo del modelo es de 04-12-2026. No se revisó la geometría
  (carriles, sentidos) ni los planes de semáforo (no hay datos de la UOCT).
- La comparación de la Ruta 5 con el TMDA es de órdenes de magnitud (tramos y años distintos, factor de hora punta supuesto).
- No se simuló nada nuevo salvo el episodio de 3 semillas que lista 25 nodos; las cifras de 3.2 salen de `results/diag-demora.json`.
- Búsquedas web: solo notas sueltas sobre la Ruta 5; no se pudo confirmar el estado actual de los semáforos en terreno.
