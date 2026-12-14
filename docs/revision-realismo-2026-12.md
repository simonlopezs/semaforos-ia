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

> **Actualización 14-12-2026**: el importador se corrigió, la demanda de la Ruta 5 se calibró con el TMDA y se repitió el
> diagnóstico, más Coquimbo centro: ver la sección 8, «Corredor corregido (v2)».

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

## 8. Corredor corregido (v2) — 14-12-2026

Decisiones del dueño del 13-12-2026: arreglar el importador y regenerar el recorte, calibrar la demanda solo con el TMDA,
reportar abortos y cola de entrada (A1 + A2), repetir el diagnóstico y pasar el filtro de E4 por Coquimbo centro. Nada se
entrenó. El archivo anterior quedó como `data/cities/la-serena-aguirre-ruta5-v1.json` (con su cordón `-v1-cordon.json`);
los scripts y tests de E1–E3 y las redes entrenadas apuntan a él, así que sus resultados se siguen reproduciendo.

### 8.1 Qué cambió

**Importador** (`src/simulation/cities/osm_import.py`, `data/osm/README.md`):

1. **Semáforos de un solo eje**: ya no se descartan; se parten en dos etapas por calle (`_split_fallback`: cada calle con
   nombre en un solo grupo, la mayor separación angular entre grupos). En el recorte se recuperan **8 cruces** (52 → **60**
   nodos con semáforo, 44 → **48** complejos): Amunátegui / Ruta 5 Norte (sus 2 nodos), Libertad / Puerta del Mar (2), Aguirre /
   Libertad, Solari Magnasco / enlace de Huanhualí, Cienfuegos / Cantournet y José Baró / Larraín Alcalde. Quedan 0 descartados.
2. **Distancia de asociación**: 35 m, o hasta **50 m** si el nodo no es de un cruce peatonal señalizado (sin etiqueta `crossing`
   y sin un nodo `crossing=traffic_signals` a menos de 15 m). En el recorte no agrega ninguno. **Amunátegui / Solari Magnasco no
   lleva semáforo de cruce**: los 3 nodos de OSM a 45–59 m son de un **cruce peatonal señalizado a mitad de cuadra** (nodos
   `crossing=traffic_signals` a 3–4 m, 27–31 m al oriente de Solari), no del cruce; asociarlos crearía un semáforo falso.
3. **Restricciones de giro de OSM** (25 relaciones del recorte, `data/osm/restricciones-la-serena-aguirre-ruta5.json`, Overpass
   del 14-12-2026, solo bbox): se leen las de nodo y de vía, también cuando la vía o el nodo quedan dentro de un cruce fusionado
   (cada movimiento se lee como la cadena de vías OSM que recorre). **24 de 25** se aplican → 30 movimientos prohibidos.
4. **Verificaciones en terreno** (`data/osm/verificacion-terreno.json`, supuesto A43): semáforo forzado y «solo derecha»
   (entrada y salida por la derecha: solo virajes a la derecha y los de frente de la vía mayor).
5. **Movimientos prohibidos en el simulador**: `intersections[].banned` → `Intersection.banned_movements`; el núcleo Rust no los
   exporta y, cuando una red tiene alguno, busca las rutas sobre calles dirigidas (A* por dir) y la elección de ruta en el camino
   los salta. Sin prohibiciones (v1, centro) se usa la búsqueda por nodos de antes: los resultados no cambian. Test:
   `test_routes_never_use_banned_turns` (0 rutas con un par sin movimiento). La asignación estática del cordón y el simulador
   Python los ignoran (A45).

Mismos nodos, calles, entradas y salidas que v1 (`results/diff-ciudad-aguirre-v1-v2.json`, `scripts/diff_ciudad.py`); cambian
los semáforos (+8) y **33 movimientos prohibidos en 17 nodos**:

| Nodo | lat, lon | Prohibidos (origen → destino, viraje) |
|---|---|---|
| **Eduardo de la Barra / Ruta 5 Norte** | -29,90298, -71,25656 | Ruta 5 (sur) → E. de la Barra (izq.); E. de la Barra → Ruta 5 (sur) (izq.); E. de la Barra → E. de la Barra (retorno) [solo derecha]; los 2 retornos de la Ruta 5 por el bandejón [OSM 9873655, 14491559] |
| **Avenida Amunátegui / Ruta 5 Norte** (2 nodos) | -29,90997, -71,25874 / -71,25899 | Amunátegui → Amunátegui (retorno, ×2); Amunátegui → Ruta 5 (izq.); Ruta 5 → Amunátegui (izq.); Amunátegui → Ruta 5 (der., `only_straight_on`) |
| Alberto Solari Magnasco / Ruta 5 Norte | -29,91215, -71,25968 | **ninguno: ya era solo derecha** (Solari son ramales de un sentido que salen y entran a la calzada; no hay cruce ni izquierda) |
| Solari Magnasco / Huanhualí | -29,91375, -71,25940 | 6 virajes a la izquierda por el bandejón |
| Aguirre / O'Higgins / Cienfuegos | -29,90619, -71,24868 | Aguirre → Aguirre (retorno); O'Higgins → Aguirre y → Cienfuegos (izq.) |
| Aguirre / Ruta 5 Norte (2 nodos) | -29,90563 / -29,90594, -71,2567 | Aguirre → Ruta 5 (der.); Ruta 5 → Aguirre (der.) (`only_straight_on`) |
| El Santo / Juan de Dios Pení / P. P. Muñoz | -29,90720, -71,25448 | Pení → El Santo (der.); P. P. Muñoz → Pení (izq.) |
| Cirujano Videla / Cruz del Molino / P. P. Muñoz | -29,89734, -71,25352 | enlace → Cruz del Molino (izq.); Cruz del Molino → Cirujano Videla (izq.) |
| Otros 8 nodos (Solari / Amunátegui, Cantournet / Cienfuegos, Aguirre / P. P. Muñoz, Aguirre / Larraín Alcalde, 4 en Cruz del Molino) | | 1 cada uno (retornos y virajes de OSM) |

**Los tres nodos de la Ruta 5 verificados en Street View:**

- **Amunátegui / Ruta 5 Norte**: ahora **con semáforo** (complejo de 2 nodos, etapas Amunátegui | Ruta 5), y con 5 virajes
  prohibidos por OSM.
- **Solari Magnasco / Ruta 5 Norte**: sin cambios; el modelo ya era solo derecha (salida en diverge, entrada en merge con ceda el paso).
- **Eduardo de la Barra / Ruta 5 Norte**: **OSM dibuja una abertura del bandejón** (vía 222406689, 12 m, de doble sentido) con
  dos restricciones que prohíben solo los retornos: según OSM se puede entrar y salir virando a la izquierda. El importador
  fusiona las dos calzadas en un nodo, así que v1 permitía cruzar la Ruta 5 y además los retornos. Se aplicó lo visto en Street
  View (solo derecha): quedan Ruta 5 de frente en los dos sentidos, Ruta 5 (norte) → E. de la Barra y E. de la Barra → Ruta 5
  (norte), ambos a la derecha. **Contradice a OSM: decisión del dueño (verificar en terreno).**
- **Regla general del bandejón**: el importador solo une dos calzadas si OSM tiene una vía entre ellas (una abertura); si no la
  hay, la calle menor toca solo la calzada cercana y los sentidos únicos ya dejan solo la derecha. Revisé todos los nodos sin
  semáforo de la Ruta 5 en v2: los movimientos de cruce o izquierda que quedan son entradas y salidas de enlaces (`trunk_link`),
  retornos por enlaces dibujados en OSM y una calle (`unclassified`, -29,90878, -71,25851) que entra por la izquierda a la
  calzada. Ninguno cruza la Ruta 5 sin abertura en OSM.

**Demanda** (`data/demand/la-serena-aguirre-ruta5-calibracion.json`, `eod_demand._calibrate_entries`, A39–A42): las dos entradas
de la Ruta 5 llevan TMDA × K × D en la hora punta: 12.149 × 0,10 = 1.215 veh/h en ambos sentidos → **729 veh/h** la entrada sur
(sentido punta, D = 0,6) y **486** la norte, contra 3.974 y 2.700 (factores **0,183** y **0,180**, el mismo en todas las horas).
La demanda de la hora 7 baja de 14.398 a **8.939 veh/h**; la hora más cargada de la tabla pasa a ser la 18 (11.266), así que `c0`
congela la hora 7 (`static_hour = 7`) para comparar la misma punta. Las demás entradas no se tocaron (ninguna pasaba de 0,35 de
su capacidad). Sin crecimiento 2018 → 2026: el TMDA interurbano probablemente es un piso para el tramo urbano.

**Métricas (A1 + A2)**: `run_episode`, `validate_policy.py` y `diag_demora.py` reportan además viajes terminados y su TTI,
abortados (el núcleo cuenta por calle dirigida dónde se aborta cada uno y los que salen del mapa), razón de terminación,
cola de entrada y demora por solicitud. La regla de aborto sigue igual.

**Plan de Webster** del corredor v2: mismo método (`compare_controls.py --engine rust --min-green 5 --max-green 60
--static-hour 7`, semillas 1–5) → `results/controls-la-serena-aguirre-ruta5-v2-rust-g5-60.json`. Sigue en el **piso de 60 s**
en los 48 grupos (ciclo sin piso 23–39 s, media 28). El plan fijo de la red son 30 s por etapa; no depende de los controladores.

### 8.2 Descomposición antes y después (Webster, media de 3 semillas, % del total)

`results/diag-demora.json` (v1), `results/diag-demora-v2-red-sola.json` (red v2 con la demanda de v1, para separar efectos),
`results/diag-demora-v2.json` (v2 completo).

| Recorte · escenario | TTI B abierto | Total veh·h | a. espera de entrada | d1 | d2 | b. semáforo | c. sin semáforo | Semáforos / total | Semáforos / red |
|---|---|---|---|---|---|---|---|---|---|
| v1 · c0 | 10,02 | 2.873 | 55,9 % | 6,1 | 6,1 | 9,2 | 22,6 | 12,2 % | 27,6 % |
| red v2, demanda v1 · c0 | 11,46 | 3.196 | 62,0 % | 5,1 | 5,2 | 10,0 | 17,7 | 13,3 % | 35,0 % |
| **v2 · c0** | **3,83** | **602** | **14,8 %** | 11,0 | 9,2 | 27,6 | 37,0 | **33,8 %** | **39,6 %** |
| v1 · punta-sube | 6,10 | 1.408 | 31,5 % | 10,9 | 11,1 | 15,4 | 31,0 | 21,2 % | 31,0 % |
| red v2, demanda v1 · punta-sube | 7,46 | 1.708 | 41,3 % | 8,9 | 9,7 | 15,1 | 25,0 | 22,1 % | 37,6 % |
| **v2 · punta-sube** | **3,12** | **377** | **8,3 %** | 12,1 | 10,8 | 34,0 | 34,2 | **42,9 %** | **46,8 %** |

Viajes (Webster, ventana de 60 min):

| | Solicitudes/h | Terminados | Abortados | Cola de entrada al final | TTI de los terminados | Demora por solicitud |
|---|---|---|---|---|---|---|
| v1 · c0 | ~14.400 | 8.436 | 3.255 | 2.836 | – | – |
| red v2, demanda v1 · c0 | 14.538 | 8.044 (55 %) | 3.234 | 3.378 | 6,44 | 791 s |
| **v2 · c0** | **9.031** | **7.735 (86 %)** | **807** | **162** | **3,14** | **240 s** |
| **v2 · punta-sube** | 7.882 | 6.738 (85 %) | 390 | 95 | 2,63 | 172 s |

**Dónde se aborta (A2, v2 · c0, por semilla)**: Av. Estadio llegando a Amunátegui / Estadio (117), Andrés Bello llegando a Aguirre
(80), Ruta 5 llegando a Aguirre (28), Juan Antonio Ríos / Estadio (27), Pedro Blanquier / Aguirre (19): **bloqueos locales en
cruces sin semáforo de calles menores que entran a ejes con prioridad**, no saturación general.

**Los 10 nodos con más demora (v2 · c0)**: Amunátegui / Estadio (8,4 %, sin semáforo), Aguirre / Pedro Blanquier (4,3 %, sin),
Almirante Riveros / Estadio (3,9 %, sin), **Amunátegui / Ruta 5 (3,5 %, con)**, Ruta 5 / enlace (3,4 %, sin), El Santo / Huanhualí
(con), Aguirre / P. P. Muñoz (con), Aguirre / Los Carrera (con), Estadio / Huanhualí (sin), Aguirre / enlace (sin): **4 de 10 con
semáforo**. Eduardo de la Barra / Ruta 5 salió del top 10 (era el 16 %), pero **por la demanda, no por la prohibición**: con la red
v2 y la demanda de v1 sigue primero (18,6 %); su demora era la cola de la Ruta 5 sobrecargada.

Lectura: casi todo el cambio lo hace la **demanda**. La red v2 sola empeora un poco (TTI 10,0 → 11,5: los 8 semáforos nuevos y
los desvíos por giros prohibidos agregan demora con la Ruta 5 sobrecargada). Con la Ruta 5 en su TMDA la red ya no está
sobresaturada: la espera de entrada baja de 56 % a 15 %, los abortos de 3.255 a 807, la demora total de 2.873 a 602 veh·h, y la
demora en semáforos pasa a ser **un tercio del total** (12 % → 34 %; 21 % → 43 % en punta-sube).

### 8.3 Sensibilidad al plan (v2, TTI B abierto, media de 3 semillas pareadas, % contra Webster)

| Plan | Ciclos | v2 c0 | % | v2 punta-sube | % | (v1 c0 %) | (v1 punta-sube %) |
|---|---|---|---|---|---|---|---|
| Webster (piso 60 s) | 60 | 3,83 (0,05) | 0 | 3,12 (0,12) | 0 | 0 | 0 |
| Webster ciclo 40 | 40 | 3,83 (0,03) | −0,0 | 3,01 (0,05) | −3,4 | −0,1 | −2,6 |
| Webster ciclo 90 | 77–90 | 3,87 (0,09) | +1,0 | 3,58 (0,19) | +15,4 | +3,4 | +8,5 |
| Webster ciclo 120 | 77–120 | 4,00 (0,17) | +4,4 | 3,55 (0,04) | +14,0 | +4,3 | +3,3 |
| Plan fijo de la red (30 s) | – | 4,19 (0,11) | +9,4 | 3,36 (0,03) | +7,9 | +12,0 | +20,9 |
| Verdes iguales, ciclo 60 | 60 | 4,22 (0,29) | +10,2 | 3,32 (0,28) | +6,8 | +16,1 | +19,8 |
| Todos los verdes en 5 s | 22 | 6,55 (0,15) | +70,9 | 4,86 (0,16) | +56,3 | +54,2 | +73,2 |
| Verdes intercambiados | 60 | 7,74 (0,16) | +102,1 | 6,13 (0,10) | +96,7 | +82,6 | +116,1 |

Barrido de demanda (v2, Webster, c0): TTI B abierto 1,96 / 2,06 / 2,90 / 3,83 / 5,29 con ×0,4 / 0,6 / 0,8 / 1,0 / 1,2; espera de
entrada 0 / 1 / 5 / 15 / 29 %. Diagnóstico de Webster (flujos del plan fijo): Y media 0,15 (máx. 0,41), x con Webster media 0,18,
p90 **0,34**, máx. 0,58.

### 8.4 Filtro M1–M8

| Métrica | v1 c0 / punta-sube | **v2 c0 / punta-sube** | Coquimbo centro c0 / punta-sube | Criterio |
|---|---|---|---|---|
| M1 espera de entrada | 56 % / 32 % | **15 % / 8 %** ✔ | 71 % / 64 % (ver 8.5) | ≤ 25 % |
| M2 demora en semáforos / total | 12 % / 21 % | **34 % / 43 %** (✗ / ✔) | 11 % / 14 % | ≥ 40 % |
| M3 semáforos / red | 28 % / 31 % | 40 % / 47 % | 36 % / 39 % | – |
| M4 rango razonable | 8,7 % / 11 % | 4,4 % / 18,5 % | 8,1 % / 10,0 % | – |
| M5 holgura sobre Webster | 2,2 % / 2,8 % | **0 % / 3,5 %** ✗ | 0 % / 9,2 %¹ | ≥ 5 % |
| M6 verdes iguales | +16 % / +20 % | +10 % / +7 % | +1 % / −4 % | – |
| M7 x p90 (Webster) | 0,43 | **0,34** ✗ | 0,40 ✗ | ≥ 0,6 |
| M8 nodos calientes con semáforo | 2 / 3 de 10 | **4 / 6 de 10** | 4 / 5 de 10 | ≥ 5 |

¹ Webster ciclo 120 en punta-sube (5,69 contra 6,27), pero con desviación entre semillas de 0,84: no es distinguible del ruido; en
c0 el mismo plan es +8 %.

### 8.5 Coquimbo centro (E4)

Mismo pipeline: `osm_import` corregido sobre el Overpass de la conurbación (bbox S -29,97154, O -71,34667, N -29,95345,
E -71,32594; restricciones en `data/osm/restricciones-coquimbo-centro.json`) → `data/cities/coquimbo-centro.json`: 702 cruces,
1.042 calles, 78 nodos de borde, **44 nodos con semáforo en 37 complejos** (9 recuperados por la regla de un solo eje; 3 siguen
descartados porque tienen una sola aproximación), 41 movimientos prohibidos (34 de 37 restricciones). Cordón con `assignment.py`
sobre la conurbación (`data/demand/coquimbo-centro-cordon.json`, 8 min), demanda EOD, crecimiento 1,5, y la misma regla del TMDA
para sus dos entradas de la Ruta 5 (1.358 y 1.025 → 729 y 486 veh/h, `coquimbo-centro-calibracion.json`). Hora 7: 9.172 veh/h.
Webster (`results/controls-coquimbo-centro-rust-g5-60.json`): 37 grupos, ciclo común 63 s, un grupo con Y = 0,72 (ciclo sin piso
81 s). Diagnóstico: `results/diag-demora-coquimbo-centro.json`.

| Plan | c0 | % | punta-sube | % |
|---|---|---|---|---|
| Webster (63 s) | 8,67 (0,43) | 0 | 6,27 (0,26) | 0 |
| Webster ciclo 40 / 90 / 120 | 8,88 / 8,70 / 9,37 | +2,5 / +0,3 / +8,0 | 6,28 / 6,32 / 5,69 | +0,8 / +1,0 / −9,0 |
| Plan fijo (30 s) | 8,86 | +2,4 | 5,88 | −5,8 |
| Verdes iguales | 8,75 | +0,9 | 6,00 | −3,9 |
| Todos en 5 s | 11,15 | +28,8 | 7,29 | +16,5 |
| Verdes intercambiados | 11,04 | +27,6 | 7,27 | +16,0 |

Descomposición (Webster, c0): espera de entrada **70,5 %**, semáforo 8,5 %, sin semáforo 13,8 %, d1 + d2 7 %; terminan 6.429 de
9.203 solicitudes (70 %), 1.137 abortados, cola de entrada de 2.008 al final. **La espera de entrada no depende de la demanda**
(69–72 % de ×0,4 a ×1,2): es un **artefacto del recorte**. A los 45 min (semilla 3001) el 86 % de la cola está en tres entradas cuyo
tramo de borde mide **10–21 m** antes del primer cruce (Ruta 5 desde La Serena, 21 m hasta el semáforo de Santa Ester; Av. Arturo
Alessandri, 11 m; 12 de Febrero, 10 m): el vehículo nace detenido en un tramo donde caben 2–4 autos, y la entrada no da más de lo
que el cruce deja salir de ese tramo. El recorte de Aguirre tiene el mismo problema en 22 de 45 entradas, pero en calles menores;
sus entradas grandes (Ruta 5) miden cientos de metros. Abortos: Francisco Varela / Juan Agustín Alcalde y Alcalde / Melgarejo
(bloqueos locales).

**Veredicto de Coquimbo centro: no pasa** (M1 por el artefacto, M2 11–14 %, M5 0 % en c0, M7 0,40), y los semáforos tienen
**aún menos palanca que en Aguirre**: hasta los planes malos (verdes iguales, plan fijo) quedan a ±6 % de Webster y el peor
posible cuesta +16–29 %. Antes de un veredicto justo hay que arreglar las entradas cortas (decisión 4 abajo).

### 8.6 ¿Los semáforos son ahora una palanca en el corredor?

**Pesan más, pero siguen sin dar margen para ganarle a Webster.** Con la demanda en su TMDA, la demora en semáforos es un tercio
del total (43 % en punta-sube) y la red ya no está sobresaturada: un plan malo duele (+10 % verdes iguales, +100 % intercambiados),
y en punta-sube los planes razonables se separan hasta 18 %. Pero **Webster sigue siendo el mejor plan**: el mejor alternativo le
gana 0 % en c0 y 3,5 % en punta-sube (ciclo 40), dentro del ruido entre semillas; los semáforos siguen holgados (x p90 = 0,34, Y
media 0,15, ciclo en el piso de 60 s en los 48 grupos). La única palanca grande hacia arriba sería **acortar el ciclo bajo 60 s** o
actuar en los cruces sin semáforo, donde está el 37 % de la demora y la mayor parte de los abortos (Amunátegui / Estadio, Andrés
Bello / Aguirre, Pedro Blanquier / Aguirre). Por el filtro, Aguirre v2 pasa M1 y (en punta-sube) M2 y M8, y no pasa M5 ni M7:
**un control adaptativo no tiene de dónde sacar más de ~3 % aquí**.

### 8.7 Decisiones del dueño

(Resueltas el 13-12-2026 las decisiones 1, 3 y 5, y fijado seguir en Aguirre v2 sin E4: ver 8.8.)

1. **Eduardo de la Barra / Ruta 5**: OSM tiene una abertura del bandejón con viraje a la izquierda; el modelo aplica «solo
   derecha» por Street View. ¿Se confirma en terreno o se vuelve a OSM? (Con la demanda v2 el cruce ya no está entre los 10 con más demora.)
2. **TMDA**: K = 0,10, D = 0,6, sin crecimiento 2018 → 2026 y el tramo interurbano aplicado al urbano (A39–A41). ¿Se acepta, o se
   prueba crecimiento ×1,2–1,3? Con ×1,2 la espera de entrada sube a 29 %.
3. **Hora del escenario estático**: tras calibrar, la hora más cargada es la 18; `c0` usa la 7 (A42). ¿Se agrega un escenario de la tarde?
4. **Entradas cortas de los recortes**: alargar virtualmente los tramos de borde de menos de ~60 m (o correr el borde a la calle
   siguiente) antes de repetir el filtro en Coquimbo centro (y revisar Aguirre, 22 de 45 entradas cortas en calles menores).
5. **Piso de ciclo de 60 s**: Webster pide 23–39 s; ¿se permite bajar el piso (ciclo 40 ya empata o mejora)?
6. **Cruces sin semáforo con bloqueos** (Amunátegui / Estadio, Andrés Bello / Aguirre, Pedro Blanquier / Aguirre): revisar en
   Street View si tienen semáforo, pare o giros prohibidos, como se hizo con la Ruta 5.
7. **Regla de aborto (A3)**: con la demanda v2 se aborta el 9 % de las solicitudes (807/h), concentrado en esos cruces. ¿Se quita
   ahora (la red ya no se llena) o después de la decisión 6?
8. **E4**: Aguirre v2 y Coquimbo centro no pasan M5 / M7. ¿Se sigue buscando sector (norte de La Serena, centro-este), se cambia
   el criterio o se replantea el objetivo (ciclos cortos, cruces sin semáforo)?

### 8.8 v2 con ciclo 40 s y punta tarde (14-12-2026)

Decisiones del dueño del 13-12-2026 sobre las de 8.7: (1) **Eduardo de la Barra / Ruta 5 Norte, solo derecha: confirmado por el
dueño** (conocimiento del terreno; contradice la abertura de OSM; ya no es «probable», `verificacion-terreno.json` y A43);
(3) escenario de la tarde; (5) **ciclo mínimo 40 s**; (4) seguir en Aguirre v2, sin E4 por ahora. Nada se entrenó.

**Qué cambió** (A46, A47):

- `control.MIN_CYCLE_S = 40` (antes 60 fijo): es el piso del ciclo común de `webster_greens`, y el único piso de ciclo del repo.
  `set_plan` y los controladores adaptativos (max-pressure, actuado, la red) solo acotan el verde por etapa (5–60 s), y no hay
  fase peatonal modelada, así que no hay otro mínimo que ajustar; el verde mínimo de 5 s por etapa se respeta (con 4 etapas el
  piso efectivo sube a 44 s). `compare_controls.py --min-cycle 60` reproduce los planes de v1.
- `punta-tarde` (estática, hora 18) y `punta-tarde-sube` (ventana 17:30–18:30, calentamiento desde 17:15) en
  `src/ai/scenarios.py`. La tabla de la EOD sí lo soporta: 17 h = 6.123, **18 h = 11.266**, 19 h = 7.673 veh/h, así que la
  ventana sube de 6.123 a 11.266 veh/h. El salto de la 18 es brusco (+84 % sobre la 17): puede ser ruido de la muestra de la
  encuesta, no una punta real.
- Scripts: `validate_policy.py` y `scripts/webster_tod.py` ganan `--city`; `validate_policy.py` además `--static-hour`,
  `--webster` y `--webster-tod`; `scripts/diag_demora.py` gana `--scenarios` y `--flows-sc`. Las opciones viajan en cada trabajo
  (los procesos del pool son `spawn`, no heredan variables de módulo).

**Planes de Webster** (semillas 1–5, `static_hour` 7 / 17 / 18 / 19; `results/controls-la-serena-aguirre-ruta5-v2-rust-g5-60-c40.json`,
`...-c40-h18.json`, `results/webster-tod-aguirre-v2.json`):

| Hora de la tabla | Ciclo común | Verde medio | Grupos con ciclo propio > 40 s |
|---|---|---|---|
| 7 (c0, punta-sube) | **40 s** en los 60 nodos (era 60) | 14,0 s | ninguno (máx. 38,96 s) |
| 17 | 40 s | 14,0 s | ninguno |
| 18 (punta-tarde) | **49 s** | 18,6 s | 1 grupo pide 48,4 s |
| 19 | 58 s | 26,1 s | – |

El plan de la 7 de `controls-…-c40.json` y el de `webster-tod-aguirre-v2.json` son idénticos (diferencia 0 s); el de la 18 también.
`punta-sube` usa el plan de la 7; `punta-tarde` el de la 18; `punta-tarde-sube` el de la 17 hasta las 18:00 y luego el de la 18.

**Descomposición de la demora (Webster, media de 3 semillas 3001–3003, % del total)** — `results/diag-demora-v2-c40.json`,
`results/diag-demora-v2-c40-tarde.json`:

| Escenario | TTI B abierto | Total veh·h | a. espera de entrada | d1 | d2 | b. semáforo | c. sin semáforo | Semáforos / total | Semáforos / red |
|---|---|---|---|---|---|---|---|---|---|
| c0 (hora 7, ciclo 40) | 3,67 | 557 | 11,2 % | 12,2 | 9,1 | 30,1 | 37,0 | **37,8 %** | 42,6 % |
| (c0 con piso 60 s, 8.2) | 3,83 | 602 | 14,8 % | 11,0 | 9,2 | 27,6 | 37,0 | 33,8 % | 39,6 % |
| punta-sube | 3,10 | 382 | 13,7 % | 11,3 | 9,3 | 33,1 | 32,0 | **40,3 %** | 46,6 % |
| (punta-sube con piso 60 s) | 3,12 | 377 | 8,3 % | 12,1 | 10,8 | 34,0 | 34,2 | 42,9 % | 46,8 % |
| **punta-tarde (hora 18, ciclo 49)** | **7,80** | **1.672** | **53,9 %** | 4,5 | 5,4 | 18,3 | 17,8 | **22,4 %** | 48,6 % |

Viajes (Webster, 10 semillas 3001–3010, `results/validation-v2-c40.json`): c0 7.648 terminados (85 % de las solicitudes), 800
abortados, cola final 167; punta-sube 6.813 (86 %), 340, 103; **punta-tarde 7.612 (68 %), 1.672 abortados, cola final 1.555 veh,
530 s de demora por solicitud** (c0: 233 s). El ciclo de 40 s mejora el Webster de la mañana poco (TTI −4 % en c0, −1 % en
punta-sube con las mismas semillas) y deja sin cambios el reparto de la demora.

**La tarde no es un problema de semáforos.** A los 60 min la cola de entrada tiene 1.425 vehículos en una semilla (3001), y el
99 % está en **4 entradas**: Av. Francisco de Aguirre (578 en cola, 124 m de tramo, el más viejo espera 2.975 s, o sea toda la
ventana), Pedro Blanquier (532, 65 m), Camino Lateral Ruta 5 (184, 15 m) y Eduardo de la Barra (127). Son entradas cuya demanda
de la hora 18 supera lo que el tramo deja salir; el primer nodo de varias es un cruce **sin semáforo**. Abortos: Aguirre / José
Manuel Balmaceda, Juan Lagarrigue / Pedro Blanquier, Huanhualí, Amunátegui / Ruta 5. Y la hora 18 de la EOD es 1,8 veces la 17 y
1,5 veces la 19: sospechosa. La Ruta 5 conserva el mismo factor TMDA que de mañana (A41), sin invertir el sentido punta.

**Sensibilidad al plan (TTI B abierto, media de 3 semillas pareadas, % contra Webster del escenario)**:

| Plan | Ciclos | c0 | % | punta-sube | % | punta-tarde | % |
|---|---|---|---|---|---|---|---|
| Webster (40 s / 40 s / 49 s) | 40 / 40 / 49 | 3,67 (0,10) | 0 | 3,10 (0,17) | 0 | 7,80 (0,25) | 0 |
| Webster ciclo 40 | 40 | 3,83 (0,03) | +4,3 | 3,01 (0,05) | −2,8 | 8,11 (0,16) | +4,0 |
| Webster ciclo 60 | 60 | 3,94 (0,15) | +7,2 | 3,14 (0,04) | +1,6 | 7,65 (0,16) | −1,7 |
| Webster ciclo 90 | 77–90 | 3,87 (0,09) | +5,4 | 3,58 (0,19) | +15,5 | 8,27 (0,42) | +6,0 |
| Webster ciclo 120 | 77–120 | 4,00 (0,17) | +9,0 | 3,55 (0,04) | +14,6 | 8,14 (0,31) | +4,5 |
| Plan fijo de la red (30 s) | – | 4,19 (0,11) | +14,2 | 3,36 (0,03) | +8,5 | 8,14 (0,29) | +4,4 |
| Verdes iguales, ciclo 60 | 60 | 4,22 (0,29) | +14,8 | 3,32 (0,28) | +7,7 | 8,07 (0,07) | +3,6 |
| Todos los verdes en 5 s | 22 | 6,55 (0,15) | +78,2 | 4,86 (0,16) | +56,7 | 10,02 (0,52) | +28,4 |
| Verdes intercambiados | 40 / 40 / 49 | 7,21 (0,20) | +96,7 | 5,74 (0,17) | +85,2 | 10,08 (0,11) | +29,4 |

Los planes «Webster ciclo N» se calculan con los flujos de las semillas 3001–3003 y el Webster de referencia con los de 1–5: el
«Webster ciclo 40» (el mismo ciclo de 40 s) difiere +4,3 % en c0 y −2,8 % en punta-sube **solo por la estimación de los flujos**,
así que **±4 % es el ruido de comparar planes**, y los «mejores» de −1,7 % y −2,8 % no se distinguen de él.

**Filtro M1–M8**:

| Métrica | c0 | punta-sube | punta-tarde | Criterio |
|---|---|---|---|---|
| M1 espera de entrada | 11 % ✔ | 14 % ✔ | **54 %** ✗ | ≤ 25 % |
| M2 demora en semáforos / total | 37,8 % ✗ | **40,3 %** ✔ | 22,4 % ✗ | ≥ 40 % |
| M3 semáforos / red | 43 % | 47 % | 49 % | – |
| M4 rango razonable | 8,9 % | 18,6 % | 7,9 % | – |
| M5 holgura sobre Webster | **0 %** ✗ | **3,1 %** ✗ | **1,8 %** (ruido) ✗ | ≥ 5 % |
| M6 verdes iguales | +14,9 % | +7,1 % | +3,5 % | – |
| M7 x p90 (Webster) | **0,40** ✗ | – | **0,45** ✗ | ≥ 0,6 |
| M8 nodos calientes con semáforo | 5 ✔ | 5 ✔ | 6 ✔ | ≥ 5 |
| Pasa | M1, M8 | M1, M2, M8 | M8 | |

**Referencia adaptativa: max-pressure** (`validate_policy.py`, semillas retenidas 3001–3010, TTI B abierto, % pareado contra el
Webster del escenario; `webster-tod` es el plan de la hora, ver arriba):

| Escenario | Webster (referencia) | Plan fijo de la red | Webster de la mañana (plan de la 7) | max-pressure | Abortados (ref. / MP) |
|---|---|---|---|---|---|
| c0 | 3,79 (0,05) | +11,3 ± 2,9 % | = | **+19,5 ± 2,6 %** (0 de 10) | 800 / 1.482 |
| punta-sube | 2,93 | +17,6 ± 3,2 % | = | **+23,6 ± 2,6 %** (0 de 10) | 340 / 729 |
| punta-tarde | 7,81 (Webster de la 18) | +2,1 ± 1,1 % | +10,1 ± 1,0 % | **+10,3 ± 1,2 %** (0 de 10) | 1.672 / 2.599 |
| punta-tarde-sube | 3,68 (plan de la 17, luego el de la 18) | −0,6 ± 1,8 % | +17,0 ± 2,7 % | **+25,8 ± 1,8 %** (0 de 10) | 565 / 1.169 |

max-pressure pierde contra el Webster del escenario en **40 de 40** pares, por 10–26 %, y aborta casi el doble. En la tarde
dinámica, usar el plan de la mañana cuesta +17 % contra el plan de la hora: es lo que un controlador adaptativo debe superar
primero, pero un plan por horario ya lo recupera.

**Veredicto.** No hay margen para justificar entrenar en Aguirre v2, en ningún escenario: la holgura contra el mejor plan es
0–3 % (el ruido de comparar planes es ±4 %), max-pressure queda 10–26 % **detrás** de Webster, la demora en semáforos es
34–40 % en la mañana y 22 % en la tarde, y M5 y M7 fallan en los tres (M2 pasa solo en punta-sube, por décimas). El ciclo de
40 s lo confirma: Webster ya vive en el piso y bajar el ciclo mejora la mañana 1–4 %. De los tres, el mejor candidato es
**`punta-sube`** (pasa M1, M2 y M8; holgura 3 %), pero el techo realista es ≈ 3–5 %, menos que el ruido entre semillas. **La
tarde es el peor**: 54 % de la demora es espera de entrada en 4 entradas saturadas y 22 % es semáforos; ahí un mejor control
no mueve la métrica, y la hora 18 puede ser un artefacto de la encuesta. Lo que sigue concentrando demora y abortos está fuera de
la red de semáforos: los cruces **sin semáforo** (37 % de la demora de la mañana: Amunátegui / Estadio, Andrés Bello / Aguirre,
Pedro Blanquier / Aguirre) y las entradas cortas. Recomendación: **no entrenar en Aguirre v2**; elegir otro sector para E4 (con
semáforos más cargados, x p90 ≥ 0,6) o cambiar el objetivo (cruces sin semáforo, entradas), y si se quiere un banco de pruebas de
la red de todos modos, `punta-sube` con `punta-tarde-sube` como prueba de estrés (rival: el Webster por horario).

Límites: 3 semillas en la descomposición y en la sensibilidad (10 en max-pressure); un solo recorte; max-pressure es una
referencia adaptativa simple (no el mejor adaptativo posible); la tarde usa la EOD sin inversión del sentido de la Ruta 5.
