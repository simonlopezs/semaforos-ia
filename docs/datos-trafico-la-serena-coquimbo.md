# Datos de tráfico para La Serena + Coquimbo: qué existe, dónde y cómo obtenerlo

Fecha de la investigación: 04-12-2026. Objetivo: cargar la red vial real de la conurbación en el microsimulador y alimentarlo con datos reales para entrenar una IA que optimice semáforos.

## Leyenda de verificación

- **[V]** verificado: abrí la página o ejecuté la consulta y vi el dato.
- **[V-parcial]** vi el dato en un resultado de búsqueda o en un resumen de la página, pero no el documento original completo.
- **[I]** inferencia o conocimiento general mío, no comprobado en esta sesión.
- **[NV]** no pude verificarlo (la página no abrió, o no la encontré).

No inventé nombres de datasets ni URLs. Donde no sé, lo digo.

---

## 1. Tabla resumen

| Fuente | Qué trae | Formato | Acceso | Utilidad para el modelo |
|---|---|---|---|---|
| OpenStreetMap (Geofabrik / Overpass / osmnx) | Red vial completa, carriles, velocidad máxima, sentidos, nodos de semáforo, restricciones de giro | PBF / XML / JSON / GraphML | Libre (ODbL) | **Red** (muy buena), **ubicación de semáforos** (buena), nada de tiempos |
| UOCT (Subsecretaría de Transportes), por «Solicitar información de tránsito» | Programaciones de semáforos (fases, ciclos, offsets), conteos de estaciones de medición, planos | Entrega por correo (formato no verificado) | **Pagado**, con tarifa en UF, vía ClaveÚnica | **Semáforos** (planes reales), **conteos** |
| UOCT / Municipalidades por Ley de Transparencia | Catastro de semáforos, programaciones, estudios aprobados, convenios | PDF/Excel según lo que entreguen | Solicitud gratuita (Ley 20.285) | **Semáforos** (alternativa gratuita a la tarifa UOCT) |
| SECTRA: EOD 2010 Gran La Serena-Coquimbo | Encuesta de hogares: base de datos, zonificación, informe | Archivos en Google Drive enlazados desde sectra.gob.cl | **Libre** (enlaces públicos) | **Demanda OD** (antigua, 2010) |
| SECTRA: EOD 2022 (Coquimbo-La Serena, 5.000 encuestas) | Nueva EOD | No encontré publicación | Sin confirmar | **Demanda OD** (potencialmente mucho mejor); pedir por Transparencia |
| SECTRA: Actualización Diagnóstico STU Conurbación (2012-2015) y estudios 2022-2023 | Modelo de transporte, matrices, redes (según citas) | Informes PDF; modelo no publicado | Solicitud | Demanda OD, red de modelación |
| MOP Vialidad: Plan Nacional de Censos (TMDA) | Tránsito medio diario anual por estación en rutas | Informes PDF / web | Libre en informes; datos finos por solicitud | Conteos para calibrar (solo rutas interurbanas: Ruta 5, 41) |
| MOP Concesiones: Ruta 5 Los Vilos-La Serena (informes ejecutivos mensuales) | Informes de concesión, posible tráfico | PDF | Libre | Conteos de Ruta 5 (no verificado qué traen) |
| DTPR (Transporte Público Regional): estudios 2019 y GTFS | Mediciones de demanda y operación de buses; GTFS de 2016 | PDF; ZIP GTFS | Libre | Velocidades y frecuencias de buses (GTFS desactualizado) |
| Waze for Cities, TomTom, HERE, Google | Velocidades y congestión | API/archivos | Solicitud (Waze, solo organismos públicos) o pagado | **Velocidades**; hoy no hay datos abiertos para la zona |
| PIIMEP La Serena (2023) | Diagnóstico de movilidad municipal, lista de estudios SECTRA | PDF | Libre | Contexto y referencias, no datos crudos |

---

## 2. Red vial: OpenStreetMap

### Cómo bajarla

- **Extracto de Chile en Geofabrik [V]:** `https://download.geofabrik.de/south-america/chile/chile-latest.osm.pbf`. Hoy redirige a `chile-261203.osm.pbf` (03-12-2026), 353 MB. Se recorta con `osmium extract` o `osmconvert` con un polígono o bbox de la conurbación.
- **Overpass API [V]:** `https://overpass-api.de/api/interpreter`. El 04-12-2026 el servidor principal respondió 502 («at capacity») en el primer intento y luego atendió las consultas; hay que reintentar con espera. Espejo que también respondió: `https://maps.mail.ru/osm/tools/overpass/api/interpreter`. Para uso automático intensivo, el propio Overpass pide montar una instancia local; para este proyecto conviene el PBF de Geofabrik.
- **osmnx [I]:** `ox.graph_from_place(...)` o `graph_from_polygon(...)` con `custom_filter` para vías para autos; exporta GraphML o GeoDataFrame. Es el camino más cómodo desde Python. Los semáforos se obtienen como atributo `highway=traffic_signals` en los nodos.
- **Conversión a un simulador propio [I]:** si el simulador es en Python, el flujo recomendado es PBF recortado → osmnx/`pyrosm` → grafo con carriles y semáforos. Si se quiere comparar con un simulador estándar, `netconvert --osm-files` de SUMO importa carriles, semáforos y restricciones de giro.
- **Licencia [V-parcial]:** ODbL (lo dice el encabezado de las respuestas de Overpass). Se puede usar y redistribuir con atribución «© OpenStreetMap contributors» y compartiendo igual las bases derivadas.

### Calidad en La Serena + Coquimbo (consultas Overpass del 04-12-2026) [V]

Área: límites administrativos nivel 8 de las comunas «La Serena» y «Coquimbo» (incluye zonas rurales de ambas comunas, no solo la mancha urbana).

| Medición | Resultado |
|---|---|
| Nodos `highway=traffic_signals` en las dos comunas | **424** (La Serena 226, Coquimbo 198) |
| Nodos `crossing=traffic_signals` | 301 |
| Vías `highway` (todas) | 27.458 |
| Vías motorway/trunk/primary/secondary/tertiary | 3.237 |
| …con `lanes` | 3.104 (96%) |
| …con `maxspeed` | 2.503 (77%) |
| …con `oneway=yes` | 2.214 |
| Vías con `turn:lanes` (cualquier variante) | 423 |
| Relaciones `type=restriction` (giros prohibidos/obligatorios) | 396 |
| Relaciones `route=bus` | **0** (no hay rutas de bus mapeadas) |

Lecturas e inferencias:

- **[I]** Los 424 nodos de semáforo mezclan semáforos de intersección y semáforos peatonales a mitad de cuadra (301 llevan además `crossing=traffic_signals`, aunque esas etiquetas pueden coincidir en el mismo nodo). El número de **intersecciones semaforizadas reales** estará bastante por debajo de 424 (orden de cientos, no más). Una cifra exacta requiere filtrar nodos que estén en cruces de dos o más vías, y no la calculé. Tampoco pude ejecutar (dieron timeout) las consultas de nodos sin `crossing` ni de `turn:lanes:forward`.
- **[I]** Los carriles están muy completos en vías principales (96%), pero `lanes` en OSM es el total por vía y no siempre distingue carriles exclusivos de giro; con `turn:lanes` solo hay 423 vías, así que la asignación de carriles por movimiento habrá que completarla a mano en las intersecciones que se simulen.
- **[I]** Los sentidos (`oneway`) y las restricciones de giro (396) son una buena base, pero conviene revisar visualmente las intersecciones clave (Av. del Mar, Cuatro Esquinas, Cisternas, Pan de Azúcar, Ruta 5 en los enlaces).
- **[I]** Los **ciclos y fases** no están en OSM. OSM solo dice dónde hay semáforo.
- La ausencia de relaciones `route=bus` confirma que el transporte público no está en OSM; se obtiene del GTFS (sección 6).

---

## 3. Semáforos: quién los opera y cómo obtener datos

### Quién los opera

- **UOCT (Unidad Operativa de Control de Tránsito, Subsecretaría de Transportes) [V-parcial]:** es el organismo técnico que aprueba proyectos de semaforización y estudios de justificación (Decreto 78 de 2012, citado en un documento oficial que encontré). Ninguna intervención a las programaciones se hace sin su autorización [V-parcial, procedimiento de inspección de obras publicado en transporteinforma.cl].
- **Existe un sistema de control centralizado en Coquimbo [V]:** el Informe de ejecución presupuestaria de Dipres del Programa «190104 Unidad Operativa de Control de Tránsito» (documento `articles-264647_doc_pdf.pdf`, con estado de decreto al 31-01-2022) lista para la Región de Coquimbo:
  - `30136162-0` «Normalización e integración de semáforos Coquimbo-La Serena» (etapa de ejecución, presupuesto simbólico de M$1.000, ejecución 0%).
  - `40007039-0` «Conservación SCAT III etapa, Coquimbo» (M$261.000, ejecutado 99,2%). SCAT es el sistema de control de área de tráfico de la UOCT, de modo que hay una central y un conjunto de semáforos conectados. No pude confirmar cuántas intersecciones están integradas.
- **Municipalidades [V-parcial]:** reparan los semáforos de su comuna y definen el catastro con apoyo de la UOCT. Una nota menciona que la UOCT gestionó los semáforos del eje Amunátegui (entre Av. El Santo y Larraín Alcalde) en La Serena.
- **No encontré** una página oficial de la UOCT regional de Coquimbo ni un catastro público de semáforos de la conurbación. No hay datos abiertos de programaciones [NV].

### Vía 1 (pagada): «Solicitar información de tránsito» en ChileAtiende

- Ficha: `https://chileatiende.gob.cl/fichas/23628-solicitar-informacion-de-transito` (esa URL me dio 403 al abrirla con la herramienta; lo que sé viene de resultados de búsqueda y de copias en dominios `test.chileatiende.cl` y `portal.dev.chileatiende.cl`, que no son oficiales, así que **hay que confirmar tarifas en el sitio oficial**) [V-parcial].
- Según esas copias: la UOCT de ciudades como Antofagasta, **Coquimbo**, Valparaíso entrega programaciones de semáforos y conteos de tráfico, con costos en UF. Se solicita con RUN y ClaveÚnica en el sitio de Subtrans, el sistema da una cotización y, si se acepta, se deposita en cuenta corriente y la información llega por correo.
- Tarifas vistas en los resultados [V-parcial, a reconfirmar]: programación de semáforo 0,1389 UF por intersección y período; ficha de configuración 4,3539 UF por controlador; periodización de una red entre 21 y 30 intersecciones 6,1116 UF, más de 41 intersecciones 7,7784 UF; conteos continuos 7,3603 UF por intersección; plano de sensores 0,5 UF.
- Observación: pagar por 100 intersecciones a 0,1389 UF por período es barato; lo costoso son los conteos continuos. Conviene pedir programaciones primero.

### Vía 2 (gratuita): Ley de Transparencia

- Portal: `https://www.portaltransparencia.cl` (respondió 403 a una consulta automática; el sitio del Consejo para la Transparencia `https://www.consejotransparencia.cl` sí abrió [V]). Las solicitudes las presenta Simón con su propia clave; yo no envío nada.
- Destinos recomendados: (a) Subsecretaría de Transportes (UOCT), (b) SEREMI de Transportes de Coquimbo, (c) Municipalidad de La Serena y Municipalidad de Coquimbo (Dirección de Tránsito). Más abajo está el texto redactado.
- Un organismo puede negarse a entregar información que ya vende con tarifa, o declarar que no es de su competencia y derivarla (Ley 20.285, art. 13). Plan B: pagar la vía 1.

---

## 4. Demanda y conteos

### 4.1 Encuestas Origen-Destino (EOD) de SECTRA

- **EOD 2010 Coquimbo-La Serena [V]:** la página de SECTRA de la región (`https://www.sectra.gob.cl/info-territorial/region-de-coquimbo/`) lista 103.237 hogares, 366.463 habitantes y 928.209 viajes diarios, y enlaza (Google Drive) a: **Base de Datos**, **Zonificación** e **Informe**, además del estudio completo en la Biblioteca del MTT (`https://biblioteca.mtt.gob.cl/documento/449565d9-6a3c-4dfa-b672-529a4612bdec`). Los enlaces exactos de Drive están en esa página (no los copio aquí porque cambian; abrir la página). **No abrí los archivos**, así que no sé el formato exacto (probablemente Excel/CSV/ZIP y shapefile) ni si hay matrices ya construidas. [I] Una EOD de hogares da viajes por zona, hora y modo; hay que expandirlos para armar una matriz OD por período.
- **EOD 2022 [V-parcial]:** una nota de El Mercurio On Line del 18-09-2022 (reproducida en `https://cpichile.org/?p=63535`) indica que SECTRA aplicaba nuevas EOD en siete regiones, entre ellas Coquimbo-La Serena con **5.000 encuestas**. Otra nota del 26-05-2022 informa trabajo de campo entre junio y agosto de 2022 (`https://cpichile.org/ministerio-de-transportes-anuncia-inicio-de-encuesta-origen-destino-que-se-aplicara-en-la-serena-y-coquimbo/`). **No encontré** publicación de resultados ni microdatos de esa encuesta; la página de SECTRA solo muestra la de 2010. El PIIMEP de La Serena (2023) cita un «modelo generación-atracción 2022» (EDSTU 2022) [V], lo que sugiere que los resultados existen al menos como estudio interno. **Este es el dato más valioso que falta**, y va primero en la solicitud por Transparencia.
- **Otros estudios SECTRA citados [V-parcial, en el PIIMEP de La Serena 2023]:** «Actualización Diagnóstico S.T.U. de la Conurbación Coquimbo-La Serena» (SECTRA 2012-2015 / 2023), «Mejoramiento Plan Integral Accesibilidad Sector Centro, La Serena» (SECTRA 2022, prefactibilidad), «Mejoramiento Operación Sector Céntrico de La Serena» y el «Estudio Diagnóstico transporte público conurbación Coquimbo-La Serena, 2023» (City Planning). Del primero, el PIIMEP cita 883.120 viajes en día laboral (70% motorizados). No confirmé qué software de modelación usaron (ESTRAUS/VIVALDI/SATURN): **no lo encontré; no lo afirmo**. SECTRA históricamente usa ESTRAUS y VIVALDI [I].
- SECTRA tiene además un estudio de «Vectorización de imágenes satelitales» de la conurbación (2010, 122,77 km², ejes viales, cuadras, etc.) [V], sin enlace de descarga en la página.
- Biblioteca MTT: `https://biblioteca.mtt.gob.cl/` [V que el enlace existe; no busqué dentro]. Biblioteca SECTRA: `https://www.sectra.gob.cl/documentacion-y-herramientas/biblioteca-sectra/`.

### 4.2 Conteos de tráfico

- **UOCT [V-parcial]:** conteos de estaciones de medición e intersecciones, de pago (ver sección 3). Es la única fuente que encontré con **conteos urbanos en intersecciones** de la conurbación.
- **MOP Vialidad, Plan Nacional de Censos (PNC) [V-parcial]:** mide cada dos años el TMDA de caminos y alimenta informes del MOP; vi cifras de rutas de la región en un informe de la Dirección de Planeamiento (`https://planeamiento.mop.gob.cl/Carpeta/sites/3/2023/06/Capitulo_3.pdf`). **No encontré un portal de descarga por estación** ni un dataset en datos.gob.cl. Vialidad tiene un canal de Transparencia (`https://www.chileatiende.gob.cl/fichas/65998-solicitar-informacion-publica-a-la-direccion-de-vialidad-ley-de-transparencia`). Sirve para Ruta 5, Ruta 41 y accesos, no para calles urbanas.
- **MOP Concesiones, Ruta 5 Los Vilos-La Serena (incluye conurbación) [V-parcial]:** hay informes ejecutivos mensuales en `https://concesiones.mop.gob.cl/uploads/sites/4/2025/02/Informe_Ejecutivo_LVLS_2024_08.pdf` y otros meses. No leí si traen tráfico por tramo. Sacyr presentó estudios para modernizar la Ruta 5 entre Coquimbo y La Serena (nota de DF) [V-parcial].
- **Estudios municipales (EISTU, IMIV) [NV]:** no encontré ninguno publicado de la conurbación. El PIIMEP de La Serena solo menciona instalaciones de semáforos futuras; no trae conteos [V].
- **Conteos propios [I]:** el método alternativo es filmar 10-20 intersecciones clave en punta mañana/tarde/valle y contar con visión por computador. Una memoria de la UTFSM sobre puntos conflictivos usó filmaciones y conteo manual [V], de modo que es práctica aceptada.

### 4.3 Datos abiertos del Estado

- `https://datos.gob.cl`: allí está el GTFS antiguo de Coquimbo (sección 5). No encontré conjuntos de semáforos ni de conteos de tránsito de la zona [NV; la búsqueda no los mostró].
- IDE MOP (`ide.mop.cl`) e IDE MINVU: **no los abrí** [NV]. Podrían tener la red vial y el catastro de caminos del MOP, pero no tráfico.

---

## 5. Velocidades, congestión y transporte público

- **Waze for Cities (antes Connected Citizens Program) [V-parcial]:** es un intercambio de datos para organismos públicos que manejan tráfico o infraestructura; se postula con cuenta Waze y correo institucional (`https://www.waze.com/ccp`). No encontré ninguna mención de que La Serena o Coquimbo participen. Hay que preguntarlo a las municipalidades (va en la solicitud de Transparencia). Un particular o una empresa **no** califica por sí sola; tendría que ir de la mano de la municipalidad o de la UOCT.
- **Uber Movement [I]:** el sitio fue discontinuado en 2023; no recuerdo que Chile fuera fuera de Santiago una ciudad cubierta. No lo verifiqué.
- **TomTom / HERE / Google [I]:** son de pago (TomTom Traffic Stats, HERE Traffic Analytics, Google Roads/Distance Matrix con tráfico). No consulté precios ni cobertura. Para entrenar la IA basta con un perfil de velocidad por tramo y hora para calibrar, no un flujo continuo.
- **GTFS de buses [V-parcial]:** el único feed que encontré es el de Mobility Database `mdb-561` (`https://mobilitydatabase.org/feeds/gtfs/mdb-561`), operadores Lincosur, Lisanco y Liserco, con el ZIP en `datos.gob.cl` llamado `coquimbo10feb16.zip`, lo que sugiere **febrero de 2016**. La propia página dice «Unable to download this feed». Está muy desactualizado: desde entonces hubo cambios de recorridos y se sumaron buses eléctricos (42, según la DTPR).
- **Estudios DTPR (Transporte Público Regional) [V-parcial]:** la DTPR publica un estudio de «Medición y Análisis de Variables de Operación asociadas al Sistema de Transporte Público Mayor Urbano de La Serena y Coquimbo» (URL que aparece en la búsqueda: `https://dtpr.gob.cl/PDF/Menusuperior/Estudios/IV/Medici%C3%B3n_y_An%C3%A1lisis_...pdf`, **me dio 404** al abrirlo) y un informe ejecutivo de demanda de 2019. No pude leerlos. Suelen traer velocidades comerciales y perfiles de carga por recorrido.
- **Ficha DTPR Coquimbo 2026 [V]:** `https://dtpr.gob.cl/wp-content/uploads/2026/06/Ficha-Coquimbo-2026V4.pdf` existe, pero no pude extraer su texto.

---

## 6. Trabajo académico previo

Fue lo más flojo de la búsqueda. **No encontré ninguna tesis ni paper sobre microsimulación (SUMO, Aimsun, VISSIM) de La Serena o Coquimbo**, ni en la Universidad de La Serena ni en la UCN [NV]; no busqué dentro de los repositorios (`repositorio.userena.cl`, `repositorio.ucn.cl`) con sus propios buscadores, y eso es lo que habría que hacer.

Lo que sí vi:

- **UTFSM, memoria de Omar Mera Ruiz, noviembre 2019: «Metodología de diagnóstico y solución para puntos conflictivos en ambientes urbanos»** [V, leí el texto del PDF]. Usa **Aimsun Next** para evaluar intersecciones. Los puntos de estudio mencionan Santiago; **no es La Serena** (el texto no menciona La Serena ni Coquimbo). Sirve como referencia metodológica: conteos por filmación, matrices OD por intersección, calibración. URL: `https://repositorio.usm.cl/bitstreams/e426f905-dc09-468b-8798-7f3271ef69f8/download`.
- **Trabajo de grado de Carlos Sáez Abarzúa (2021), «La Descentralización del Poder: gobernanza del sistema de transporte público en la conurbación La Serena-Coquimbo»** [V]. Es de gobernanza, no de simulación; útil para saber quién decide qué (MTT centralizado, sin datos operativos abiertos). URL: `https://repositorio.ucn.cl/bitstreams/29500a14-03fa-4272-a4ed-3e0ea185d10f/download`. [I] Es probable que sea de la UCN por el dominio.
- **PIIMEP La Serena 2023** (Municipalidad, `https://piimep.laserena.cl/documentos/diagnostico_piimep.pdf`) [V]: referencia de estudios SECTRA, no datos.

---

## 7. Plan recomendado

### Qué bajar primero (hoy, gratis)

1. **PBF de Chile de Geofabrik** y recortar la conurbación (polígono: comunas La Serena y Coquimbo, más el borde de Ruta 5 y Ruta 41). Generar el grafo con carriles, `maxspeed`, `oneway`, restricciones de giro y los 424 nodos de semáforo.
2. **EOD 2010** desde la página de SECTRA (Base de datos, Zonificación e Informe): permite armar una primera demanda OD por zona y período, aunque sea de 2010, para que el pipeline de demanda funcione de punta a punta.
3. **GTFS de 2016** (como referencia de recorridos, no como verdad actual) y el **informe ejecutivo DTPR 2019** si se logra descargar con el navegador.
4. **Informes ejecutivos mensuales de la concesión Ruta 5** para ver si traen TMDA por tramo.

### Qué pedir por Transparencia (Simón las presenta; ver borradores abajo)

1. A **SECTRA / Subsecretaría de Transportes**: EOD 2022 Coquimbo-La Serena (base de datos, factores de expansión, zonificación, matrices) y el modelo/red del estudio de actualización del diagnóstico del STU.
2. A la **UOCT**: catastro de semáforos de la conurbación y programaciones (fases, tiempos, ciclos y offsets por período), más los conteos de las estaciones.
3. A las **municipalidades de La Serena y Coquimbo**: si participan en Waze for Cities, estudios de tránsito (EISTU/IMIV) y conteos vehiculares recientes.
4. Si la UOCT responde «es un servicio con tarifa»: cotizar por «Solicitar información de tránsito» las programaciones de 20-40 intersecciones del núcleo (Av. del Mar, Cisternas, Balmaceda, Aguirre, Costanera de Coquimbo, Ruta 5 en enlaces).

### Borradores de las solicitudes (solo texto; no se enviaron)

```text
Solicitud 1: Subsecretaría de Transportes (SECTRA)

De conformidad con la Ley 20.285 sobre acceso a la información pública, solicito copia, en formato digital:

1. De los resultados completos de la Encuesta Origen Destino de Hogares aplicada el año 2022 en la conurbación Coquimbo-La Serena (5.000 encuestas, según informó el Ministerio): base de datos de hogares, personas y viajes, factores de expansión, zonificación en formato georreferenciado (shapefile o equivalente), diccionario de variables y el informe final.
2. De las matrices de viajes origen-destino por período (punta mañana, fuera de punta, punta tarde) y modo, elaboradas a partir de esa encuesta o del estudio "Actualización Diagnóstico del Sistema de Transporte Urbano de la Conurbación Coquimbo-La Serena", junto con la red vial de modelación y la zonificación de ese estudio.
3. Del estudio "Mejoramiento Operación Sector Céntrico de La Serena" y de la prefactibilidad "Mejoramiento Plan Integral de Accesibilidad Sector Centro, La Serena" (2022), incluyendo los anexos con conteos vehiculares y programaciones semafóricas.

Si alguno de estos documentos no es de su competencia, solicito derivarlo al organismo correspondiente conforme al artículo 13 de la ley. El uso previsto es académico y de investigación en simulación de tránsito. Pido recibir la información por correo electrónico o por enlace de descarga.
```

```text
Solicitud 2: UOCT (Subsecretaría de Transportes) / SEREMI de Transportes y Telecomunicaciones, Región de Coquimbo

De conformidad con la Ley 20.285, solicito, en formato digital (planilla Excel/CSV o PDF):

1. El catastro de intersecciones semaforizadas de las comunas de La Serena y Coquimbo: dirección o calles que se cruzan, coordenadas, número de controlador, si está integrada al sistema de control de área (SCAT) o funciona aislada, y tipo de control (tiempo fijo, actuado, coordinado).
2. Para cada una de esas intersecciones, la programación vigente: plan de fases (secuencia de fases y movimientos que atiende cada fase), tiempos de verde, amarillo y rojo de despeje, ciclo, desfase (offset) y los períodos horarios en que opera cada plan (día laboral, sábado, domingo).
3. Los conteos vehiculares por movimiento en intersecciones y por estación de medición de la conurbación realizados o mantenidos por la UOCT en los últimos 5 años, con fecha, hora y metodología.
4. El estado del proyecto "Normalización e integración de semáforos Coquimbo-La Serena" (código BIP 30136162-0) y de la "Conservación SCAT, Coquimbo": número de intersecciones integradas a la central y año de la última actualización de programaciones.

Si parte de lo solicitado se entrega mediante el trámite arancelado "Solicitar información de tránsito", pido que se me informe expresamente, indicando el procedimiento y la tarifa aplicable, y que se entregue en esta vía lo que no esté sujeto a arancel. El uso previsto es académico y de investigación.
```

```text
Solicitud 3: Municipalidad de La Serena y Municipalidad de Coquimbo (Dirección de Tránsito)

De conformidad con la Ley 20.285, solicito, en formato digital:

1. El catastro municipal de semáforos de la comuna (ubicación, tipo, año de instalación, empresa mantenedora) y el convenio o contrato de mantención vigente.
2. Los estudios de tránsito realizados en los últimos 5 años (EISTU, IMIV, estudios de justificación de semáforos y de capacidad) que contengan conteos vehiculares, velocidades o programaciones semafóricas.
3. Información sobre si el municipio participa o ha postulado al programa Waze for Cities (Connected Citizens Program) o a otros convenios de datos de tránsito con Google, TomTom, HERE u otras empresas, y de qué datos dispone a través de ellos.
4. Registros de congestión, cámaras o sensores de tránsito que el municipio opere y que se puedan compartir.

El uso previsto es académico y de investigación. Pido recibir la información por correo electrónico.
```

```text
Solicitud 4 (opcional): Dirección de Vialidad, MOP

De conformidad con la Ley 20.285, solicito, en formato digital (planilla Excel/CSV), los resultados del Plan Nacional de Censos de tránsito de las estaciones ubicadas en la Ruta 5, la Ruta 41 y rutas de acceso a La Serena y Coquimbo, de los últimos 10 años: código de estación, ubicación, fecha, TMDA, composición por tipo de vehículo y, si existen, variaciones horarias y mensuales.
```

### Brechas (lo que no vamos a tener, y qué hacer)

| Brecha | Plan B |
|---|---|
| Tiempos reales de semáforos, si la UOCT no responde | Medirlos filmando las intersecciones críticas (el ciclo es observable), o usar planes sintéticos de tiempo fijo y entrenar la IA a superarlos |
| Conteos urbanos actuales | Conteos propios por video en 10-20 intersecciones; escalar con la demanda EOD |
| EOD reciente (2022) | Usar la de 2010 con factor de crecimiento del parque automotriz (INE/CONASET [I]) hasta obtener la 2022 |
| Velocidades observadas | Waze/TomTom (pagado o vía municipalidad); alternativamente, medir tiempos de viaje por ruta con GPS en un auto propio en tres horarios |
| Mapeo de carriles por movimiento | Completar `turn:lanes` en OSM en las intersecciones simuladas (y aportarlo de vuelta a OSM) usando imágenes y la inspección en terreno |
| Rutas de buses | GTFS de 2016 como base, actualizar con DTPR o con recorridos de las ficha 2026 |
| Nodos de semáforo vs. intersecciones reales | Filtrar los 424 nodos: dejar los que están en cruces de 2 o más vías y descartar cruces peatonales |

---

## 8. Cosas que no verifiqué (para no darlas por hechas)

- Los archivos de la EOD 2010 en Google Drive (no los descargué).
- La existencia real de publicación de la EOD 2022.
- Las tarifas actuales de la UOCT (las vi en copias de prueba del sitio).
- Qué contienen los informes de la concesión Ruta 5.
- Si hay Waze for Cities en alguna de las dos comunas.
- El conteo exacto de intersecciones semaforizadas (solo tengo el de nodos OSM).
- IDE MOP e IDE MINVU, y los repositorios de la ULS y de la UCN.
- Que Uber Movement esté discontinuado (lo recuerdo, no lo comprobé hoy).
