# Búsqueda de un sector para E4 donde los semáforos sean el cuello de botella (14-12-2026)

Decisión del dueño del 14-12-2026: Aguirre v2 se descartó (semáforos holgados: ciclo de Webster 40–58 s, el mejor plan le gana
0–3 %, max-pressure pierde 10–26 %). Se busca un sector de La Serena / Coquimbo donde la red de semáforos sí limite, para que la
IA adaptativa tenga espacio. Solo se entrenaría donde pase el filtro M1–M8 (`docs/revision-realismo-2026-12.md`, sección 4.1 y 7).
Nada se entrenó; no se usó ninguna API de pago.

**Resultado en una línea: ningún sector pasa.** En los cuatro recortes nuevos y en Coquimbo centro reconstruido, Webster vive en el
piso de 40 s (ciclo sin piso mediano 27 s), x p90 = 0,37–0,50, el mejor plan alternativo le gana 0–3,7 % (ruido ±4 %) y max-pressure
pierde 1–13 %. Subir la demanda ×1,5 y ×2 **no** convierte los semáforos en el cuello: lo sube el resto (espera de entrada, cruces sin
semáforo, tope de 3.000 vehículos). Aguirre v2 sigue siendo el mejor de todos los candidatos por peso de los semáforos (M2 38–40 %).

## 1. Cambios al pipeline de recortes

**Entradas cortas** (`src/simulation/cities/osm_import.py`, A48). El recorte cortaba cada calle exactamente en el borde del bbox;
si el primer cruce estaba a 10–21 m, el vehículo nacía detenido en un tramo donde caben 2–4 autos y la espera de entrada
(70 % de la demora en Coquimbo centro) era un artefacto. Ahora `--entry-buffer M` (por defecto 0: los archivos de E1–E3 y Aguirre se
reproducen igual; **todo recorte nuevo se importa con 200**) prolonga cada calle que cruza el bbox M metros más allá del borde por
su geometría real: sigue su vía OSM y, cuando la vía termina, la continuación más recta de igual nombre (hasta 12 empalmes), y se
detiene si la calle vuelve a entrar al mapa. El nodo de borde queda al final de la prolongación y guarda `anchor` = donde la calle
cruza el bbox; `assignment.py` (cordón) y `eod_demand.py` (cordón, calibración TMDA) usan el `anchor`, así que **el cordón no cambia**
(el de Coquimbo centro sale idéntico: through 28.825, inbound 17.283, outbound 17.997, inside 5.375). `audit_demanda_entradas.py`
también lo respeta. Test nuevo: `test_entry_buffer_prolongs_border_streets_and_keeps_the_bbox_crossing`; pasan `test_osm_city.py`,
`test_eod_demand.py`, `test_calibration.py` y `test_demand_metrics.py`.

Coquimbo centro (misma bbox, mismas restricciones de giro, 44 semáforos en 37 complejos): 64 entradas con tramo mediano de 213 m
(antes 10–21 m en las tres grandes); quedan 4 calles menores < 50 m (vías OSM que terminan: callejones). Espera de entrada
(Webster, c0) **70 % → 35 %**; punta-sube 64 % → 21 %. El 35 % que queda es una sola entrada (sección 4).

Nota: el ciclo de Webster de Coquimbo bajó de 63 s a 40 s, pero eso mezcla dos cambios (el arreglo de entradas y el piso de 40 s, A46).

## 2. Método

1. **Candidatos**: ventanas de 2 × 2 km sobre `junction_flows_survey_level` del cordón de la conurbación (flujo de la asignación por cruce
   con semáforo, horas 7 y 18), ordenadas por flujo total en semáforos. Las tres mejores: centro-este de La Serena (31.337 veh/h
   sumados en 67 semáforos, 4 veces más que cualquiera), Coquimbo centro (13.255, 32) y el sur de La Serena (Balmaceda sur / Larraín
   Alcalde / Cuatro Esquinas, 9.589 pero solo **16 semáforos**: descartado sin simular, un sector con 16 semáforos no puede ser
   «de semáforos»). Se agregó el eje Juan Cisternas / Colo Colo (este) por su flujo y el centro histórico (damero: Prat, Cordovez,
   Matta, Balmaceda). Av. del Mar / Costanera de la conurbación tiene 16 semáforos en 2 × 2 km (revisión 4.2): no se probó.
2. **Recorte**: `osm_import --entry-buffer 200` sobre el Overpass de la conurbación + restricciones de giro (bbox de cada sector, API
   pública) + verificaciones en terreno; cordón con `assignment.py`; calibración TMDA de la Ruta 5 (A39–A41: 729 y 486 veh/h) en los
   sectores que la tienen (damero, centro-este, Coquimbo). Demanda EOD con crecimiento 1,5.
3. **Planes de Webster** (`compare_controls.py`, ciclo mínimo 40 s, verde 5–60 s, 5 semillas) para la hora 7 (`c0`, `punta-sube`) y la 18
   (`punta-tarde`), con el plan fijo de la red como calibración.
4. **Diagnóstico** (`scripts/diag_demora.py`, 3 semillas 3001–3003): descomposición de la demora, sensibilidad (Webster, ciclo 40 / 60 /
   90 / 120, verdes iguales, intercambiados, todos en 5 s), M1–M8. **max-pressure** con `validate_policy.py` (pareado contra Webster, 3
   semillas). Todo con `scripts/screen_sector.sh <sector>` (~25 min por sector con 2 procesos; el cordón son ~10 min más, un proceso).
5. **Estrés**: demanda ×1,5 y ×2,0 en `c0` (Webster recalculado a ese nivel, `scripts/stress_sector.sh`) en los dos mejores sectores.

Sectores y archivos:

| Sector | bbox (S, O, N, E) | Ciudad | Cordón |
|---|---|---|---|
| Coquimbo centro (reconstruido) | -29,97154, -71,34667, -29,95345, -71,32594 | `data/cities/coquimbo-centro.json` | `data/demand/coquimbo-centro-cordon.json` |
| La Serena damero (Plaza de Armas) | -29,9117, -71,2622, -29,8937, -71,2416 | `la-serena-damero.json` | `la-serena-damero-cordon.json` |
| La Serena centro-este | -29,91727, -71,26115, -29,89917, -71,24042 | `la-serena-centro-este.json` | `la-serena-centro-este-cordon.json` |
| La Serena este (Cisternas / Colo Colo) | -29,9165, -71,2465, -29,8985, -71,2258 | `la-serena-este-cisternas.json` | `la-serena-este-cisternas-cordon.json` |

## 3. Resultados por sector

Semáforos: nodos (complejos). «Ciclo W»: ciclo común de Webster con piso de 40 s (hora 7 / hora 18). «C sin piso»: ciclo de
Webster sin piso por grupo, mediana y p90 (el piso es 40 s: si estuviera saturado estaría muy por encima). x: grado de saturación de las fases con el plan de
Webster. Demora (Webster, % del total): espera de entrada / semáforos (b + d1 + d2 en nodos con semáforo) / sin semáforo.

| Sector | Semáforos | Ciclo W (7 / 18) | C sin piso p50 / p90 (c0) | x media / p90 / máx (c0) | Entradas < 50 m |
|---|---|---|---|---|---|
| Coquimbo centro | 44 (37) | 40 / 40 | 27 / 34 | 0,23 / 0,50 / 0,95 | 4 de 64 |
| La Serena damero | 67 (55) | 40 / 40 | 27 / 31 | 0,20 / 0,38 / 0,76 | 0 de 35 |
| La Serena centro-este | 85 (68) | 41 / 43 | 27 / 32 | 0,21 / 0,40 / 0,66 | 0 de 38 |
| La Serena este (Cisternas) | 20 (16) | 40 / 40 | 27 / 31 | 0,24 / 0,37 / 0,54 | 4 de 56 |
| *Aguirre v2 (referencia)* | 60 (48) | 40 / 49 | – | 0,20 / 0,40 / 0,64 | – |

Ningún sector necesita más de 43 s: solo **1 grupo** pide más de 40 s en Coquimbo (1 de 37, c0) y en centro-este (1 de 68, c0 y tarde); en
damero y Cisternas, ninguno. Los semáforos están holgados en todos.

**Demora por clase y sensibilidad** (TTI B abierto, media de 3 semillas pareadas; % contra Webster del escenario; `c0` = hora 7 estática,
`ps` = `punta-sube`, `pt` = `punta-tarde` hora 18):

| Sector | Esc. | TTI W | Entrada | Semáforos | Sin sem. | Completados | Mejor de {C40, C60, C90, C120, iguales} | Verdes iguales | Intercambiados | max-pressure |
|---|---|---|---|---|---|---|---|---|---|---|
| Coquimbo | c0 | 4,08 | 35 % | 19 % | 44 % | 77 % | 0 % (Webster) | +8,8 % | +43,8 % | +8,9 ± 2,0 % |
| | ps | 3,27 | 21 % | 23 % | 54 % | 77 % | −1,9 % (C90) | −1,3 % | +37,9 % | +6,0 ± 3,5 % |
| | pt | 3,04 | 17 % | 17 % | 64 % | 84 % | 0 % (Webster) | +5,0 % | +26,9 % | +7,9 ± 5,8 % |
| Damero | c0 | 5,59 | 39 % | 29 % | 33 % | 69 % | −3,5 % (C90) | +7,9 % | +20,9 % | +3,7 ± 1,2 % |
| | ps | 3,67 | 21 % | 35 % | 43 % | 73 % | 0 % (Webster) | +11,1 % | +32,9 % | +8,0 ± 4,7 % |
| | pt | 6,80 | 45 % | 25 % | 30 % | 63 % | −1,4 % (C60) | +1,1 % | +31,9 % | +7,3 ± 5,2 % |
| Centro-este | c0 | 5,43 | 49 % | 25 % | 26 % | 74 % | −1,3 % (C90) | +6,0 % | +32,0 % | +13,1 ± 0,3 % |
| | ps | 4,20 | 44 % | 28 % | 28 % | 75 % | −2,1 % (C40) | −0,9 % | +32,6 % | +11,0 ± 3,6 % |
| | pt | 5,91 | 34 % | 29 % | 36 % | 58 % | 0 % (Webster) | +2,2 % | +21,1 % | +4,9 ± 3,4 % |
| Este (Cisternas) | c0 | 4,92 | 62 % | 12 % | 26 % | 63 % | −1,3 % (C60) | +5,9 % | +37,4 % | +1,5 ± 3,1 % |
| | ps | 3,50 | 40 % | 21 % | 38 % | 65 % | −2,5 % (iguales) | −2,5 % | +41,9 % | −0,9 ± 7,2 % |
| | pt | 3,72 | 5 % | 30 % | 64 % | 67 % | −2,2 % (C40) | +4,0 % | +26,0 % | +1,2 ± 9,4 % |
| *Aguirre v2* | c0 | 3,67 | 11 % | 38 % | 37 % | 85 % | 0 % | +14,9 % | +96 % | +19,5 ± 2,6 % |
| | ps | 3,10 | 14 % | 40 % | 32 % | 86 % | −2,8 % (C40) | +7,1 % | +85 % | +23,6 ± 2,6 % |
| | pt | 7,80 | 54 % | 22 % | 18 % | 68 % | −1,7 % (C60) | +3,5 % | +29 % | +10,3 ± 1,2 % |

(Semáforos y sin semáforo no suman 100 % con la entrada: el resto son los tramos de borde. max-pressure: 3 semillas en los sectores nuevos, 10 en Aguirre;
«+» = max-pressure peor que Webster; ninguno gana más de 1 de 3 pares, salvo Cisternas, donde empata dentro del ruido.)

**Filtro M1–M8** (criterio: M1 ≤ 25 %, M2 ≥ 40 %, M5 ≥ 5 %, M7 ≥ 0,6, M8 ≥ 5 de 10; M3, M4, M6 informativas):

| Sector | Esc. | M1 | M2 | M3 | M4 | M5 | M6 | M7 | M8 | Pasa |
|---|---|---|---|---|---|---|---|---|---|---|
| Coquimbo | c0 / ps / pt | 35 / 21 / 17 | 19 / 23 / 17 | 30 / 29 / 21 | 11,7 / 4,3 / 7,5 | 0 / 1,9 / 0 | +9 / −1 / +5 | 0,50 / – / 0,29 | 3 / 3 / 3 | –, M1, M1 |
| Damero | c0 / ps / pt | 39 / 21 / 45 | 29 / 35 / 25 | 47 / 44 / 45 | 4,7 / 7,0 / 4,1 | 3,7 / 0 / 1,8 | +8 / +11 / +1 | 0,38 / – / 0,37 | 4 / 4 / 4 | –, M1, – |
| Centro-este | c0 / ps / pt | 49 / 44 / 34 | 25 / 28 / 29 | 48 / 50 / 45 | 5,8 / 8,9 / 2,4 | 1,3 / 2,0 / 0 | +6 / −1 / +2 | 0,40 / – / 0,38 | 5 / 7 / 3 | M8, M8, – |
| Este (Cisternas) | c0 / ps / pt | 62 / 40 / 5 | 12 / 21 / 30 | 31 / 35 / 32 | 7,3 / 5,7 / 7,0 | 1,3 / 1,2 / 2,3 | +6 / −3 / +4 | 0,37 / – / 0,38 | 5 / 5 / 3 | M8, M8, M1 |
| *Aguirre v2* | c0 / ps / pt | 11 / 14 / 54 | 38 / 40 / 22 | 43 / 47 / 49 | 8,9 / 18,6 / 7,9 | 0 / 3,1 / 1,8 | +15 / +7 / +4 | 0,40 / – / 0,45 | 5 / 5 / 6 | M1 M8, M1 M2 M8, M8 |

M5 aquí es el del script (mejor de Webster, C40, C60, C90, C120 contra Webster; con 3 semillas el ruido del plan es ±4 %). Ningún sector
pasa M5 ni M7 en ningún escenario; el máximo de M5 es 3,7 % (damero, c0, ciclo 90, dentro del ruido).

## 4. Por qué no pasan

**1. Los semáforos están holgados en todo el recorte.** El ciclo sin piso mediano es 27 s y el p90 31–34 s (el piso es 40): con la
demanda calibrada, ningún complejo se acerca a su capacidad; x p90 0,37–0,50 (criterio 0,6). Es el mismo cuadro que en Aguirre v2. Los
planes de ciclo 90–120 solo empeoran (+2 a +12 %) o empatan dentro del ruido.

**2. La demora que sobra no es de semáforos.** En los sectores del centro de La Serena el semáforo pesa 25–35 % del total de la demora
(Aguirre v2 pesaba 38–40 %), el 20–45 % es espera de entrada y el 26–64 % está en nodos sin semáforo (prioridad, rotondas: Amunátegui,
Justo Donoso, Av. Presidente Alessandri).

**3. La espera de entrada está concentrada en una sola entrada por sector** (cola a los 45 min, semilla 3001, `Core.entry_queue_by_spawn`):
en Coquimbo centro, **Av. Presidente Alessandri** (tertiary de 1 carril, 211 m, 244 de 335 vehículos del backlog, cruce sin semáforo con
spillback; demanda de la asignación 603 veh/h); en centro-este, **Justo Donoso** (secundaria de 1 carril, 212 m, 811 de 813; 1.391 veh/h
asignados, x 0,77 de la capacidad del tramo pero mayor que lo que da el cruce sin semáforo siguiente). Es un **artefacto de la asignación
estática**, que reparte viajes de paso en calles menores de 1 carril sin restricción de capacidad en el cruce. No se corrigió aquí (el
dueño no lo pidió y cambia la demanda de todos los sectores); resolverlo bajaría M1 a ≈ 10–20 % sin tocar los semáforos.

**4. Subir la demanda no ayuda** (estrés, `c0`, Webster recalculado a cada nivel, 3 semillas):

| Sector | Demanda | x p90 (M7) | M2 | Entrada | Solo semáforo (b) | Completados | Vehículos vivos máx. | Mejor plan alternativo |
|---|---|---|---|---|---|---|---|---|
| Centro-este | ×1,0 | 0,40 | 25 % | 49 % | 20 % | 74 % | – | −1,3 % (C90) |
| | ×1,5 | 0,47 | 21 % | 45 % | 17 % | 57 % | 2.597 | −0,8 % (C60) |
| | ×2,0 | 0,53 | 16 % | 58 % | 14 % | 45 % | **3.000 (tope)** | −1,0 % (C120) |
| Coquimbo | ×1,0 | 0,50 | 19 % | 35 % | 16 % | 77 % | – | 0 % |
| | ×1,5 | 0,57 | 12 % | 50 % | 10 % | 58 % | 1.905 | −2,2 % (C60) |
| | ×2,0 | 0,57 | 10 % | 59 % | 8 % | 45 % | 2.638 | −6,1 % (C90) |

El peso de los semáforos **baja** al subir la demanda (el atasco se muda a entradas y cruces sin semáforo, los completados caen de 74 a
45 %) y x p90 sube solo hasta 0,53–0,57. La única señal de holgura (Coquimbo ×2, ciclo 90 −6 %) tiene 59 % de espera de entrada y 3 semillas.

## 5. Ranking y recomendación

Por qué contar los «pasa» engaña: Cisternas suma 3 de 15 solo porque su demora es de entrada y nodos sin semáforo (M8 y M1 son baratos
cuando los semáforos pesan 12–30 %). Se ordena por lo que importa para un controlador de semáforos (M2, M3, M5, M7 y la brecha con
max-pressure):

| Puesto | Sector | M2 (c0 / ps / pt) | M7 | Mejor alternativo | max-pressure | Veredicto |
|---|---|---|---|---|---|---|
| – | *Aguirre v2 (referencia)* | 38 / 40 / 22 | 0,40 | 0–3 % | +10 a +24 % | M1 M2 M8 en punta-sube |
| 1 | La Serena centro-este | 25 / 28 / 29 | 0,40 | 0–2 % | +5 a +13 % | no pasa (M8 en 2 de 3) |
| 2 | La Serena damero | 29 / 35 / 25 | 0,38 | 0–3,5 % | +4 a +8 % | no pasa (M1 en ps) |
| 3 | Coquimbo centro | 19 / 23 / 17 | 0,50 (c0) | 0–2 % | +6 a +9 % | no pasa (M1 en ps, pt) |
| 4 | La Serena este (Cisternas) | 12 / 21 / 30 | 0,37 | 1–3 % | −1 a +1,5 % | no pasa; 20 semáforos |

**Ningún sector pasa el filtro y no se fuerza uno.** Centro-este es el mejor del grupo nuevo (85 semáforos, 28 % de la demora en
semáforos, M8 en 5–7 de 10 en la mañana), pero no mejora a Aguirre v2: sus dos criterios de señal (M5 ≈ 1–2 %, M7 0,40) son iguales
o peores y max-pressure pierde menos (+5 a +13 % contra +10 a +24 %), es decir, ahí un control adaptativo simple está algo menos
lejos de Webster, pero no por delante.

**Qué tendría que ser verdad para que haya un sector así** (en orden de plausibilidad):

1. **Capacidad de los semáforos más baja de lo modelado.** Hoy: tiempo perdido 6 s por etapa, sin fase peatonal, saturación 1.646
   veh/h por carril, ciclo mínimo 40 s. Un ciclo real de UOCT en el centro es 60–90 s con fase peatonal y cruces con 3–4 etapas: con
   eso la capacidad por fase baja 25–40 % y Y sube hacia 0,5–0,7. Es la palanca que más mueve M7 y la única que ataca el síntoma
   (ciclo sin piso mediano 27 s).
2. **Demanda calibrada con conteos reales** en los cruces del sector (hoy solo hay el TMDA de la Ruta 5, A39). La EOD 2010 con
   crecimiento 1,5 da flujos por aproximación de 100–1.000 veh/h; si los conteos reales fueran 1,5–2 veces mayores **y** se arreglaran
   las entradas de un carril de la asignación, parte del 20–45 % de espera de entrada pasaría a ser demora en semáforos. Sola, la
   demanda ×2 no sirve (sección 4, punto 4): hay que arreglar a la vez las entradas.
3. **Otra hora o un día especial**: la hora 18 de la EOD (11.266 veh/h contra 8.939 de la hora 7 en Aguirre) no cambia el cuadro en
   ningún sector (M2 17–30 %, M7 ≤ 0,38 salvo Aguirre); los escenarios de incidente o evento (bloqueo de carril, ya en `src/ai/scenarios.py`) cambian la pregunta de «¿gana a
   Webster?» a «¿recupera más rápido?», donde un plan fijo no puede competir.

## 6. Decisiones del dueño

1. **¿Se acepta que no hay sector que pase el filtro actual?** Opciones: (a) subir la fidelidad de la capacidad de los semáforos
   (fase peatonal, ciclo mínimo 60 s, 3–4 etapas) y repetir el cribado en centro-este y Aguirre v2 (~1 día, la más efectiva); (b)
   entrenar igualmente en **La Serena centro-este** como banco de pruebas de la red y de su costo, sabiendo que Webster es difícil de
   superar (techo ≈ 3 %); (c) cambiar el objetivo a incidentes / eventos (recuperación, no régimen).
2. **Corregir la asignación de las entradas de un carril** (Justo Donoso, Av. Presidente Alessandri): capar la demanda de cada entrada a ≈ 0,8
   de su capacidad o asignar con restricción de capacidad en el cruce. Cambia el cordón de todos los sectores y baja M1 sin tocar
   semáforos (~0,5 día).
3. **Conteos reales** de cruces del centro (UOCT / Dirección de Tránsito): calibrar el sector elegido igual que la Ruta 5 con el TMDA
   (~1 día más la gestión).
4. **Criterio del filtro**: M5 ≥ 5 % con 3 semillas es indistinguible del ruido de planes (±4 %); si se mantiene, pedir 5 semillas por plan.

## 7. Límites

3 semillas en la descomposición, la sensibilidad y max-pressure (±4 % entre planes, ±5–9 % en el pareado de max-pressure de Cisternas);
el estrés usa Webster recalculado con 5 semillas pero 3 en el diagnóstico; los sectores del centro de La Serena solapan entre sí y
con Aguirre (damero y centro-este ~60–70 %), así que sus resultados no son independientes; `max-pressure` es una referencia simple; la
asignación estática sigue ignorando los giros prohibidos (A45); el barrido de estrés tropieza con el tope de 3.000 vehículos
simultáneos (×2 centro-este); no se probó el sur de La Serena ni Av. del Mar por tener 16 semáforos en 2 × 2 km.

Archivos: `results/diag-<sector>[-tarde|-x1.5|-x2.0].json`, `results/mp-<sector>[-tarde].json`, `results/controls-<sector>-c40[-h18|-x1.5|-x2.0].json`,
`results/audit-entradas-<sector>.json`; scripts `scripts/screen_sector.sh`, `scripts/stress_sector.sh`, `scripts/resumen_sectores.py`.


## 8. Asignación de entradas por capacidad (14-12-2026, A49)

**Qué cambió.** El cordón estático reparte los viajes por su camino más corto y no ve lo que cabe en el primer cruce: Justo Donoso (secundaria
de 1 carril, cruce con prioridad) recibía 1.391 veh/h en la hora 7. Ahora `eod_demand.apply_eod_demand` aplica `_cap_entries` después de la
calibración TMDA: cada entrada del recorte emite como máximo **frac × carriles × flujo de saturación** (1.800 veh/h/carril, 2.000 en
trunk/motorway); el exceso (mismos destinos y proporciones) pasa a las entradas más cercanas (≤ 1.500 m) **de igual o mayor jerarquía vial**
que aún tengan espacio, de la más cercana a la más lejana; lo que no encuentra lugar se queda. Se hace hora por hora, sobre la demanda ya
escalada (crecimiento, TMDA). **Bandera**: se activa solo si existe `data/demand/<red>-capacidad.json` (`{"frac": 0.3, "max_shift_m": 1500}`), igual que la
calibración TMDA; `apply_eod_demand(..., entry_capacity_path=False)` la apaga. Archivos creados: `la-serena-centro-este-capacidad.json`,
`coquimbo-centro-capacidad.json`, `la-serena-aguirre-ruta5-capacidad.json` (Aguirre v2). **No** existe para `la-serena-aguirre-ruta5-v1`
ni los demás: E1–E3 y Aguirre v1 se reproducen igual. Test: `test_entry_capacity_moves_the_excess_and_conserves_the_demand`.

**Por qué frac = 0,3 y la restricción de jerarquía.** Con 0,5 (900 veh/h) Justo Donoso seguía con 507 solicitudes en cola a los 45 min (semilla 3001) y
el exceso caía en Cristóbal Colón (residencial de 94 m, cruce con prioridad menor): 348 en cola. Con jerarquía ≥ y frac 0,3 (540 veh/h) la cola de
Justo Donoso baja a 121 y ninguna otra entrada se llena. Con 0,2 el exceso se mueve a Juan Cisternas y esta se encola (243): el límite
está en el cruce siguiente, no en el carril. 0,3 es un **valor inicial, ajustable**: una entrada de un carril sirve ~0,3 de su saturación cuando el
primer cruce es de prioridad.

**Centro-este, antes / después** (Webster, 3 semillas 3001–3003, mismos scripts; antes en `results/pre-capacidad/`, el intento con 0,5 en `results/cap-frac05/`):

| | c0 antes | c0 después | punta-sube antes | punta-sube después | punta-tarde (hora 18) |
|---|---|---|---|---|---|
| TTI B abierto de Webster | 5,43 | **4,23** | 4,20 | **3,21** | 5,91 → 5,66 |
| Espera de entrada (M1) | 49 % | **15 %** | 44 % | **7 %** | 34 % → 34 % |
| Semáforos / total (M2) | 25 % | **47 %** | 28 % | **53 %** | 29 % → 30 % |
| Ciclos de Webster | 41 | 41 | 41 | 41 | 43 → 43 |
| ciclo sin piso p50 / p90 | 27 / 32 | 28 / 35 | – | – | 27 / 32 |
| x media / p90 / máx (M7) | 0,21 / 0,40 / 0,66 | 0,23 / 0,41 / 0,73 | – | – | 0,21 / 0,38 / 0,75 → 0,21 / 0,39 / 0,74 |
| Mejor plan alternativo (M5) | −1,3 % (C90) | **−13,7 % (C60)** | −2,1 % (C40) | **−6,2 % (C60)** | 0 % |
| max-pressure vs Webster | +13,1 % | +10,8 ± 3,0 % | +11,0 % | +10,2 ± 4,7 % | +4,9 % → +10,5 ± 1,7 % |
| M8 | 5/10 | 7/10 | 7/10 | 7/10 | 3/10 → 4/10 |

El peso de la espera de entrada cae de 49 % a 15 % y el de los semáforos sube a 47–53 %: con la entrada artefacto resuelta, el sector ya no
es «de entradas». M1 (≤ 25 %), M2 (≥ 40 %), M5 (≥ 5 %) y M8 (≥ 5/10) **pasan** en c0 y punta-sube; **M7 no** (x p90 0,41, criterio 0,6): los
semáforos no están saturados, lo que cambia es que ya no queda otra pérdida que tapar. El M5 de c0 (−13,7 % con ciclo 60, 3 semillas, ruido de planes ±4 %) es la
primera señal de holgura real en un sector, pero conviene confirmarlo con 5+ semillas antes de tratarlo como techo. En la hora 18 también se movieron 462 veh/h (Camino Lateral Ruta 5 y otras) y 12 veh/h de la hora 7 no encontraron lugar; la mejora de la tarde es
menor (TTI 5,91 → 5,66, entrada 34 % igual). Los planes de Webster del escenario se recalcularon (`controls-la-serena-centro-este-c40*.json`).

**Coquimbo centro y Aguirre v2** (solo descomposición, c0, 3 semillas, Webster viejo sin recalcular):

| | Espera de entrada | Semáforos (b) | Sin semáforo (c) | TTI B | Completados | Se movió (hora 7) |
|---|---|---|---|---|---|---|
| Coquimbo antes | 35,0 % | 15,9 % | 35,3 % | 4,08 | 77 % | – |
| Coquimbo después | 33,4 % | 14,8 % | 36,4 % | 4,42 | 74 % | 91 veh/h (Alessandri 63, Oliver 28; Baquedano 116 en la hora 19) |
| Aguirre v2 antes | 11,2 % | 30,1 % | 37,0 % | 3,67 | 86 % | – |
| Aguirre v2 después | 18,3 % | 27,1 % | 31,9 % | 3,85 | 85 % | 220 veh/h (Isabel Bongarot 325, Estadio 178, Diego de Almagro 129 en la hora 7–9) |

En ninguno de los dos mejora: Coquimbo apenas toca la demanda (la cola de Alessandri no era solo un asunto de caudal asignado) y en Aguirre v2 el exceso
pasa a otras entradas de un carril y la espera de entrada sube. El arreglo ayuda donde el exceso tenía a dónde ir (centro-este) y no es universal. Archivos:
`results/diag-coquimbo-centro-cap.json`, `results/diag-aguirre-v2-cap.json` (antes: `results/pre-capacidad/`).

**Límites.** Cola por entrada medida con una semilla; 3 semillas en la descomposición; el máximo de la sensibilidad (C60 −13,7 %) es el mejor de 5 planes, es decir, está sesgado a la baja; la
regla no mira el cruce siguiente (solo carriles × saturación × frac); el exceso solo sube de jerarquía; no se arregló la asignación en sí (`assignment.py`, giros A45).

## 9. Entrenamiento e4-ce (banco de pruebas en centro-este, 14-12-2026, A50–A51)

Decisión del dueño: entrenar igualmente en centro-este con lo que mejor funcionó (imitación sobre Webster y luego ES solo de la cabeza), con opciones ±15 s de 5 en
5 (A29), fitness TTI B abierto y J (A30) en la evaluación. Nota: la demanda de la corrida es la de la sección 8 (frac 0,3) tal como estaba al lanzar; un ajuste posterior
(`_cap_entries` movía algo menos de lo pedido; 12 veh/h de diferencia) no la cambia en lo sustancial pero un `--resume` cargaría el código nuevo.

**La red corre directo en la nueva topología** (grafo de 85 semáforos, 114.241 parámetros; el número de nodos no está en los pesos). Lo que se tocó:
- **Opciones**: `EnvParams.step_s` (A50); `--max-delta 15 --step 5` en `train_es.py` y `pretrain_imitation.py`: 7 opciones en vez de 11 (la cabeza se reentrena entera; no se reutilizan los pesos de `e2-head-long`).
- **Escenario**: `--city`, `--static-hour 7`, `--webster <controls-*.json>`, `--cma ''` (no hay plan CMA-ES de este sector; solo se comparan fijo y Webster). `train_es.py --resume` lee todo de `config.json`.
- **Evaluación**: se reporta J = media + 0,5 (p90 − media) de TTI B abierto en las 5 semillas (2001–2005) para la red y cada referencia, y `J_pct` contra cada una.
- **Desactivado: el predictor gris** (`predictor.use=false`, consecuencias = 0, A51): su prior `build/predictor/online-prior.npz` (tasas y tiempos por dirección), la calibración física y las copias residuales son de la red de Aguirre; no valen en otra topología y reentrenarlos no es barato. Por eso no se parte de `e2-head-long`.
- Arreglado de paso: `pretrain_imitation.py` fallaba (`train_subset` faltaba en su `Namespace`).

**Imitación** (`runs/imitation-e4-ce`, `pretrain_imitation.py --processes 2`, 3 iteraciones DAgger β 1 / 0,75 / 0,5 × 42 episodios de mundos aleatorizados, 90 min): exactitud 0,988 (en los verdes donde Webster cambia algo, 0,78 tras la primera iteración). Evaluada (5 semillas): TTI B abierto
3,970 (c = 0) y 4,023 (c = 1), contra Webster **−5,1 % ± 3,7 (4/5)** y **−5,3 % ± 2,2 (4/5)**, contra el plan fijo −0,9 % / −3,5 %; J −6,0 % / −6,3 % contra Webster. En este sector el plan de Webster es **peor**
que el plan fijo de la red (Webster pierde ~4 % en c = 0), así que «ganarle a Webster» aquí es un listón bajo; el listón relevante es el plan fijo (y el mejor plan C60 de la sección 8).

**ES** (unidad `semaforos-es`, `--name e4-ce`): cabeza solamente (23.680 de 114.241 parámetros), población 48, sigma 0,05, 700 generaciones, currículo lineal hasta la 500, `--init-weights runs/imitation-e4-ce/theta.npy`, evaluación cada 5 generaciones, 14 procesos.
~80 s por generación a 1.400 % ⇒ ~15,5 h de CPU plena (esta noche hasta las 08:00, de día a 200 % casi no avanza, la noche siguiente 22:00–08:00): termina hacia la noche del 15 al 16.
Lanzamiento exacto:

```text
systemd-run --user --unit=semaforos-es --working-directory=/home/simo/Projects/semaforos-ia -p CPUQuota=200% -p MemoryHigh=9G -p MemoryMax=12G -p Nice=10 -p OOMScoreAdjust=800 --setenv=PYTHONUNBUFFERED=1 \
  .venv/bin/python -u train_es.py --name e4-ce --city data/cities/la-serena-centro-este.json --static-hour 7 \
  --webster results/controls-la-serena-centro-este-c40.json --cma '' --max-delta 15 --step 5 --share-round-weights \
  --set predictor.use=false --set arch.center_bias_init=0.0 --init-weights runs/imitation-e4-ce/theta.npy \
  --train-subset head --sigma 0.05 --population 48 --generations 700 --curriculum-generations 500 --eval-every 5 --processes 14
systemctl --user set-property --runtime semaforos-es.service CPUQuota=1400%     # es de madrugada; los temporizadores lo hacen a las 22:00 y lo bajan a las 08:00
```

Los temporizadores `semaforos-cpu-noche` (22:00, 1.400 %) y `semaforos-cpu-dia` (08:00, 200 %) no existían: se recrearon con `systemd-run --user --on-calendar` (`systemctl --user list-timers 'semaforos-cpu-*'`).

**Primera evaluación (generación 5, c = 0 / c = 1)**: TTI B abierto 3,754 / 3,947; contra Webster **−10,4 % ± 2,3 (5/5)** / −7,4 % ± 2,3 (5/5); contra el plan fijo **−6,5 % ± 1,0 (5/5)** / −5,7 % ± 2,1 (5/5);
J 3,859 / 4,266 (−10,2 % / −6,6 % contra Webster). El techo esperado era 0–3 % contra el mejor plan; esto es contra fijo y Webster, no contra C60.

**Cómo monitorear**: `journalctl --user -u semaforos-es -f -o cat --since "2026-12-14 03:48"` (las líneas `EVAL gen N`), `runs/e4-ce/eval.jsonl` (una línea por evaluación, con `J` y `J_pct` por referencia), `runs/e4-ce/log.jsonl`
(una por generación), `systemctl --user status semaforos-es`. Reanudar: `train_es.py --name e4-ce --resume`. Parar: `systemctl --user stop semaforos-es`.
