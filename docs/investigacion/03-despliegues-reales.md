# 03 · Despliegues reales e industria en control semafórico con IA

Fecha de la investigación: 2026-12-09. Solo búsqueda y lectura web (sin APIs de pago).
Ángulo: qué funciona fuera del paper. Ámbito: proyecto de 44 nodos en La Serena, una central que cada ~3 min ajusta verdes con cambios enteros de -5..+5 s, objetivo = demora total de la red.

Convención de confianza usada en todo el documento:

- **[V]** verificado en una fuente primaria o independiente (paper revisado, informe de una agencia, auditoría).
- **[A]** autoinformado por el autor o el operador (paper del propio equipo, informe de la ciudad) sin evaluación independiente.
- **[M]** marketing o cifra de prensa que repite al proveedor, o proyección/meta que no es un resultado medido.

Límite de la investigación: cada dato salió de una o dos búsquedas y de las páginas que pude abrir. Varios PDF no eran legibles por el fetch y los pasé por `markitdown` (Surtrac, Real Deal, LemgoRL). No pude abrir `tandfonline` (403). No encontré nada verificable de Baidu, Huawei, Hikvision ni DiDi, ni de Hamburgo (más allá de ser ciudad de Green Light), ni de Ciudad de México. Eso es una laguna de mi búsqueda, no prueba de que no exista.

---

## 1. Resumen ejecutivo

1. **Ningún sistema comercial a escala usa RL puro que decida solo.** Lo desplegado se reparte en tres familias: (a) optimización/planificación en línea (Surtrac, SCOOT, SCATS, InSync), (b) recomendaciones offline revisadas por ingenieros (Google Green Light), (c) sistemas de IA cuyo algoritmo no se publica (City Brain, Shanghái, Beijing, NoTraffic). La revisión de Chen, Fang y Sadeh (2022) y el artículo de Fraunhofer (2021) afirman que no había un solo despliegue de RL real; no encontré evidencia posterior que lo contradiga con medición de rendimiento.
2. **El caso más cercano a RL en calle es Vivacity (Manchester/Salford, UK)**: un agente RL entrenado en microsimulación calibrada con sensores, controlando 3 y luego 5 cruces. Cifra publicada: 23 % menos tiempo de viaje en un cruce, 55 s a 43 s [A/M, del proveedor, sin evaluación independiente]. Hay un segundo caso académico: Chattanooga (EE.UU., oct. 2023), 4 cruces, política RL congelada, ensayos supervisados de minutos, **sin medir mejora de tráfico** [V como demostración de integración, no de rendimiento].
3. **Las ganancias grandes (20-40 %) casi siempre se miden contra bases débiles** (planes fijos o desactualizados): Surtrac 25,8 % en tiempo de viaje, Birmingham (Michigan) con semáforos de tiempo fijo viejos, Hangzhou 15 %, Tucson 46 %. Contra sistemas ya adaptativos las mejoras publicadas son de 2-17 %. Esto condiciona qué línea base debemos usar nosotros (ver sección 5).
4. **Google Green Light es el despliegue más grande y el más parecido a nuestra decisión** (ajustar splits/offsets de planes existentes con cambios pequeños), pero con un humano aprobando cada recomendación. Resultados oficiales: hasta 30 % menos paradas, hasta 10 % menos emisiones, "early", sobre 70 intersecciones y sin publicar auditoría. São Paulo habla de ~10 % menos paradas y de "cambios sutiles"; Seattle revirtió un cambio por no dar beneficio neto; Manchester ignoró muchas recomendaciones por prioridades de buses.
5. **El obstáculo real al RL no es el algoritmo, es la tubería de datos a producción:** sensores ruidosos o caídos, comunicaciones, cumplimiento normativo (verdes mínimos, despejes, peatones), interpretabilidad y bases de comparación débiles. Todos los trabajos que se acercaron a la calle (LemgoRL, Chattanooga) pusieron una **capa de seguridad determinista** entre el agente y el controlador.
6. **Nuestra decisión de diseño (ajuste de verdes ±5 s cada ~3 min) coincide con lo que sí está en producción:** SCOOT/SCATS ajustan splits/ciclo/offset de forma incremental y acotada, y Google recomienda cambios chicos. Es el nivel de autonomía que las autoridades aceptan. Un RL que elija fase por fase cada segundo es lo que nadie ha puesto en calle.
7. **En Chile la central existente es SCOOT (Siemens) con >2.500 intersecciones en Santiago (UOCT)**, y Google Green Light opera en 10 cruces de Santiago (fase inicial, sin resultados medidos publicados). Para La Serena habría que confirmar con la Seremitt o el municipio qué controladores y qué protocolo (UTC/NTCIP/otro) tienen los 44 nodos; no lo investigué.

---

## 2. Tabla comparativa

| Sistema | Qué decide | Frecuencia | Arquitectura | Modelo | Resultado medido (confianza) | Observaciones |
|---|---|---|---|---|---|---|
| Google Green Light (2022- ) | Recomienda ajustes de plan: verde/split, coordinación entre pares de cruces (offset), ciclo | Offline; el ingeniero aplica en ~5 min | Central en la nube de Google, humano aprueba | ML sobre trayectorias de Maps (infiere plan actual y paradas) + modelo de interacción entre vecinos | Hasta 30 % menos paradas, hasta 10 % menos emisiones, sobre 70 cruces/12 ciudades [A/M]. São Paulo ~10 % menos paradas [A] | Sin sensores propios; un cambio revertido en Seattle; Manchester ignoró recomendaciones; cifras de emisiones modeladas |
| Surtrac / Rapid Flow (Pittsburgh, 2012- ) | Secuencia y duración de fases (extiende/acorta verde) | Cada ~1 s, horizonte ~120 s | **Descentralizado**, cada cruce con su agente y mensajes de flujo proyectado a vecinos | Planificación/optimización (scheduling), no ML | Piloto 9 cruces: tiempo de viaje -25,8 %, paradas -31 %, espera -40,6 %, emisiones -21,5 % [A: CMU, 12 rutas, GPS]. Estudio posterior de 23 cruces con GPS/INRIX: menos paradas y mejor confiabilidad [V, resumen de revista] | 4 de 12 rutas empeoraron (las que el plan antiguo priorizaba). Escala: 9 a 50 cruces (2018) y más en EE.UU. |
| SCOOT (UK, Siemens/TRL) | Split, ciclo y offset | Split cada fase, offset cada ciclo, ciclo cada ~5 min | Centralizado por región | Optimizador en línea con modelo de colas | Delay -2 % a -28 %, tiempo de viaje -5 % a -29 % (resumen FHWA) [V] ; Toronto 1993: -17 % demora, -22 % paradas [V] | Se degrada si no se recalibra (Vivacity dice hasta 30 % con los años [M/A]) |
| SCATS (Sydney) | Ciclo, splits, offsets entre planes preexistentes | Por ciclo | Jerárquico: regional + local | Selección entre planes por grado de saturación | Delay +3 % a -19 %, viaje 0 % a -20 % (FHWA) [V] | Rango incluye casos sin mejora |
| InSync (Rhythm Eng.) | Fases y verdes con video por acceso | Tiempo real | Corredor, controlador adaptativo | Optimización propia | Virginia (VTRC 2015, 13 corredores): mejora condicional, no sirve si está sobresaturado o ya funciona bien [V]. Missouri 2010: menos viaje, paradas y combustible [V/A] | Sube demora de calles menores |
| Alibaba City Brain (Hangzhou) | Semáforos de ciertos cruces + eventos, vehículos de emergencia | No publicado | Central en la nube | No publicado (se habla de IA/visión) | Velocidad +15,3 % en 128 cruces; Xiaoshan +11 % donde hay datos [M, la propia Alibaba y medios] | Cifras de cruces inconsistentes (128 vs >1.000) |
| Shanghái (policía, 2025-26) | Fases de cruces | No publicado | Central | "Modelo de IA", algoritmo no nombrado | Velocidad +12,9 % en 360 cruces; un cruce +14,4 % [M/A, gobierno] | Plan de llegar a 1.800 cruces |
| Beijing Tongzhou (caso ITU) | Alterna adaptativo, onda verde y control regional | Según horario | Central | No se dice si hay aprendizaje | Velocidad +15,6 %, tiempo de viaje -32,5 % en vías principales [A, caso ITU, sin base clara] | El propio caso dice que quedan límites de calidad de datos y de excepciones |
| NoTraffic (Tucson, Phoenix, Missouri City) | Fases con radar+cámara y nube | Tiempo real | Edge + nube | IA propietaria | Tucson: hasta -46 % demora en hora punta, >80 cruces [M]; Missouri City: hasta -30 % tiempo en AM, corroborado con travel-time floating car de la propia ciudad [A]. Caltrans evaluó solo la detección | Evaluación independiente de Phoenix (MAG) anunciada, sin resultados que hallé |
| Vivacity Labs (Manchester/Salford, Cambridge, Peterborough) | Probablemente fases/etapas (no lo especifican) | Tiempo real | Un agente por región de 3-6 cruces | **RL** entrenado en microsimulación calibrada | 23 % menos tiempo en un cruce (55 s a 43 s, 103.525 vs 57.660 viajes); simulación 6 cruces: -45 % espera [A/M] | Se comprometieron a buscar una evaluación independiente; no la hallé |
| Yunex (Siemens) Yutraffic FUSION (Ellwangen DE, Ann Arbor) | Ajusta tiempos de 12 semáforos con pronóstico de horas | Pronóstico + ajuste | Central | IA con predicción (no se dice RL) | Piloto de 6 meses por evaluar | Sin resultados al momento |
| Chattanooga MLK Smart Corridor | Fase SWITCH/STAY por cruce | ~decenas de ms de latencia | Descentralizado, 4 cruces | MARL con grafo, congelado | Sin mejora de tráfico medida; solo integración y seguridad [V] | Capa determinista cambió 77,5 % de los SWITCH a STAY |
| UOCT Santiago de Chile | Plan de semáforos, 2.500+ cruces | Tiempo real | Central | SCOOT (Siemens) | Sin evaluación pública que haya hallado | Chile: licitaciones concentradas en una empresa según La Tercera |
| Bogotá | Semáforos "inteligentes" en 193 cruces | n/d | Central | n/d | Meta de 25 % menos tiempo de viaje total [M, proyección] | Sin tiempos medidos publicados |

---

## 3. Fichas

### 3.1 Google Project Green Light (Maps, 2022-2025)

- **Qué es y qué decide.** Inicia como proyecto de Google Research en 2022-2023. Infiere de los datos de conducción de Maps los parámetros del plan existente: longitud de ciclo, tiempo de transición, split de verdes, coordinación y operación de sensores. Luego modela cómo se detienen y arrancan los autos, la espera promedio y cómo se acoplan cruces vecinos, y propone cambios, por ejemplo verde, y sincronizar cruces contiguos para crear "olas verdes". No requiere hardware nuevo [V, página oficial].
- **Quién decide.** Siempre el ingeniero de tránsito: un panel por ciudad con mapa de recomendaciones, el funcionario acepta o rechaza cada una y después ve un informe de impacto. Los cambios se aplican con las herramientas existentes "en tan poco como 5 minutos" [V, página oficial].
- **Escala.** Cifras distintas según la fecha: 70 intersecciones en 12 ciudades (oct. 2023: Abu Dabi, Bali, Bangalore, Budapest, Haifa, Hamburgo, Hyderabad, Yakarta, Calcuta, Manchester, Río, Seattle) ; 2025: ~540 intersecciones con recomendaciones, ~420 añadidas en 2025, página oficial habla de más de 100 ciudades [A]. Monterrey declara 157 cruces con la tecnología (blog de Google México, sep. 2025). Santiago de Chile, 10 cruces en fase inicial (24horas, ene. 2025). São Paulo con la CET.
- **Resultados.** "Hasta 30 % menos paradas y hasta 10 % menos emisiones en intersecciones" con datos de pruebas 2022-2023, con el propio Google avisando que son estimaciones tempranas, basadas en un análisis antes/después propio, y que la emisión se modela con un modelo del Departamento de Energía de EE.UU. con un solo tipo de vehículo [A]. En Brasil, la CET dijo ~10 % menos paradas y "alteraciones sutiles" [A]. No hay evaluación independiente de ninguna ciudad.
- **Críticas y problemas documentados (Scientific American).**
  - Optimiza una sola variable: paradas de autos. Los sitios de prueba se eligieron evitando carriles de bus y bici, tranvías y cruces peatonales intensos.
  - Seattle revirtió un cambio porque "no dio beneficio neto"; en Manchester los ingenieros ignoraron con frecuencia las sugerencias por prioridad de buses o por mantener tráfico fuera de zonas residenciales.
  - Henry Liu (U. de Michigan) recuerda que las ganancias dependen de la línea base; Birmingham (Michigan) usaba semáforos de tiempo fijo viejos.
  - Solo 4-5 % de los semáforos de EE.UU. son adaptativos.
- **Investigación publicada del equipo** (página de Green Light): detección de cambios no intencionales de plan en más de 9.900 cruces de 10 ciudades (muchos cambios aumentaron la demora), estimación de horas de inicio de planes periódicos, coordinación de pares de cruces probada en Yakarta, Río, Calcuta y Haifa, y variabilidad día a día en 162 cruces de Haifa.
- **Lección.** Cambios pequeños y revisables sobre planes existentes son aceptables para autoridades y producen beneficio, pero el beneficio no está demostrado de forma independiente y las prioridades no vehiculares reducen el espacio donde se puede optimizar.

### 3.2 Surtrac / Rapid Flow Technologies (Pittsburgh)

- **Qué decide.** Secuencia y duración de fases: programa en cada cruce las llegadas proyectadas en un horizonte rodante (H = 120 s, resolución de 0,1 s en el piloto), y puede extender la fase vigente con extensión mínima de 1 s, es decir, puede reajustarse cada segundo [V, paper TRB 2013 leído con markitdown].
- **Arquitectura.** Totalmente descentralizada: cada cruce es un agente, comparte con vecinos los flujos proyectados de salida; los detectores de salida del cruce aguas arriba actúan como detectores de avance del siguiente. Si cae un enlace menos de ~20 s sigue con datos recientes; si falta información se usa un pronóstico de media móvil. Se montó sobre un controlador actuado existente (el controlador conserva mínimos y despejes).
- **Modelo.** Planificación/optimización de scheduling (no RL). Detección por video más sensores en barra de pare y avance.
- **Resultado.** Piloto de 9 cruces en East Liberty, 12 rutas, antes (marzo 2012) y después (junio 2012), con GPS en 3 corridas por franja: tiempo de viaje -25,8 %, velocidad +34 %, paradas -31 %, espera -40,6 %, emisiones -21,5 % (29.940 vehículos). Mejor en mediodía (-32,8 %), peor en tarde punta (-22,7 %). Cuatro de las doce rutas empeoraron, dos de ellas las que el plan previo favorecía [A: autores del sistema]. Un estudio posterior con GPS e INRIX en un corredor de 23 cruces halló menos paradas y mejor confiabilidad [V, solo el resumen].
- **Aceptación.** De 9 cruces (2012) a 50 (2018) con fondos de USDOT/PennDOT para ~150 más; despliegues comerciales en Atlanta, Portland (ME), Needham y Quincy (MA) en 2018. Actualización posterior para coordinar con peatones y buses. Las proyecciones de beneficio-costo 20:1 de USDOT son modeladas [M].
- **Lección.** Lo que escala en la práctica no es un cerebro central sino algo que *respete el controlador existente* y falle de forma elegante.

### 3.3 SCOOT, SCATS, MOVA, InSync (adaptativos clásicos)

- **SCOOT** optimiza splits (cada cambio de fase), offsets (cada ciclo) y ciclo (cada pocos minutos) con modelo de colas, centralizado por región. **SCATS** elige entre planes preprogramados y ajusta ciclo/splits/offsets según grado de saturación, con jerarquía regional y local. Ambas existen hace 40-50 años y son la referencia que cualquier IA debe batir [V, FHWA].
- **Rangos de campo (resumen FHWA/ITS KRS):** SCOOT, demora -28 % a -2 %, viaje -29 % a -5 %; SCATS, demora -19 % a +3 %, viaje -20 % a 0 %. Hay casos sin mejora o con empeoramiento [V].
- **Degradación y mantenimiento.** El proveedor Vivacity afirma que SCOOT pierde hasta 30 % de rendimiento con el tiempo y que la recalibración manual es cara [M, de un competidor].
- **MOVA** (para cruces aislados, UK): no hallé cifras.
- **InSync:** evaluaciones independientes mixtas. Virginia (VTRC 2015, 13 corredores) halló mejora en el corredor principal solo si no hay sobresaturación ni dispersión de pelotones ni buen funcionamiento previo; Missouri halló mejoras con aumento de demora en calle menor compensado.
- **Lección.** El desempeño de un adaptativo depende de **dónde se instala**: corredores no saturados y con mala calibración previa son los que más ganan. La red de 2×2 km en hora punta probablemente tenga zonas saturadas donde los beneficios se achican.

### 3.4 Vivacity Labs (UK): lo más cercano a RL en calle

- **Qué hace.** Un agente de IA para una región de cruces, "análogo a una región SCOOT": tres cruces independientes en Manchester (2020), luego tres vecinos en Blackfriars (Salford, sept. 2020) y cinco cruces; después Cambridgeshire y Peterborough con cinco más. Entrenado con **RL en microsimulación calibrada con datos históricos de sensores**; sensores propios que clasifican nueve tipos de usuario [A, artículo de Vivacity en Highways News, 2021].
- **Qué decide.** El artículo no especifica fase/tiempo exacto. Se dice que el agente aprende "cómo desempeñarse en el mundo real" sin planes horarios fijos.
- **Resultados.** 23 % menos tiempo de viaje en un cruce (55 s a 43 s, 103.525 viajes con el sistema incumbente vs 57.660 con Vivacity) [A/M]; simulación de 6 cruces: -45 % espera contra VA o System D; "hasta 30 %" en pruebas reales. La empresa dijo que buscaría evaluación independiente; no la encontré.
- **Seguridad.** El artículo no describe restricciones; sí alertas de fallos que se afinan antes de operar sin supervisión.
- **Lección.** Hay un camino viable "simulador calibrado, RL, una región pequeña, y alarmas"; pero la cifra pública es de un solo cruce y sin auditoría.

### 3.5 Chattanooga (EE.UU.): MARL en calle, solo demostración

- Política MARL descentralizada con grafos, entrenada en un gemelo digital VISSIM calibrado con datos reales; en campo, parámetros congelados (solo inferencia). Cuatro cruces del MLK Smart Corridor con controladores Siemens M60 (SEPAC) vía NTCIP. Tres ensayos supervisados de 5-15 min el 20 y 23 de octubre de 2023, actuando de verdad sobre la señal [V, paper en Symmetry, 2026].
- Resultados: latencia entrada-salida mediana 30-47 ms, p95 ~100 ms; una capa determinista de seguridad convirtió 77,5 % de las órdenes SWITCH del agente en STAY y nunca convirtió un STAY en SWITCH. **No se midió mejora de tráfico**: no hubo control base en las mismas ventanas, demanda baja-moderada.
- **Lección:** el primer RL en calle lo frena el cumplimiento normativo; el agente propone y una capa de reglas dispone.

### 3.6 Lemgo (Alemania): LemgoRL

- Fraunhofer IOSB-INA, Stührenberg y otros. Primero un simulador realista del cruce OWL322 con todos los usuarios (autos, ciclistas, peatones, buses), 8 fases diseñadas por ingenieros, y una **Traffic Signal Logic Unit (TSLU)** que impone mínimos de verde, despejes y fase de todo-rojo, de modo que el agente RL solo elige entre 7 acciones válidas. Dice que "no hay despliegue real de un TSC basado en RL hasta hoy"; para llegar a calle faltan sensores cámara/radar y un módulo de extracción de rasgos en un computador de borde [V, paper leído].
- No hallé evidencia de que se haya completado el despliegue en Lemgo.

### 3.7 Alibaba City Brain (Hangzhou) y otros chinos

- **Qué se sabe.** Piloto en el distrito Xiaoshan (sept. 2016-2017); la propia Alibaba cita +11 % de velocidad donde hay datos suficientes y 2-3 % donde hay pocos (SCMP); +15,3 % en velocidad en 128 cruces controlados y tiempo de viaje en puentes reducido (Xinhua vía medios); CNN habló de más de 1.000 semáforos coordinados y de llegada de emergencias a la mitad [M]. Una cifra de CACM dice 15,3 % menos tiempo de viaje promedio.
- **Lo que no se sabe.** El algoritmo, el ciclo de decisión, la base de comparación. Las cifras de número de cruces no cuadran entre fuentes. Sin evaluación independiente que haya hallado.
- **Shanghái.** Policía informó en enero de 2026 de un "modelo de IA de gestión de congestión" en 360 cruces con velocidad +12,9 %, entrenado con conocimiento experto de la policía; meta de 1.800 cruces. Un cruce, +14,4 % de velocidad y -10,6 % de paradas ajustando extensión de fases [A/M].
- **Beijing Tongzhou (caso ITU, 2026).** Velocidad +15,6 %, tiempo de viaje -32,5 % en vías principales, alternando adaptativo, onda verde y control regional según horario [A]. El propio caso menciona límites en completitud y exactitud de datos y en respuesta a condiciones excepcionales.
- **Baidu, Huawei, Hikvision, DiDi.** No encontré despliegues de RL de estas empresas ni resultados. Las referencias a Jinan, Hangzhou y Shenzhen que aparecen en papers de RL (p. ej. MTLight, CityLight) son **conjuntos de datos de benchmark en simulación**, no despliegues. Un paper de 2024 sobre RL a escala de ciudad dice explícitamente que ninguno de estos métodos se ha desplegado.
- **Cuidado con la literatura:** hallé dos preprints de RL regional de agente único (arXiv 2503.09252 y 2511.00549) **retirados en enero de 2026** porque las mejoras venían de un factor de escala de demanda mal aplicado y no del control. Es un recordatorio de la fragilidad de los resultados de simulación.

### 3.8 NoTraffic (EE.UU.)

- Radar+cámara y nube, con IA propietaria; Tucson (>80 cruces) "hasta 46 % menos demora en hora punta" [M]; un despliegue anterior en West Ajo Way con -23 % [M]. Missouri City (Texas): la propia ciudad midió con vehículo flotante y corroboró hasta -30 % en tiempo AM [A]. Phoenix: se anunció una evaluación independiente de un grupo universitario (MAG); no hallé resultados. Caltrans evaluó (2025) solo los sensores híbridos, no el rendimiento de la señal. Maricopa County: un piloto de IA adaptativa (proveedor no nombrado en mi fuente) reportó 322 horas semanales menos de demora vehicular, de una semana de evaluación [A].

### 3.9 Europa y Yunex/Siemens

- **Yunex Yutraffic FUSION**: Ellwangen (Baden-Württemberg) pilota 6 meses un control de red con IA que pronostica con horas de anticipación y ajusta tiempos de 12 semáforos; Ann Arbor lo adoptó en abril de 2025. No se dice que sea RL y no hay resultados publicados.
- **Hamburgo y Manchester** aparecen como ciudades de Green Light; en Manchester, TfGM (2.400 semáforos) dice que Green Light le mostró oportunidades que no veía.
- **Birmingham, Michigan (U. Michigan, Liu).** Optimización de plan con datos de trayectorias de vehículos conectados a baja penetración (Nature Communications 2024, 34 cruces) y un informe de campo en un corredor: control delay -17,4 % y paradas -20,4 % frente a -13,7 % y -14,9 % de la optimización tradicional con conteos [V, abstract; confirmar si es el mismo corredor]. Útil como referencia de "ML de datos de trayectorias" con base tradicional razonable.

### 3.10 Latinoamérica

- **Santiago (UOCT):** control centralizado SCOOT; según ITS International la instalación Siemens PC SCOOT supervisa equipos de >2.500 intersecciones y la UOCT calificó la migración de exitosa; un informe técnico brasileño indica que los sistemas (semáforos, CCTV, paneles) son autónomos entre sí. No hay evaluación pública que haya encontrado. Green Light en 10 cruces (24horas, 2025). Contexto: La Tercera sobre concentración del mercado de semáforos en una empresa.
- **Bogotá:** 193 intersecciones "inteligentes" habilitadas; la meta de 25 % menos tiempo de viaje total es proyección [M]; no hay tiempos medidos publicados.
- **São Paulo (CET):** colaboración con Google; ~10 % menos paradas "con cambios sutiles" [A]. **Río:** CET-Rio informa que en el mejor cruce la fluidez mejoró 71 % (un solo cruce, [A]).
- **Ciudad de México:** sin información hallada. **Monterrey:** 157 cruces con Green Light (Google México).

---

## 4. Por qué el RL casi no se ha desplegado

Fuente principal: Chen, Fang y Sadeh, "The Real Deal" (CEUR, 2022), leído completo, más Müller et al. (Fraunhofer, LemgoRL), 2021, y un estudio de robustez de 2026.

1. **Incertidumbre en detección.** Muchos papers asumen estados limpios (posiciones exactas de vehículos en SUMO). En campo, lazos inductivos se desgastan, video falla de noche y con clima, y las agencias configuran detectores distinto. Recomiendan estados simples (conteos, ocupación, cola) porque se depuran y generalizan mejor; hay evidencia de que ocupación y velocidad rinden casi igual que posiciones precisas. Surtrac sobreestima colas a propósito porque es preferible a subestimarlas.
2. **Fiabilidad de comunicaciones.** El control real es jerárquico (centro de gestión, controlador maestro de campo, controladores locales; 90 % de los sistemas en EE.UU. son lazo cerrado) con hardware heterogéneo y viejo. Comunicación entre agentes asumida perfecta en los papers; hace falta diseñar para fallas de enlace.
3. **Cumplimiento e interpretabilidad.** Verdes mínimos, despejes, todo-rojo, peatones, prioridad a transporte público y emergencias; reguladores en Alemania, UK y China exigen reglas. Piden que las políticas sean auditables por las agencias y se evalúen también en seguridad, no solo en demora.
4. **Usuarios heterogéneos.** Simuladores con solo autos producen políticas subóptimas o inaceptables; hay que incorporar peatones, ciclistas, buses y emergencias.
5. **Líneas base débiles.** Un estudio de robustez (2026) nota que el RL se compara sobre todo contra tiempo fijo, no contra control actuado/adaptativo, que es el estado de la práctica.
6. **Enfoque de investigación.** Los papers se concentran en contribuciones algorítmicas y no en la tubería datos-a-despliegue; todos listan "despliegue real" como trabajo futuro. Los autores ven al RL "más cerca del despliegue de lo que sugiere el estado del arte" si se atienden estos puntos.
7. **Resultados frágiles.** Dos preprints de RL regional retirados en 2026 por error de evaluación.

Mi lectura (inferencia, no cita): el riesgo asimétrico también pesa. Una autoridad pública gana poco si un RL mejora 10 % y pierde mucho si hay un incidente; por eso lo que se acepta son sistemas que cambian parámetros dentro de límites y con un humano o regla encima.

---

## 5. Lecciones aplicables a nuestro diseño

Diseño: central, pulso ~3 min, cambios enteros ±5 s por verde, objetivo demora total de la red, simulador propio rápido, 44 nodos, 2×2 km.

1. **El nivel de acción elegido es el que sí se acepta en producción.** SCOOT/SCATS/Google modifican splits/offsets/ciclo de forma incremental y con límites. Mantener el ±5 s por pulso y agregar topes absolutos (verde mínimo y máximo, ciclo máximo, razón de cambio por hora) como capa determinista, como la TSLU de Lemgo o la capa de Chattanooga.
2. **La línea base debe ser realista.** Comparar no solo contra el plan fijo actual sino contra un "SCOOT/SCATS simplificado" (reparto de splits proporcional a demanda saturada, tipo Webster/Greentime por pulso) y contra Surtrac-like local si es factible. Las ganancias de 25-46 % de la literatura vienen de bases fijas; contra adaptativos lo creíble es 2-17 %.
3. **Medir en el simulador con el mismo protocolo que usan las ciudades:** demora, paradas, tiempo de viaje en rutas fijas, por franja horaria, y **reportar las rutas o los cruces que empeoran** (Surtrac: 4/12 rutas). Con objetivo "demora total de la red" conviene vigilar el reparto: las calles menores y los peatones suelen cargar con el costo (InSync, Surtrac).
4. **Aleatorizar sensores y fallas en el simulador** aunque la iteración 1 use sensores perfectos: ruido, detectores caídos, retardo de datos, enlace caído por nodo (política "mantener el último plan válido" como en Surtrac con <20 s de caída). El plan de diferir parámetros de sensores reales está bien, pero el diseño de estado debe ser simple (cola/conteo/ocupación por acceso) para que luego se pueda alimentar con cualquier detector.
5. **Estado simple y rasgos medibles en La Serena.** Papers y Surtrac coinciden en que estados sencillos rinden igual; además serán los que realmente se puedan observar con los conteos disponibles.
6. **Frecuencia de 3 min es defendible, pero tiene riesgo de no capturar llegadas de pelotones.** Surtrac replanifica cada segundo y SCOOT ajusta offset por ciclo; nosotros operamos a escala de franja. Esto puede ser suficiente como **sintonizador de planes** (lo que hace Google) y conviene dejar claro que no competirá con el adaptativo de segundo a segundo en demora fina. Una variante a considerar: que el ajuste de 3 min sea el plan de base y que el controlador local actuado haga el resto.
7. **Pensar en offset y coordinación aunque la acción hoy sea solo verde.** Google investiga coordinación de pares de cruces y la mayor parte de las ganancias de olas verdes viene de ahí. Vale revisar si ±5 s de verde puede reproducir ajustes de offset indirectamente.
8. **Prioridades no vehiculares como restricciones, no como un objetivo.** Seattle y Manchester muestran que sin buses/peatones el beneficio no se acepta. Incluir verdes mínimos peatonales y calles con buses como límites duros en el simulador.
9. **Interpretabilidad y traza.** Registrar por pulso qué cambió y por qué, para auditoría y aceptación (reglas exigidas por Real Deal y por Google con su panel aprobar/rechazar). Un modo "recomendar" (humano aprueba) es el camino realista de entrada en Chile, tal como Green Light.
10. **Detectar cambios de plan no intencionales y deriva.** El estudio de Google en 9.900 cruces halló que muchos cambios de plan aumentaron la demora, y SCOOT se degrada sin recalibración. Prever recalibrar el simulador con datos reales periódicamente.
11. **Cuidado con resultados de simulación propia.** Dos preprints retirados por un factor de demanda. Congelar un conjunto de escenarios de prueba, con verificación de la demanda total, y evaluar en semillas no usadas en entrenamiento.
12. **Aceptación local.** Antes del piloto, confirmar con quién opera los semáforos de La Serena (Seremitt/UOCT regional/municipio) el tipo de controlador y si admite escribir planes cada pocos minutos (en Chile SCOOT/UTC es lo habitual). Es el punto más probable de bloqueo y no lo investigué.

---

## 6. Lo que no pude verificar (para no inventar)

- Baidu, Huawei, Hikvision y DiDi: sin despliegue o resultado hallados.
- Algoritmos de City Brain, Shanghái, Beijing: no publicados.
- Evaluaciones independientes de Vivacity, NoTraffic (Phoenix), Green Light en alguna ciudad.
- Resultados 2020s de Surtrac en Atlanta y Pittsburgh; resultados del proyecto de peatones.
- Si Lemgo completó el despliegue real.
- Ciudad de México; resultados medidos de Santiago, Bogotá y La Serena.
- Cifras exactas de ciudades/intersecciones de Green Light en 2025 (Google da números distintos según la página y la fecha).
- Detalles de MOVA.

---

## 7. Fuentes

Google Green Light
- https://sites.research.google/greenlight/
- https://blog.google/outreach-initiatives/sustainability/google-ai-reduce-greenhouse-emissions-project-greenlight/
- https://www.scientificamerican.com/article/googles-project-green-light-uses-ai-to-take-on-city-traffic/
- https://www.cnnbrasil.com.br/nacional/uso-de-inteligencia-artificial-reduz-transito-em-sp-e-rj/
- https://www.cnnbrasil.com.br/tecnologia/google-firma-parceria-com-cet-para-otimizar-cruzamentos-em-sp/
- https://www.24horas.cl/conciencia-24-7/ciudad-y-transporte/santiago-green-light-tecnologia-google
- https://blog.google/around-the-globe/google-latin-america/google-mexico-20-years/
- https://sdotblog.seattle.gov/2024/01/04/project-green-light

Surtrac / adaptativos clásicos
- https://publications.ri.cmu.edu/storage/publications/pub_files/2013/1/13-0315.pdf
- https://www.itskrs.its.dot.gov/2013-b00820
- https://www.itskrs.its.dot.gov/2013-b00822
- https://www.transportation.gov/utc/surtrac-people-upgrading-surtrac-pittsburgh-deployment-incorporate-pedestrian-friendly
- https://informahealthcare.com/doi/abs/10.1080/15472450.2019.1614445
- https://ops.fhwa.dot.gov/publications/fhwahop13031/chap9.htm
- https://vtrc.virginia.gov/reports/all-reports/15-r24/
- https://rosap.ntl.bts.gov/view/dot/24966

RL y por qué no se despliega
- https://arxiv.org/pdf/2206.11996 (Chen, Fang, Sadeh, "The Real Deal")
- https://arxiv.org/pdf/2103.16223 (Müller et al., LemgoRL)
- https://arxiv.org/pdf/2603.15283 (robustez del RL, 2026)
- https://www.mdpi.com/2073-8994/18/10/1659 (Chattanooga)
- https://arxiv.org/abs/2503.09252 y https://arxiv.org/abs/2511.00549 (preprints retirados)

Vivacity, NoTraffic, Yunex, Michigan
- https://highways-news.com/?p=11489
- https://vivacitylabs.com/smart-junctions-uk5g
- https://www.traffictechnologytoday.com/news/intersections/manchester-uk-rolls-out-first-ever-ai-controlled-smart-intersections-with-vivacity-labs.html
- https://www.notraffic.com/?p=2593
- https://cities-today.com/?p=70929
- https://dot.ca.gov/-/media/dot-media/programs/research-innovation-system-information/documents/final-reports/notraffic-material-evaluation-report-a11y.pdf
- https://erticonetwork.com/?p=144997
- https://informedinfrastructure.com/index.php/post/yunex-city-of-ann-arbor-leads-the-way-in-transportation-technology-with-deployment-of-yutraffic-fusion
- https://www.nature.com/articles/s41467-024-45427-4.pdf
- https://trid.trb.org/View/2742152

China
- https://amp.scmp.com/business/article/2027849/alibaba-cloud-use-artificial-intelligence-smooth-hangzhou-traffic-flow
- https://cacm.acm.org/?p=100966
- https://amp.cnn.com/cnn/2019/01/15/tech/alibaba-city-brain-hangzhou
- https://english.shanghai.gov.cn/en-Latest-WhatsNew/20260116/0c7abee5852c49138bc2ae7d2fdc389c.html
- https://english.shanghai.gov.cn/en-Latest-WhatsNew/20250722/0befacf8afdc4b22a89698c7cb970768.html
- https://www.itu.int/hub/publication/t-joint-u4ssc-2026-9/

Latinoamérica
- https://www.itsinternational.com/its8/news/santiago-migrates-siemens-pc-scoot
- https://www.latercera.com/investigacion-y-datos/noticia/como-una-sola-empresa-obtuvo-luz-verde-para-dominar-el-mercado-de-los-semaforos-en-chile/2L4LN4EJW5GADLGAXF4TYV3ERM/
- https://bogota.gov.co/asi-vamos/conoce-la-semaforizacion-inteligente-en-bogota
- https://www.eltiempo.com/bogota/en-que-va-la-semaforizacion-inteligente-en-bogota-392252
