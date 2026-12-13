# Recapitulación de la semana (6 al 13 de diciembre de 2026)

Borrador para decidir si se redirige la estrategia. Solo hechos medidos y, cuando es hipótesis, dicho como tal.
Fuentes: `docs/arquitectura-red.md`, `docs/supuestos-modelo.md`, `docs/investigacion/07`, `08`, `09`,
`results/*.json` y `runs/*/{config,eval,log}`. Convención de signos en todo el documento: **porcentaje negativo =
la red mejora** (menos TTI B, menos demora); positivo = es peor que la referencia.

Glosario mínimo:
- **TTI B abierto** (la métrica): tiempo total real de todos los viajes (terminados, en curso y solicitudes que aún no
  entran) ÷ el tiempo que tomarían con calles vacías y sin semáforos. Un 10 significa que, en promedio ponderado por
  largo de viaje, se tarda 10 veces lo ideal. Menor es mejor. «Abierto» = cuenta también lo que no terminó, para que
  un plan no gane dejando viajes sin terminar.
- **Webster**: fórmula clásica que calcula los verdes a partir de los flujos medidos. Es la referencia fuerte.
- **ES (estrategias evolutivas)**: entrenar sin gradiente. Se prueban variantes aleatorias de los pesos, se corre un
  episodio con cada una y se mueven los pesos hacia las que dieron mejor resultado. Recibe **un solo número por
  episodio** (el TTI B de toda la ciudad).
- **Semilla**: define el azar del simulador (quién aparece, cuándo, cómo maneja). Misma semilla = mismo tráfico base.
- **Mérito local / escenarios paralelos** (E3): clonar el simulador, cambiar el verde de un solo semáforo y medir la
  diferencia en sus calles vecinas con el mismo azar. Da una señal propia para cada semáforo en vez de un número global.

---

## 1. Qué queremos lograr

**Objetivo declarado:** una red neuronal que cada 3 minutos ajuste los verdes de los 52 semáforos de la zona
Aguirre / Ruta 5 (La Serena) y **baje el TTI B abierto por debajo del mejor control clásico**, con la idea de que
sirva en cualquier ciudad (A18).

- **Métrica de entrenamiento y de evaluación:** TTI B abierto (A10). Se reportan además TTI A, PTI (índice del
  peor 5 % de viajes), viajes terminados, cola virtual, desborde (segundos con una calle llena que bloquea el cruce
  anterior) y cuánto se mueven los verdes.
- **Escenario base:** hora punta con demanda **estática** (constante durante toda la hora; demanda real de la encuesta
  EOD 2010 calibrada con conteos). Episodio = 15 min de calentamiento con el plan fijo actual + 60 min con la red al mando.
- **«Escenarios» de evaluación:** `c0` = el escenario calibrado exacto; `c1` = mundo sorteado completo (demanda ×0,8 a
  ×1,2, reparto origen-destino alterado, otra mezcla de conductores, motos, detenciones en la orilla; A11–A14); `c0,5`
  intermedio; y demanda ×0,8 y ×1,2 sobre c0. Cada episodio es un mundo distinto, pero **dentro del episodio la demanda no cambia**.
- **«Superar a Webster» hoy significa:** en las mismas semillas, TTI B abierto de la red menor que el de Webster, con
  diferencia mayor a ~2 errores estándar. Con 10 semillas, el error estándar de la diferencia es 1,2–2,0 puntos
  porcentuales, así que hace falta una ventaja de unos 3–4 puntos para afirmarla. Webster aquí es **un plan fijo**
  calculado una vez con los flujos del escenario calibrado (no se recalcula en cada mundo sorteado ni en ×0,8 / ×1,2).
- **Cifras de referencia** (evaluación c0, semillas 2001–2005): plan fijo actual 12,10; Webster 10,40; plan fijo de
  CMA-ES 10,76; red actual ≈ 10,2. Con 10 semillas nuevas (3001–3010), Webster queda 12,7 a 15,8 % por debajo del plan fijo en todos los escenarios.

## 2. Qué es el modelo hoy

- **Qué ve.** Un grafo: cruces y calles. Por cada movimiento (de una pista a una calle de salida) ve metros de fila
  detenida y en marcha, ocupación sobre capacidad, qué parte de la fila quiere virar a dónde (matriz de virajes
  estimada, nunca el destino real de cada auto), distancia de la cola al cruce anterior y los verdes vigentes. Cada cruce
  se pasa mensajes con sus vecinos (3 rondas, pesadas por la matriz de virajes) y tiene una memoria entre pulsos.
  No ve conteos crudos ni identificadores: todo en metros y segundos, igual en cualquier ciudad. **No recibe el flujo
  de vehículos** medido con contadores, que es lo que usa Webster; lo tiene que inferir de las colas.
- **Qué decide.** Cada **pulso de 180 s** (A1), para **cada verde de cada cruce** (104 verdes), una de **11 opciones**:
  −5, −4, …, 0, …, +5 segundos respecto del verde vigente (A2). El verde se recorta a 5–60 s (A3). El cambio entra al
  terminar el ciclo en curso (A5). No decide ciclo, ni desfase entre cruces, ni salto de fases: el ciclo resulta de
  sumar los verdes y la coordinación es implícita. Un episodio tiene **20 decisiones por verde**.
- **La predictora (escenario paralelo con mini física).** Antes de decidir, para cada verde y cada una de las 11
  opciones, un mini simulador físico (filas + matriz de virajes, escrito en Rust) con una pequeña red que corrige sus
  errores y 3–5 copias que miden incertidumbre, estima qué pasaría 2 pulsos después. Esa «consecuencia imaginada»
  (cambio de metros detenidos del cruce, cambio de ocupación máxima, incertidumbre) entra como dato a la decisora.
  Error de ocupación por calle: 6,5 / 6,8 / 7,0 m a 1 / 2 / 3 pulsos contra 8,7 / 9,0 / 9,3 de «no cambia nada»; efecto
  local de ±5 s con correlación 0,65–0,74.
- **Cuerpo y cabeza.** Total 114.277 parámetros. El **cuerpo** (percepción, mensajes, memoria; ~90.500) convierte la
  situación en una descripción de cada verde; la **cabeza** decisora (23.716 parámetros) elige entre las 11 opciones.
  Desde e2-head solo se entrena la cabeza; el cuerpo quedó como lo dejó la imitación de Webster.
- **Punto de partida.** Copia de Webster por imitación (DAgger-light, 126 episodios, 95 % de acierto): ya al inicio queda
  10 % mejor que el plan fijo y 4–5 % peor que Webster.

## 3. Línea de tiempo de lo probado

Evaluación periódica en semillas fijas 2001–2005 (nunca usadas para entrenar). Columnas «vs Webster» = diferencia de TTI
B abierto en c0 / c1. Con 5 semillas, **una sola evaluación oscila ±3 puntos** (ver sección 4).

| Intento (fecha) | Qué era y por qué | Resultado | Lección |
|---|---|---|---|
| e2-a (10-dic) | Primera ES completa (población 46, 114 mil parámetros, desde cero). Medir si ES alcanza | Se detuvo en la gen 9. La métrica tenía un agujero (no contaba viajes sin terminar): sus números no valen | Hay que optimizar TTI B **abierto** |
| e2-b (10-dic, 3,2 h) | Objetivo TTI B abierto + predictora conectada. σ = 0,02, bono fijo a «0 s» | **Colapsó a «no hacer nada»**: TTI c0 12,10 = plan fijo (+16,4 % / +13,8 % vs Webster) tras 20 gens | Con σ chica y logits empatados todos los candidatos dan la misma política |
| e2-c (10-dic, 1,9 h) | σ = 0,1, sesgo aprendible 0,2, empates con rango promedio | Atascada en «0 s» en las gen 0–10: c0 11,80 (+13,5 % / +14,3 %) | Desde «no hacer nada» casi toda perturbación al azar empeora: ES no encuentra dirección. **No se parte de cero** |
| Imitación de Webster + DAgger (10-dic) | Enseñar a la red a copiar a Webster por mundo (entropía cruzada, 3 iteraciones) | c0 10,85 (−10,2 % vs fijo; **+4,4 % vs Webster**); c1 +5,3 %. 94,5–95,6 % de acierto; 65–73 % donde Webster cambia algo | Buen punto de partida, pero el maestro usa flujos que la red no ve: se queda 4–5 % atrás |
| e2-d (10-dic a 11-dic, 60 gens, 13,6 h) | ES sobre toda la red desde la imitación (σ = 0,05, población 54) | Evaluaciones c0: +1,0 a +4,9 %; c1: +1,0 a +7,0 %. Sin tendencia. Validación 10 semillas: +5,0 % (c0), +5,6 % (c1), −8,4 % y −10,0 % vs fijo | Con 114 mil parámetros y población 54, ES casi no tiene señal (coseno esperado con el gradiente verdadero ≈ √(54/114.277) = 0,02) |
| e2-d-k2 (10-dic, 10 gens) | Igual a e2-d pero predictora cada 2 pulsos (−39 % por episodio, −30 % CPU por generación) | c0 +3,5 %, c1 +2,4 % en la gen 10 (e2-d: +1,0 / +5,0): sin diferencia detectable (se ≈ 2,6 por evaluación) | El ahorro de cómputo no daña lo aprendido en 10 gens; no se alcanzó a distinguir efectos pequeños |
| CMA-ES de plan fijo (10-dic, 79 gens, 2,3 h) | Optimizar un **único plan fijo** (no es red) sobre TTI B abierto: sirve de vara «mejor plan fijo posible» | En su propio entrenamiento −13 a −15 % vs fijo. Validado puesto desde el calentamiento: −16,9 % (×1,0) vs Webster −19,0 %. **Puesto tras el calentamiento común** (comparable a la red): −6,7 % vs fijo, **+6,8 %** vs Webster | Un plan fijo optimizado queda a la par o peor que Webster: la vara real es Webster. Los dos modos de evaluar dan números muy distintos |
| e2-head (10-dic, 20 gens, 5,5 h) | ES solo sobre la cabeza (23.716 parámetros), población 24 | Gen 15: c0 +0,3 %, c1 +3,6 % (mejor que e2-d con 1/5 del cómputo) | Menos dimensiones = más señal por episodio |
| **e2-head-long** (11-dic, 200 gens, ~4,5 h con 14 procesos) | Lo mismo, largo | Medias por bloque de 50 gens (c0 / c1): +0,6/+1,6; −0,9/+2,3; −1,3/+0,2; −1,7/0,0. Mejor evaluación suelta c0 −4,1 % (gen 190). **Validación 10 semillas nuevas, 5 escenarios:** −11,7 a −15,2 % vs fijo; vs Webster +1,2 ± 1,8 (c0), +4,4 ± 1,6 (c0,5), +0,1 ± 1,8 (c1), −1,7 ± 2,0 (×0,8), 0,0 ± 1,5 (×1,2) | **Empata con Webster, no lo supera.** Meseta desde ~gen 130. Es el mejor modelo hasta hoy |
| e3-a (11 y 12-dic, 278 actualizaciones, 22,8 h) | Actor-crítico con mérito local: K = 4 semillas, horizonte H = 2 pulsos, 14 episodios por actualización (≈ 900 pares medidos). Dar a cada semáforo su señal | vs Webster (c0 / c1): act. 0–50 −1,7/+0,8; 100–150 −0,6/+4,7; 250–278 −1,0/+3,4. Fiabilidad entre mitades de semillas (`split_half_r`) 0,1–0,4 (media 0,26) | No mejora e2-head-long; c1 empeora ~3 puntos. La señal de entrenamiento se parece poco a sí misma |
| Diagnóstico del ruido (12-dic) | 36 estados, 774 candidatos, pool de 32 semillas; K, horizonte y zona | De la varianza del mérito de **una** semilla, solo **8–9 %** es efecto real del cambio de verde (11:1 ruido:señal). Fiabilidad r = 0,27 (K=4), 0,41 (K=8), 0,58 (K=16). Horizonte 1, 2 o 3 pulsos da lo mismo; sumar vecinos de 2.º anillo empeora. Para r ≈ 0,7 harían falta ~25 semillas | El cuello de botella es el número de semillas, no el diseño del mérito. Cada duplicación de K cuesta el doble |
| e3-b (12 y 13-dic, 156 actualizaciones, 21,2 h) | e3-a con K = 16 y H = 1, desde e2-head-long | vs Webster (c0 / c1): act. 0–15 −3,3/−0,1; 40–55 −2,6/+1,7; 80–95 −1,7/+2,1; 120–135 −1,7/+2,5; 140–155 −2,4/+2,7. `split_half_r` 0,5–0,66; crítico r ≈ 0,35. Evaluaciones sueltas oscilan ±3 | La señal sube (r de 0,26 a 0,5–0,66) pero **el resultado no se mueve**: c0 ≈ −2 %, c1 ≈ +2 %, igual que antes de empezar |
| Validación de e3 (13-dic) | Semillas nuevas 3001–3010, 5 escenarios: e2-head-long vs e3-a vs e3-b vs fijo / Webster / CMA-ES / max-pressure | e3-a y e3-b quedan **peor** que Webster en los 5 escenarios (+1,4 a +6,1 %) y peor que e2-head-long en 4–5 de 5. Ver anexo | **E3 se cierra**: lo que parecía ganancia en las semillas de evaluación era ruido o sobreajuste a esas 5 semillas. e2-head-long sigue siendo lo mejor aprendido |

Cómputo (lo que costó y lo que se ahorró): la mini física pasó a Rust (−40 % del episodio frente a numpy; −20 % frente
a numba), `panic=abort` bajó ~6 % el kernel, predictora cada 2 pulsos −39 % por episodio, y entrenar solo la cabeza
bajó la población de 54 a 24. Probado y descartado: AVX2 (sin ganancia), GPU/iGPU (no realista), episodios de 40 min
(correlación de rangos 0,84 / 0,95: no demostrado, no activado), torch/cuantización (la red es ~3 % del tiempo), reusar
evaluaciones viejas (inviable en 114 mil dimensiones). Un episodio con predictora ≈ 28–30 s; una generación de
e2-head-long ≈ 100 s con 14 procesos; una actualización de e3 ≈ 3–10 min. Máquina de 16 núcleos sin GPU, compartida con
el trabajo diurno (400 % de CPU de día, 1400 % de noche).

## 4. Lo que sabemos con certeza y lo que sospechamos

### Medido, con cifras (sin interpretación)

1. **Webster es una vara fuerte.** Baja el TTI B 12,7 a 15,8 % respecto del plan fijo actual, 10/10 semillas, en los 5
   escenarios. Max-pressure queda a la par (−0,9 a +2,9 % vs Webster). El mejor plan fijo que encontró CMA-ES queda
   +0,4 a +9,2 % peor que Webster (salvo empate en ×0,8).
2. **Todo lo aprendido llega a Webster y se detiene ahí.** e2-head-long: 4 de 5 escenarios empatados dentro del error
   (+1,2 ± 1,8; +0,1 ± 1,8; −1,7 ± 2,0; 0,0 ± 1,5) y uno peor (+4,4 ± 1,6). Ninguno gana de forma clara. Mejor
   resultado de la red: −1,7 % (×0,8), con error de ±2,0.
3. **e3-a y e3-b no mejoraron lo que traían.** Medias de evaluación c0 ≈ −1 a −2,5 %, c1 ≈ +2 a +3 % vs Webster, igual o
   un poco peor que e2-head-long al arrancar (c1 +1,5 %). Pasar de K = 4 a K = 16 subió la fiabilidad del mérito de ~0,26 a 0,5–0,66
   sin cambio visible en TTI B.
4. **El ruido de evaluación es del tamaño de las diferencias que buscamos.** Desviación entre evaluaciones consecutivas
   de una misma corrida: 1,2–2,4 puntos (c0) y 0,7–2,4 (c1) por bloque. Ejemplos: e2-head-long gen 180 / 190 / 200 en
   c0 = +1,0 / −4,1 / −1,6 % con políticas casi idénticas; e3-b gen 80 / 90 = −5,0 / +3,1 %. El TTI B de una semilla
   tiene coeficiente de variación ≈ 4,6 % (plan fijo, 10 semillas).
5. **El mérito de un cambio de verde es mayormente ruido de semilla** (8–9 % de señal con una semilla). No es un
   problema de horizonte ni de zona medida (diagnóstico de 774 candidatos).
6. **ES desde «no hacer nada» no se mueve** (e2-b, e2-c); necesita un buen punto de partida (imitación).
7. **Entrenar solo la cabeza rindió más con menos cómputo** (e2-head a la gen 15 ≥ e2-d a la gen 60).
8. **Un Webster recalculado en cada pulso no mejora a Webster fijo:** con los flujos del pulso anterior baja la demora por viaje 3–6 % pero no mejora TTI ni viajes terminados (prueba del 09-dic, 5 semillas).

### Sospechas (sin prueba directa)

- **Demanda estática = poco que adaptar.** Con la misma demanda toda la hora, un plan fijo bien calculado ya es casi
  óptimo; la red solo gana con fluctuaciones aleatorias de las colas y con el mundo sorteado de cada episodio. Esto
  explica que adaptar «no sirva» y que el CMA-ES y Webster queden tan cerca. La demanda variable en el tiempo (subida a la
  punta, incidentes) nunca se probó.
- **El espacio de acciones puede limitar la ganancia.** Solo se mueven los verdes, ±5 s por pulso (en la práctica ≈ 1 s
  por pulso y por verde, tras la regularización), sin ciclo, desfase ni saltos de fase. La mayor parte de la ganancia
  típica del control adaptativo en la literatura viene de coordinar cruces y de variar el ciclo; aquí no se puede.
- **Ruido de tráfico estocástico.** El mismo cambio de verde da resultados muy distintos con otra semilla; eso limita
  cualquier entrenamiento que dependa de la diferencia entre dos corridas (ES con un número por episodio; el mérito local).
- **Evaluación con 5 semillas** no distingue −2 de +2 %. Cada «parece que mejora» de una evaluación suelta puede ser azar.
  El criterio más honesto es la validación de 10 semillas, con error estándar 1,2–2,0.
- **Webster aquí ve más que la red** (los flujos medidos por el calentamiento). La imitación se queda 4–5 % atrás por eso,
  y e2-head-long lo recupera solo por optimización. Si la red recibiera el flujo, podría superar a Webster; no se probó.
- **La mejora «real» vs Webster puede ser pequeña (≤ 3 %)**: con 10 semillas y error de 1,5 puntos, medirla exige muchas
  más semillas que las que usa el entrenamiento.
- **El mérito local podría tener sesgo** (mide 1 cuadra, 1 pulso, con los verdes sostenidos) además de ruido; el
  diagnóstico midió solo confiabilidad, no sesgo.

## 5. Supuestos que más condicionan el resultado

| Supuesto | Valor | Por qué puede limitar la mejora |
|---|---|---|
| **A2 + contrato de acción** | ±5 s por verde y pulso, enteros; sin ciclo, desfase ni fases como decisión | Techo duro: en 20 pulsos solo se mueve un verde hasta ±100 s, y en la práctica la red usa ≈ 1 s; mover el ciclo o el desfase queda fuera. Protege la suavidad para el conductor, pero recorta lo que se puede ganar sobre Webster (que sí elige el ciclo) |
| **A1** | Pulso de 180 s | Solo 20 decisiones por episodio: poco para aprender y para corregir; la prueba de pulsos (60–600 s) no distinguió valores (diferencia ≈ una desviación entre semillas). Un cambio entra al terminar el ciclo (A5): la reacción real es de 3–6 min |
| **A9 + demanda estática** | 15 min calentamiento con plan fijo + 60 min, demanda constante | Casi no hay dinámica que aprovechar; el calentamiento ya fija el estado de colas. Y con un solo episodio de 60 min el ruido entre semillas (4,6 %) tapa mejoras de 2–3 % |
| **A10** | TTI B abierto de toda la red | Un solo número ruidoso y global por episodio para 114 mil (23 mil) parámetros; pondera por viaje largo, así que premia lo que ayuda a los viajes largos y puede diluir mejoras locales. Es la métrica correcta pero la señal más escasa posible |
| **A11–A14 + A16** | Todo se sortea junto (demanda, origen-destino, conductores, motos, detenciones), currículo lineal | Cada generación o episodio cambia de mundo, y el ruido de ese mundo se suma al de la semilla. En c1 la red es 1–3 puntos peor que en c0 (en todos los runs); hace más difícil aprender y evaluar. Es deliberado (generalidad) pero cuesta señal |
| **A8** | La red ve geometría de filas, no flujos medidos | Es el diseño pedido (sin conteos crudos), pero Webster y el maestro de imitación sí usan flujos. La red parte 4–5 % por detrás por no verlos y no hay una vía fácil de compensarlo |
| **A6 + A21/A22** | Parte del plan fijo y se corrige alrededor; arranque por imitación de Webster | La política queda anclada a la vecindad de Webster (se ve en el KL a e2). Es lo que permitió que ES se moviera, pero también fija el techo en «Webster ± ruido» |
| **A24–A28** | Mérito local: anillo 1, K semillas, alternativa uniforme, solo cabeza, KL a e2 con peso 0,1 | Cada decisión de diseño se tomó para bajar el ruido, pero el ruido es 11:1; y el KL hacia e2-head-long mantiene la política cerca de donde ya estaba. Con r = 0,5–0,66 el gradiente tiene señal pero el resultado no se mueve; no queda claro si falta señal, más actualizaciones o si el techo está en otro lado |

## 6. Palancas posibles para redirigir

No es una decisión; es el menú con lo que la evidencia respalda. **Apoyo de la evidencia:** alto / medio / bajo.
«Costo» en cómputo y trabajo; «riesgo» de no dar resultado.

### (a) Objetivo y métrica

| Palanca | Beneficio esperado | Costo | Riesgo | Apoyo |
|---|---|---|---|---|
| Medir además en **demora total / viajes terminados / PTI** y exigir **mejora pareada en todas** (no solo TTI B) | Evita celebrar mejoras de una métrica que otra desmiente; ya se calculan | Casi nulo | Ninguno | Medio |
| **Multiobjetivo**: TTI B + desborde + suavidad (|Δverde|) | Premia estabilidad que importa en la calle (la red ya es suave) | Bajo | Puede diluir la señal de TTI | Bajo |
| **Robustez ante shocks de demanda** (peor caso o percentil bajo entre mundos) como objetivo | Es donde un control adaptativo debe distinguirse de un plan fijo | Medio (más episodios) | Más ruido de entrenamiento | Medio |
| Cambiar a una métrica con **menos ruido por semilla** (p. ej. demora local acumulada) | Más señal por episodio | Medio | El TTI B abierto se eligió justamente por no ser proporcional a ella | Bajo |

### (b) Escenarios y evaluación

| Palanca | Beneficio esperado | Costo | Riesgo | Apoyo |
|---|---|---|---|---|
| **Demanda que cambia en el tiempo** (subida a la punta, picos, caída), con perfiles distintos por mundo | Es donde el plan fijo y Webster pierden razón de ser; hoy nunca se probó | Medio (el simulador ya admite demanda por hora; hay que armar el escenario) | Si tampoco gana ahí, cambia el diagnóstico (es información útil) | **Alto** |
| **Incidentes** (calle cortada, carril bloqueado, un cruce con falla) | Adaptación imposible para un plan fijo | Medio-alto (el simulador no lo modela hoy) | Escenarios de cola larga y muy ruidosos | Medio |
| **Más semillas y pruebas pareadas** (30 semillas; diferencia por semilla; rechazar hipótesis sin ±2 EE) | Decidir con evidencia en vez de mirar evaluaciones sueltas que oscilan ±3 | Bajo-medio (cada semilla ≈ 30 s por control) | Ninguno | **Alto** |
| Webster **recalculado por mundo** en la evaluación | Elimina la sospecha de que Webster está «ajustado al escenario calibrado» y hace justa la comparación en c1, ×0,8, ×1,2 | Bajo | Webster sube y la red queda peor en esos escenarios | Medio |
| Dar a la red **el flujo medido** (contadores en la entrada) | Cierra la ventaja informativa de Webster; podría pasarlo | Bajo-medio (la observación admite columnas nuevas) | Contradice parte de A8 | Medio |

### (c) Variables de decisión

| Palanca | Beneficio esperado | Costo | Riesgo | Apoyo |
|---|---|---|---|---|
| **Ciclo común por zona** como decisión (además de los verdes) | Es el grado de libertad más usado por Webster y por los controles reales | Medio (cambia la acción y el contrato) | Menos suavidad; más variables | **Alto** |
| **Desfases / coordinación entre cruces** (onda verde en la avenida) | La ganancia clásica del control coordinado en corredores | Medio-alto | Interacción con el ciclo común | **Alto** |
| **Pasos mayores** (±10 s o proporcional) o decisión más frecuente (60–90 s) | Alcanzar el objetivo más rápido y reaccionar a cambios | Bajo | Pierde suavidad (restricción de Simón); 60 s ya resultó ruidoso en la prueba simple | Medio |
| **Saltar o alargar fases** (omitir una etapa sin demanda) | Recuperar tiempo perdido en cruces ociosos | Medio | Seguridad y percepción del conductor | Bajo |

### (d) Arquitectura y método de entrenamiento

| Palanca | Beneficio esperado | Costo | Riesgo | Apoyo |
|---|---|---|---|---|
| **Volver a ES sobre la cabeza con más cómputo y evaluación pareada** (lo que ya dio e2-head-long) | Seguro: mantiene el empate con Webster, ya existe | ~4,5 h por corrida de noche | Meseta ya vista: no promete superar | Medio |
| **Planificación con la predictora (MPC)**: elegir en cada pulso la combinación de verdes que minimiza el efecto predicho, sin entrenar una política | Evita el problema de señal ruidosa (usa la física, no el azar); la predictora ya existe (0,5 s por pulso, r = 0,65–0,74 para el efecto local) | Medio | La predictora explica solo una parte del efecto y puede ser explotada; efectos más allá de 3 pulsos | Medio |
| **Imitar a un optimizador** (maestro = mejor plan por mundo vía CMA-ES o por búsqueda con la predictora) y luego afinar con ES | Superar el maestro actual (Webster) que ya vimos que se alcanza con imitación | Alto (un solo plan óptimo tomó 2,3 h de reloj con 8 procesos) | CMA-ES por mundo no generaliza; el plan fijo óptimo quedó +6,8 % peor que Webster | Bajo |
| **Más semillas para el mérito local** (K ≥ 25, r ≈ 0,7) o ahorrar con «CRN» y pares más contrastados | Aumenta la fiabilidad a un nivel comparable | 2× el costo por actualización (≈ 10 min con 14 núcleos) | e3-b con r = 0,5–0,66 ya no se movió; no hay prueba de que 0,7 baste | Bajo |
| **Red más pequeña** (menos dimensiones, ancho 32, menos rondas) | Más señal por episodio (cociente población/dimensión) y entrenamiento más rápido | Bajo | Menos capacidad; peor generalidad | Bajo-medio |
| **Guided ES** (subespacio de gradiente de imitación/crítico), replay para residuales | Menos episodios por mejora | Medio | No medido | Bajo-medio |
| **Entrenar en subredes/corredores recortados** | Episodios 2–5× más baratos con pesos compartidos | Medio | Generalizar a la ciudad completa | Medio |

### (e) Cómputo

| Palanca | Beneficio esperado | Costo | Riesgo | Apoyo |
|---|---|---|---|---|
| Aprovechar todas las noches a 14 núcleos y fijar procesos = núcleos | ≈ 3× más generaciones por tiempo | Cero | Ocupa la máquina | Alto (ya en uso) |
| **Instancia en la nube** (64 vCPU, unos 0,6–1,2 USD/h) | ~4× más generaciones por hora; haría viable K ≥ 25 | Gasto: primero hay que decir qué cuenta paga (AWS de Poliedro) y pedir OK | Gasto sin certeza de resultado | Bajo hasta decidir la dirección |
| Episodios cortos (40 min) en las primeras generaciones | −33 % en esas generaciones | Bajo | No demostrado (Spearman 0,84 / 0,95); no activado | Bajo |
| Más ahorro en el simulador (SoA, saltar la opción central) | 5–20 % | Medio-alto | Poco retorno | Bajo |

### Lectura para decidir (sin decidir)

La evidencia de la semana apunta a que **el tope no está en el método de entrenamiento** (cuatro caminos distintos
—imitación, ES completa, ES de cabeza, mérito local— terminan en «Webster ± 2 %») **sino en el problema planteado**:
demanda estática (poco que adaptar), acciones limitadas (solo verdes, ±5 s) y una vara que ya recoge casi toda la
ganancia posible con esos grados de libertad. Las palancas con más respaldo son: (1) **escenarios donde un control
adaptativo debe ganar** (demanda que cambia, picos), (2) **ampliar la acción** (ciclo común y desfases) y (3)
**evaluar con más semillas y en pares** antes de volver a afirmar mejoras. Insistir en afinar el mérito local
(más K, otros horizontes) tiene la evidencia más débil: e3-b ya subió la fiabilidad sin mover el resultado.

---

## Anexo: validación de e3 (13-dic)

Semillas nuevas 3001–3010 (la red nunca las vio), 5 escenarios. Cifra = % de tiempo de viaje vs Webster
(negativo = mejor que Webster), ± error estándar, y entre paréntesis en cuántas de las 10 semillas le ganó.
Archivo: `results/validation-e3.json`.

| Escenario | max-pressure | CMA-ES | e2-head-long | e3-a | e3-b |
|---|---|---|---|---|---|
| c0 | −0,9 ± 2,6 (5/10) | +6,8 ± 1,1 (0/10) | +1,2 ± 1,8 (4/10) | +1,4 ± 1,7 (5/10) | +2,4 ± 1,5 (3/10) |
| c0,5 | +2,6 ± 1,7 (3/10) | +5,9 ± 1,4 (1/10) | +4,4 ± 1,6 (2/10) | +4,3 ± 1,9 (3/10) | +4,1 ± 1,7 (1/10) |
| c1 | +2,9 ± 1,9 (3/10) | +9,2 ± 1,7 (1/10) | +0,1 ± 1,8 (5/10) | +6,1 ± 1,4 (1/10) | +4,0 ± 1,6 (3/10) |
| ×0,8 | +1,9 ± 1,7 (4/10) | +0,4 ± 3,0 (5/10) | −1,7 ± 2,0 (6/10) | +2,1 ± 1,7 (5/10) | +3,4 ± 1,2 (2/10) |
| ×1,2 | +1,3 ± 1,3 (3/10) | +5,4 ± 1,2 (0/10) | 0,0 ± 1,5 (5/10) | +2,3 ± 1,4 (3/10) | +4,7 ± 1,2 (1/10) |

Lectura:
- Ningún controlador le gana a Webster de forma clara en ningún escenario. Webster y max-pressure (que
  reacciona a las colas sin aprender nada) empatan.
- e2-head-long es lo mejor aprendido: empata con Webster salvo en c0,5 (+4,4 %).
- e3-a y e3-b quedan peor que e2-head-long: el entrenamiento E3 empeoró la red de partida. La «ventaja» de
  −2 % en c0 durante el entrenamiento no aparece con semillas nuevas: era ruido de 5 semillas, o la red se
  ajustó a esas semillas.
- Criterio fijado antes (mejor que e2-head-long y > 2 errores estándar): **no se cumple. E3 se cierra.**
- Lección de evaluación: las pruebas con 5 semillas durante el entrenamiento engañan; hay que decidir solo con
  semillas nuevas y más de 10.
