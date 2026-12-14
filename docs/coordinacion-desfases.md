# Coordinación entre semáforos: ciclo común y desfases (A52)

Hasta ahora la red solo cambia el verde de cada etapa de cada cruce por separado (±15 s por
pulso de 180 s, A29/A50). No puede controlar la **coordinación** entre vecinos: el ciclo común
y los **desfases** (onda verde). Este documento describe cómo se agregó esa palanca, cómo se
aplica sin saltos, y **cuánto vale** en este simulador medida con referencias sin aprendizaje.

## Diseño

- **Grupos de coordinación** (`src/ai/coordination.py: build_structure`): componentes conexas
  de los semáforos unidos por un camino de ≤ 400 m por las calles (pasando por cruces sin
  semáforo, sin atravesar otro semáforo). Los miembros de un mismo grupo Webster
  (`SignalController.group`, p. ej. las dos calzadas de un bulevar) van como una unidad. Con
  400 m salen 3 grupos en centro-este (77 / 3 / 5 controladores) y 3 en Aguirre v2
  (4 / 53 / 3); con 600 m, un solo grupo (todo el sector).
- **Ciclo común C** por grupo, **desfase φ** por controlador: instante (módulo C, en el reloj de
  la simulación) en que parte su etapa 0.
- **Acciones por pulso** (`EnvParams.coordination`, apagado por defecto): ΔC por grupo y Δφ por
  controlador en {−10, −5, 0, +5, +10} s; C acotado a [40, 120] s (piso de A46 y lo que
  permiten verdes de 5–60 s).
- **Cabezas de la red** (`TrafficNet`, solo con `env.coordination=True`): una cabeza de
  desfase por nodo (entrada: embedding del nodo, promedio del grupo, sen/cos de 2πφ/C y C/120)
  y una de ciclo por grupo; 5 opciones cada una, con un sesgo aprendible hacia «0 s» como el de
  los verdes (A21). Van registradas **al final**: el vector de parámetros de una red sin ellas
  es un prefijo del de una con ellas (se puede arrancar de los pesos actuales completando con
  la inicialización). `trainable_mask("head")` las incluye.

## Cómo se aplica (transición)

1. **Ciclo.** Los verdes de cada miembro se reescalan proporcionalmente a `C − pérdida`
   (amarillo + todo rojo por etapa), respetando 5–60 s, y se envían con `Core.set_plan`: entran
   al terminar el ciclo en curso (A5). Un grupo que ninguna acción tocó no se reescala.
2. **Desfase.** El núcleo (`core/src/signal.rs`) guarda por controlador un objetivo
   `Sync {periodo, fase, lo, hi}`. Cada vez que parte la etapa 0 compara el inicio que
   *esperaría* para el ciclo siguiente con el objetivo más cercano `φ + k·C` y **alarga o acorta
   el verde de la etapa 0** por ese error, nunca más de **10 s por ciclo** y nunca fuera de
   [5, 60] s. Es un lazo cerrado: un cambio grande tarda varios ciclos, y una vez cerrado el
   desplazamiento es 0. Nunca se corta un verde en curso ni se tocan amarillo y todo rojo.
3. **Acción cero = plan base, exactamente.** No se instala nada en un controlador hasta que una
   acción toca su grupo; sin `set_sync` el núcleo se comporta como antes (campos nuevos con valor
   neutro). Verificado: con `coord_policy="zero"` el resultado es idéntico bit a bit al plan base
   (`tests/test_coordination.py`).

Cambio en el núcleo: solo la estructura de temporización del controlador (`Controller`:
`clock`, `sync`, `shift_now`, `last_start`) y dos métodos de `Core` (`set_sync`, `sync_state`);
nada de descarga de saturación. Requiere recompilar (`cd core && maturin develop --release`).

## Medida de la palanca (antes de entrenar)

`scripts/coordination_study.py`. Hora punta de la mañana (hora estática 7), 900 s de
calentamiento + 3600 s, planes Webster con ciclo común (`results/controls-*-c40.json`, A46). Todas
las variantes parten del mismo plan Webster y comparten semillas (comparación pareada).

- *independent*: Webster como lo corren las líneas base (sin lazo de desfase).
- *sync0*: φ = 0 en todos (todos parten la etapa 0 juntos). *random-k*: φ al azar (la dispersión
  de «cualquier» desfase).
- *wave-eje±*: regla de onda verde: la etapa más alineada con el eje parte cuando llega el pelotón
  liberado en el primer semáforo del grupo (tiempo de viaje = proyección / 35 km/h); 2 ejes
  (dominante de los enlaces y su perpendicular) × 2 sentidos.
- *optimised*: búsqueda (1+λ) sobre φ por unidad partiendo de la mejor regla, con semillas de
  optimización distintas de las de evaluación (11–12), medida luego en las semillas 1–5.

TTI B abierto (media de 5 semillas; cambio pareado respecto de *independent* en %, entre
paréntesis la desviación entre semillas del cambio pareado) y paradas totales:

| Variante | centro-este TTI B | Δ % | paradas Δ % | Aguirre v2 TTI B | Δ % | paradas Δ % |
|---|---|---|---|---|---|---|
| independent | 4,252 | — | — | 3,748 | — | — |
| sync0 | 4,066 | −4,2 (3,7) | −5,7 | 3,892 | +4,1 (6,5) | −0,7 |
| random-0 / 1 / 2 | 4,240 / 4,197 / 4,252 | −0,1 / −1,1 / +0,3 | −0,4 / −2,3 / −4,0 | 3,723 / 3,736 / 3,881 | −0,5 / −0,1 / +3,5 | −2,9 / −0,1 / −0,4 |
| wave eje0+ | 4,261 | +0,4 (5,3) | −0,6 | 3,919 | +4,7 (4,4) | +4,1 |
| wave eje0− | 4,269 | +0,6 (4,5) | −0,6 | 3,637 | −2,9 (5,2) | −3,0 |
| wave eje1+ | 4,217 | −0,6 (5,2) | −2,8 | 3,918 | +4,8 (8,1) | +0,9 |
| wave eje1− | 4,251 | +0,2 (4,8) | −3,5 | 3,892 | +4,1 (7,8) | +2,8 |
| optimised | 4,269 | +0,5 (4,4) | −0,5 | 3,826 | +2,2 (3,4) | −1,6 |

(La entrada «random» de Aguirre usa 3 sorteos; centro-este también. La optimización de centro-este
se hizo con presupuesto reducido: 4 generaciones de 4 candidatos sobre 2 semillas, tras cortar la
corrida inicial de 12 generaciones por el nuevo límite de CPU; la de Aguirre, 8 generaciones de 6.)

**Lectura.**
- Ningún desfase, regla ni optimización mejora de forma sostenida el TTI B de este simulador en
  hora punta. Los cambios pareados medios están dentro de ±5 %, del mismo tamaño que la
  desviación entre semillas del cambio (3–8 %): con 5 semillas el error estándar es ~2–3 %.
- Lo mejor observado (sync0 en centro-este, −4,2 %; wave eje0− en Aguirre, −2,9 %) **no se repite
  en el otro sector** (+4,1 % y −2,9 → +0,6 %): es ruido o una interacción con la geometría, no una
  palanca robusta.
- La optimización **no generaliza**: baja el objetivo en sus semillas (centro-este 4,08 → 4,04;
  Aguirre 3,74 → 3,68) y en las semillas de evaluación queda igual o peor que la línea base
  (+0,5 %, +2,2 %). Con la demanda estática y una hora punta cercana a la saturación, la
  sensibilidad a la semilla (tráfico caótico, colas que se derraman) es mayor que el efecto del
  desfase.
- Hipótesis, no medidas: con ciclo de 40 s y cuadras de 100–150 m el pelotón se disipa o choca
  con la cola del cruce siguiente antes de que la onda verde sirva; la hora es de saturación
  (TTI > 3,7), donde manda la capacidad y el derrame, no la progresión. A una demanda menor, o con
  ciclos más largos (la cabeza de ciclo sí puede subirlos), la palanca podría valer más; no se midió.
- Recomendación: **no esperar una mejora grande solo por desfases en hora punta**. La palanca
  queda disponible y probada (acción cero idéntica, desfase aplicado con error < 1,5 s), pero
  entrenar sus cabezas es una apuesta de bajo retorno esperado hasta medirla fuera de la
  saturación (hora valle, ciclos largos) y con más semillas.

## Estado de las cabezas

Listas para entrenar en cuanto se decida: `env.coordination=True` (por ejemplo
`train_es.py --set env.coordination=true`; los argumentos de `--set` ya aceptan campos de
`EnvParams`). Pendientes, no hechos: soporte del maestro de imitación para las cabezas de
coordinación (imitar Webster no tiene sentido para el desfase: habría que imitar la regla de onda
verde), y la ayuda de verdes mínimos peatonales de la otra línea de trabajo (A54), que sube
verdes en `Core.set_plan` y por tanto puede alargar el ciclo por encima de C.

Archivos: `src/ai/coordination.py`, `core/src/signal.rs` (`Sync`), `src/ai/model.py` (cabezas),
`src/ai/env.py` (`coord`, `coord_policy`), `scripts/coordination_study.py`,
`results/coordination-<sector>.json`, `tests/test_coordination.py`.
