# 07. Ahorro de cómputo del entrenamiento ES (sin hardware nuevo)

Medido el 10-dic-2026 en Aguirre, un proceso con `nice -n 19`, 1 hilo de torch, mientras corría e2-d
(la máquina estaba cargada: los tiempos absolutos son ~1,4x los de un núcleo libre). Episodio con
predictor activo (`horizon_pulses=2`, 20 pulsos de 180 s, red con theta aleatorio).

## 1. Perfil de un episodio (cProfile, 44 s con el perfilador, 40 s sin él)

| Componente | s | % |
|---|---|---|
| Simulador Rust (`Core.step`, 60 min controlados) | 13,3 | 33 |
| Mini física del look-ahead: corrida de la unión (13 verdes x 11 opciones = 17 666 dirs, 360 pasos) | 22,4 | 56 |
| Mini física de la corrida base (1 334 dirs) | 2,0 | 5 |
| Resto del predictor (`bind`, `green_timeline_fast`, `take`, residuales MLP) | ~2,5 | 6 |
| Red `TrafficNet` (forward), `ObsBuilder.observe`, `update_matrix`, copias | ~0,7 | 2 |

- El predictor completo (`ConsequenceProvider.tensor`) son 27 de 40 s (68 %). Es casi todo `PhysSim.run`: un bucle por
  paso de tiempo en numpy con ~40 operaciones pequeñas sobre vectores de 17k elementos (3,9 ms por paso).
- **Calentamiento: ya es un snapshot.** `env.warm_world` cachea el mundo caliente por (seed, c, setup) y cada episodio
  hace `RustSim.clone()` (0 s de calentamiento por episodio medido). El único coste es construirlo una vez por
  proceso y generación: 2,1 s x 14 procesos = ~29 s-núcleo de ~1 500 s-núcleo por generación (2 %).
- **Hilos de torch:** ya están a 1 (`_init_worker`, `evaluate`, `ConsequenceProvider`). Torch entero (red + 5 residuales)
  cuesta 0,45 s por episodio (1 %): `inference_mode`, `torch.compile`, float32, batching o bajar el ensemble 5 a 3
  no ahorran nada medible. Descartados.
- El servicio `semaforos-es` tiene `CPUQuota=400 %` con 14 procesos: 3,5 procesos por núcleo. No acelera nada tener
  más procesos que núcleos de cuota; solo multiplica memoria (8 GB pico) y construcciones del mundo caliente.

## 2. Ideas, ordenadas

| # | Idea | Ahorro | Riesgo para el resultado | Esfuerzo | Estado |
|---|---|---|---|---|---|
| 1 | Kernel numba de `PhysSim.run` (`src/simulation/mini_physics_nb.py`, `SEMAFOROS_NUMBA=1`) | medido: episodio 40 a 31-33 s (-20 %); predictor 27,5 a 17-20 s. Con la máquina libre se espera algo más | nulo: fitness, TTI A, viajes, spillback y opt_hist idénticos al bit en 2 semillas | hecho | implementado, opt-in |
| 2 | Saltar la opción central (delta 0) en la unión del look-ahead: es igual a la corrida base | estimado -9 % de la unión (~-5 % del episodio) | nulo si se copia el resultado base | medio (tocar `LookaheadUnion`) | pendiente |
| 3 | Fijar `processes` al cupo (4-5 con CPUQuota 400 %) | ~2 % (menos mundos calientes) y 3x menos RAM | nulo | trivial | recomendado en la próxima corrida |
| 4 | Predictor cada 2 pulsos (reusar consecuencias un pulso) o apagado en generaciones iniciales | -40 a -65 % del episodio (28 a 9,6 s apagado) | medio-alto: la red se entrena con consecuencias de otra calidad; el efecto en la política no se midió | bajo | pendiente, probar en una corrida corta |
| 5 | Eliminación temprana (successive halving por tramos de 20 min): descartar el 50 % peor tras 1/3 del episodio | estimado -30 % | medio: el TTI B abierto parcial no es monótono (atascos aparecen tarde); sesga contra políticas que sacrifican el inicio | alto | no recomendado aún |
| 6 | Episodios de 30 min controlados en las primeras generaciones del currículo | estimado -35 % de esas generaciones | medio: el backlog virtual necesita los 60 min para mostrarse | medio | pendiente |
| 7 | Evaluación cada 20 generaciones | ~1 % (10 episodios de red por evaluación vs 540 de entrenamiento; las líneas base están cacheadas) | nulo | trivial | no vale la pena |
| 8 | Población menor con sigma mayor | proporcional (54 a 36 = -33 %) | medio: más ruido del gradiente; ya hay muestreo antitético y semilla común (CRN) | trivial | solo con una corrida de comparación |
| 9 | Bajar `ensemble` 5 a 3, `inference_mode`, `torch.compile`, float32 | ~0 (torch es el 1 %) | n/a | n/a | descartado |

Más allá del Rust (33-42 % del episodio, ya no reducible sin cambiar el modelo físico), el siguiente cuello de botella
tras el numba es el propio kernel (0,5 s por pulso): vectorizar por regiones independientes o `prange` sobre los
13 verdes daría otro 2-4x si hubiera núcleos libres, pero en una unidad con cupo de 4 núcleos y 14 procesos ya
paralelizados no suma.

## 3. Recomendación

1. ~~Activar `SEMAFOROS_NUMBA=1`~~ Reemplazado por el kernel Rust (sección 4), que es el default desde el 10-dic-2026
   para procesos nuevos con el `semaforos_core` actualizado (`SEMAFOROS_MINIPHYS=numpy|numba` fuerza los otros).
   `numba` está en `requirements.txt` como opcional.
2. `--processes 4` o 5 con el cupo actual, más el punto 2 (opción central duplicada): otro ~5-7 %.
3. Si se necesita más: probar el punto 4 (predictor intermitente) en una corrida corta de 20 generaciones contra e2-d
   y comparar el TTI B abierto de evaluación; es el único cambio con un ahorro grande (más de la mitad) y es el que
   hay que medir en calidad antes de decidir.

## 4. Mini física en Rust (10-dic-2026, idea 1 llevada a Rust)

`core/src/mini_physics.rs` (`phys_run`, `green_timeline`), selector `SEMAFOROS_MINIPHYS=rust|numba|numpy`, detalle y
validación en docs/nucleo-rust.md (etapa 6). Mismas condiciones que la sección 1 (un proceso, `nice -n 19`, e2-d
corriendo; episodio con predictor, `horizon_pulses=2`, theta de e2-d, curriculum 0,5):

| Backend | Semilla 11 | Semilla 12 | Resultado |
|---|---|---|---|
| numpy | 47,9-52,7 s | 49,4-51,8 s | referencia |
| numba (`SEMAFOROS_MINIPHYS=numba`) | 34,5 s | 39,5 s | idéntico al bit |
| Rust, solo `phys_run` | 30,5 s | 31,1 s | idéntico al bit |
| Rust, `phys_run` + `green_timeline` | 28,6 s | 31,8 s | idéntico al bit |

(-40 % frente a numpy, -20 % frente a numba; fitness -11,457772 y -9,699758, histograma de opciones igual.)

Perfil de un episodio con Rust (cProfile, 30,5 s): `Core.step` 14,4 s (47 %), `phys_run` 12,0 s (39 %: unión 0,5-0,6 s por
pulso, base 0,06 s), `bind` 1,8 s, construcción del mundo caliente 2,2 s (una vez por proceso), torch + observaciones
~0,9 s, resto del predictor ~1,5 s. El kernel de la unión cuesta ~1,2 us por paso y copia (15 dirs, 21 movimientos,
~25 pasadas): está limitado por cómputo, no por memoria, una vez que cada copia se simula entera (el primer intento,
paso a paso sobre la unión de 17 666 dirs, tardaba 0,58 s por pulso por fallos de caché al leer verdes y llegadas
`[pasos, movimientos]`). Para bajarlo más haría falta cambiar el modelo (idea 2: saltar la opción central, ~-9 % de la
unión) o `SEMAFOROS_MINIPHYS_THREADS`>1, que con 14 procesos sobre 4 núcleos de cupo no suma.

