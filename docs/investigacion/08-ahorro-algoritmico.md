# 08. Ahorro algorítmico del entrenamiento ES y flags del simulador Rust

Medido el 10-dic-2026 en Aguirre, un proceso con `nice -n 19`, máquina cargada (load ~9 en 16 hilos): los tiempos
absolutos tienen ruido de ±15 %. Complementa 07 (perfil, numba, predictor intermitente) y 09 (panorama de técnicas).
Lo que hay en 07 y el porte a Rust de la mini física no se repite aquí.

## 1. Paso del simulador Rust (33 % del episodio)

Perfil con `py-spy --native` sobre 2 mundos de 75 min simulados (HEAD de `core/`, símbolos `line-tables`; `perf` no
puede usarse: `perf_event_paranoid=4`). Porcentaje de las muestras, atribuido a la función propia más cercana:

| Función (`sim.rs`) | % | Nota |
|---|---|---|
| `update_vehicle` (incl. `decide`, `must_yield`, `acc_acceleration`) | 53 | `decide` 17,5; `must_yield` 9,5; IDM/ACC 7,6 (`tanh` 2,3) |
| `tick` (orden de carriles, `retain`, `resolve_overlaps`, `despawn`) | 27 | el `sort_by` de todos los carriles en cada tick es 1,2 % |
| `change_lanes` + `try_lane_change` (MOBIL) | 14 | |
| `rearmost_on_entry` | 4,3 | se calcula por vehículo y paso aunque la calle destino no cambie |
| `find_route` | 3 | |
| indexado con chequeo de límites (`index`, `as_slice`) | ~10 repartido | `get_unchecked` en los bucles calientes |

El líder ya se busca por carril ordenado (no hay búsqueda espacial que mejorar). El `Vehicle` es un struct grande
(~400 B con `route: Vec`, 60 campos): AoS con mucho campo frío; pasar a SoA solo los campos de `update_vehicle`
(pos, speed, acc, length, lane_k) es el cambio con más ganancia potencial, pero es alto esfuerzo y toca `core/`.

**Flags de compilación** (`core/Cargo.toml` ya tiene `opt-level=3`, `lto="fat"`, `codegen-units=1`). Probé en un
`CARGO_TARGET_DIR` aparte, `-j 1`, sin instalar sobre la extensión; CPU de proceso, 3 repeticiones intercaladas x 2 mundos:

| Variante | s CPU por 75 min simulados | Métricas |
|---|---|---|
| base (HEAD) | 21,1 | referencia |
| `-C target-cpu=native` (Ryzen 5700G, AVX2) | 20,1 (-5 %) | idénticas al bit |
| `native` + `panic=abort` | 18,2 (-14 %) | idénticas al bit |

La dispersión entre repeticiones fue de ±3 s, así que solo `panic=abort` roza lo significativo. Advertencia:
`target-cpu=native` rompe la portabilidad del wheel (el Dockerfile/otra máquina); `panic=abort` convierte un panic de
Rust en un abort del proceso de Python (hoy sería una excepción `PanicException`). Recomendación: añadir
`panic = "abort"` solo si se acepta ese riesgo; el resto del flag no vale la pena. El camino con ganancia real es
reducir trabajo (rearmost cacheado por calle, `get_unchecked`), estimado 10-15 % del paso = 3-5 % del episodio.

## 2. Datos de los logs (e2-a..e2-d)

- `dim = 114 277` parámetros, población 54, 1 episodio por candidato, 14 procesos: 550-760 s por generación
  (300 generaciones = ~50-60 h). Cada generación usa una semilla distinta; dentro de una, semilla común (CRN ya activo).
- Relación población/dimensión: el coseno esperado del estimador ES con el gradiente verdadero es ~sqrt(pop/dim) =
  sqrt(54/114 277) = 0,02. El ES actual es casi una búsqueda aleatoria guiada; por eso e2-b/e2-c apenas se movieron
  en 20 generaciones (TTI B abierto de evaluación -12,1 a -11,8 contra Webster -10,4).
- Partes del vector: `rounds` 38 016, `memory` 24 960, `ctx` 18 688, `node_enc` 12 736, `critic` 8 321, `mov_enc` 5 312,
  `scorer` 4 929, `green_enc` 1 216, resto <100. El `critic` (7,3 %) no influye en las acciones: son dimensiones muertas.
- Reuso de evaluaciones pasadas (importance mixing): Adam mueve theta ~3,4 en norma por generación contra un radio de
  la nube sigma*sqrt(dim) = 17; el cambio es 68 sigmas en la dirección del paso, el peso de importancia de las muestras
  viejas es ~e^-2000. Inviable en esta dimensión (y además cada generación cambia la semilla del mundo).

## 3. Experimento de correlación parcial (nuevo)

`partial.py` (en el scratchpad, no se versiona): 12 y 24 candidatos `theta_imitación ± 0,05·eps`, semillas 11 y 12, c = 0,
predictor apagado (barato), TTI B acumulado (`tti(True)`) a cada pulso contra el TTI B abierto final (la métrica de ES):

| Minutos controlados | Spearman (semilla 11 / 12) | Coseno del gradiente de rangos parcial vs final |
|---|---|---|
| 21 (1/3) | 0,85 / 0,81 | 0,95 / 0,82 |
| 30 (1/2) | 0,93 / 0,90 | n/m |
| 42 (2/3) | 0,97 / 0,97 | 1,00 / 0,96 |

Descartar la mitad media de candidatos a los 21 min y completar solo los extremos da coseno 0,87 / 0,82 contra el
gradiente completo (un descarte aleatorio de la mitad da 0,82 / 0,70). Limitaciones: pocos candidatos, cerca de la
política de imitación (sigma pequeña, c = 0, sin predictor); con curriculum alto y atascos tardíos la correlación puede
bajar (hay que repetirlo con c = 0,5 y predictor encendido antes de confiar).

## 4. Ranking

| # | Idea | Ahorro estimado / medido | Riesgo para la calidad | Esfuerzo | Recomendación |
|---|---|---|---|---|---|
| 1 | Episodios de 40 min (en vez de 60) en generaciones iniciales | medido: Spearman 0,97, coseno 0,96-1,0; -33 % de esas generaciones | bajo si se vuelve a 60 min al final; el backlog tardío no se ve | bajo (`env.episode_s`, curriculum de largo) | medido con predictor y c = 0,5: Spearman 0,84 / 0,95 (5.3): no demostrado, no activado |
| 2 | ES solo sobre la cabeza decisora (+ sin `critic`): congelar encoder de la imitación | dim 114 k a ~5-24 k; coseno esperado x2-4,6; permite población 54 a ~24 (-55 %) | medio: pierde capacidad de adaptar el encoder; se compensa descongelando por etapas | medio (máscara en `ESTrainer`) | hacer en e2-e |
| 3 | Eliminación temprana tipo successive halving de la mitad media (rangos centrales pesan ~0) | estimado -25 a -30 %; medido: coseno 0,82-0,87 vs 0,70-0,82 de descarte aleatorio | medio: el coseno baja respecto a 40 min completos; mejor combinada con 1 | alto (evaluación por tramos con `clone`) | solo si 1 y 2 no bastan |
| 4 | Población menor + sigma mayor + 2-3 episodios por candidato con CRN | -33 % por 54 a 36; ruido del gradiente sube | medio | trivial | probar solo después de 2 (con dim chica sobra población) |
| 5 | CMA-ES con reinicios (IPOP) sobre la cabeza reducida | CMA usa covarianza: típicamente 3-10x menos evaluaciones que OpenAI-ES hasta dim ~1 000-5 000 | bajo-medio; no escala a 114 k (matriz dim x dim) | medio (ya existe `optimize_fixed_plan.py` con CMA) | explorar en paralelo si se reduce dim |

Descartados con cifra: sustituto con el predictor gris (el predictor es el 68 % del coste y predice consecuencias por
nodo, no TTI; cribar con él cuesta lo que evita); importance mixing (sección 2); `torch.compile`/ensemble menor (07).

### Próximo experimento por idea

1. Una corrida de 15 generaciones con `--set env.episode_s=2400` frente a e2-d (misma semilla, mismo init): comparar el
   TTI B abierto de evaluación a 60 min y el tiempo por generación.
2. Añadir a `ESTrainer` una máscara de parámetros entrenables (`scorer`, `option_emb`, `option_bias`, `ctx`; 23,7 k) y
   correr 20 generaciones con población 24 desde `imitation-webster/theta.npy`; comparar con e2-d a igual número de episodios.
3. Repetir `partial.py` con c = 0,5, predictor encendido y 24 candidatos x 3 semillas para ver si Spearman a 20 min sigue >0,8.
4. Barrido corto 36x1,5 sigma vs 54x1 con la dimensión reducida de 2, 10 generaciones cada uno.
5. Prototipar CMA-ES (`cma`, sep-CMA) sobre los 5 k de scorer+embeddings, presupuesto de 500 episodios, contra ES igual de grande.

## 5. Aplicado el 10-dic-2026

### 5.1 `panic = "abort"` en el perfil release (hecho)

`core/Cargo.toml` lleva `panic = "abort"`; no se usa `target-cpu=native`. Un panic de Rust ahora aborta el proceso de
Python (antes era `PanicException`). Verificación con theta fijo (copia de e2-d), c = 0,5, predictor encendido,
semillas 11 y 12: todas las métricas del episodio (fitness -11,998686 y -10,193564, histograma de opciones, viajes,
spillback) idénticas al bit contra el build anterior. `cargo test --release` y `pytest tests/test_rust_*.py` (47) pasan.
Tiempo de la unión del look-ahead (microbenchmark, mínimo de 14 corridas, 3 repeticiones, máquina con load ~20):
0,49 s a 0,46 s (-6 %); a nivel de episodio la dispersión (±15 %) tapa la diferencia.

### 5.2 AVX2 en `phys_run` (probado y revertido)

Se compiló `run_block` dos veces (base x86-64 y `#[target_feature(enable = "avx2")]` con detección en tiempo de
ejecución y conmutador de apagado) para que LLVM autovectorizara los bucles elementales. Resultado idéntico al bit
(mismo hash de los informes), pero sin ganancia: unión del look-ahead 0,457 s con AVX2 contra 0,463 s sin él (mínimo
de 14 corridas x 3). Los vectores son cortos (15 direcciones y 21 movimientos por bloque), el tiempo está en los
accesos indexados `mf[m]` (gather/scatter, que AVX2 no acelera) y en `exp`, no en la aritmética. Código `unsafe` sin
beneficio medible: se descartó y no está en el árbol.

### 5.3 Episodios cortos en las primeras generaciones: correlación repetida y NO activado

Repetido con las condiciones que faltaban: predictor encendido (`horizon_pulses = 2`), c = 0,5, theta de
`imitation-webster` más 20 candidatos `± 0,05·eps` (10 pares antitéticos; 21 con el centro), semillas 11 y 12, TTI B
abierto de episodios reales de `run_episode` con `episode_s` = 2400 (13 pulsos, 39 min) frente a 3600 (20 pulsos):

| Semilla | Spearman 40 min vs 60 min | TTI B abierto del centro (40 / 60 min) |
|---|---|---|
| 11 | 0,84 | 10,34 / 11,85 |
| 12 | 0,95 | 9,06 / 10,50 |

Un primer intento con una réplica del bucle de episodio dio 0,75 y 0,85 con 30 candidatos, pero esa réplica no
reproducía `run_episode` (TTI 16,6 contra 10,5 en el mismo theta) y se descartó; vale la medición exacta de la tabla.
Criterio (Spearman >= 0,9 en ambas semillas): **no se cumple** (0,84 en la semilla 11), así que no se agregó
`--short-episode-min`; sigue sin activarse y el código de prueba no está en el árbol. Con 20 candidatos el error de
muestreo del Spearman es de ~0,05-0,1, por lo que la conclusión es «no demostrado», no «malo»; el ahorro potencial
(-33 % de las generaciones iniciales) queda para repetir con más candidatos o semillas si se necesita.

## Referencias

Salimans et al. 2017, *Evolution Strategies as a Scalable Alternative to RL* (OpenAI-ES, rangos centrados, muestreo
antitético); Hansen & Ostermeier 2001 y Auger & Hansen 2005 (CMA-ES con reinicios IPOP); Jamieson & Talwalkar 2016
(successive halving), Li et al. 2017 (Hyperband); Jin 2011 y Toal & Arnold 2020 (ES asistidas por sustitutos);
Maheswaranathan et al. 2019 (Guided ES); Wierstra et al. 2014 (NES); Sehnke et al. 2010 (PGPE, mismas semillas).
