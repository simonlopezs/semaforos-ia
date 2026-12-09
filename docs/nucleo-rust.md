# Núcleo del simulador en Rust

Objetivo: 50–100× tiempo real en Aguirre / Ruta 5 (hoy ~4× en CPython, ~9×
en PyPy con la red cargada), para que entrenar la red sea viable
(docs/supuestos-modelo.md, punto 15). Decidido el 09-12-2026: se compila
**todo el paso de simulación**; el simulador Python queda como referencia.

## Reparto

| | Python (se queda) | Rust (`core/`, módulo `semaforos_core`) |
|---|---|---|
| Red | importar OSM, armar la ciudad, geometría de movimientos y conflictos, etapas de semáforos | recibe todo ya calculado, en arreglos |
| Demanda | matriz EOD, puntos de entrada y salida, mezcla de vehículos | llegadas, elección de destino, entrada a la red |
| Población | distribuciones (config) | sortea vehículos y conductores |
| Paso | — | semáforos, decisión en el cruce, seguimiento, cambios de pista, motos, detenciones, traspaso entre calles, salidas |
| Rutas | — | A*/Dijkstra, elección de ruta por perfil |
| Métricas | agregados, reportes, TTI de episodio | acumuladores por paso (demora, detenciones, llegadas, colas, desborde, viajes) |
| Control | controles de referencia, red neuronal | `request_stage`, observaciones |

La frontera se cruza una vez por decisión (cada ~5 s), no por vehículo ni por
paso: `step(segundos)`, `observe()`, `request_stage()`, `window()`.

## Datos

Estructura de arreglos con índices enteros en vez de objetos con UUID:

- calles: largo, polilínea, pistas por sentido, permisos de viraje por pista,
  velocidad; nodos de inicio y fin;
- cruces: posición, distancia a la línea de detención, calles prioritarias;
- movimientos (cruce, calle de entrada, calle de salida): viraje, rumbos de
  entrada y salida, puntos de la cuerda; matriz de conflictos precalculada
  en Python con `movements_conflict`;
- controladores: etapas (qué movimientos otorgan), verdes, amarillo, todo
  rojo, modo;
- vehículos: un `Vec<Vehicle>` con reutilización de lugares; pistas como
  listas de índices ordenadas por posición.

## Determinismo

RNG propio (PCG/xoshiro) sembrado por la semilla del `EnvSpec`. No se busca
igualar número a número al simulador Python (otro RNG, otro orden de
operaciones), sino **las mismas medidas en distribución**.

## Validación contra Python

1. Flujo de saturación y tiempo perdido (`capacity.py`): mismos valores ±3 %.
2. Aguirre, escenario estático, 5 semillas: viajes, demora por viaje, TTI A y
   B, desborde y espera de entrada dentro de la dispersión entre semillas de
   Python.
3. Sin solapamientos ni conflictos en la caja fuera de lo que da Python.
4. Los tests de comportamiento (`tests/`) corren contra los dos motores.

## Etapas

1. Crate y puente: red, semáforos y vehículos que avanzan por una calle con
   seguimiento (sin cruces). Medir velocidad.
2. Cruces: decisión en la línea (semáforo, salida llena, preferencia),
   caja, traspaso, rutas fijas.
3. Cambios de pista, motos, detenciones, distracción, amarilla.
4. Demanda y elección de ruta; métricas y TTI.
5. Validación, `EnvSpec(engine="rust")`, workers y controles sobre Rust.
