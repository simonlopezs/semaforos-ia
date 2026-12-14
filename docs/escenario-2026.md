# Escenario 2026: demanda por crecimiento del parque y realismo de semáforos completo (14-12-2026)

Decisiones del dueño (14-12-2026): (1) llevar la demanda de la EOD 2010 a 2026 con el crecimiento del parque de vehículos;
(2) encender todas las banderas de realismo de semáforos (`abc`, con el conflicto peatonal sin calibrar); (3) rediagnosticar
centro-este (principal) y Aguirre v2 (secundario); (4) volver a medir la coordinación y hacer que respete los verdes mínimos.
Supuestos nuevos: A57–A59 (`docs/supuestos-modelo.md`). Todo queda detrás de variables de entorno o de nombres de escenario:
**sin ellas el comportamiento es el de siempre** (crecimiento 1,5, banderas apagadas); la corrida `e4-ce` en curso no se toca.

## 0. Resumen

1. **Factor de crecimiento: ×2,16** (parque motorizado de La Serena + Coquimbo, INE: 78.084 en 2010 → 168.923 en 2025) si los
   viajes crecen 1:1 con el parque (elasticidad 1,0, cota alta). Con elasticidad 0,75 sale ×1,78 y con 0,5 sale ×1,47, que es
   casi el 1,5 que el modelo ya usaba: **el 1,5 anterior equivalía a suponer que los viajes crecen la raíz cuadrada del parque**.
   Escenarios: `demanda-2026` (×2,16), `demanda-2026-e075` (×1,78), `demanda-2026-e05` (×1,47).
2. **A ×2,16 el recorte centro-este se desborda en la entrada, no en los semáforos**: solo termina el 54 % de los viajes pedidos
   (66 % antes), la espera de entrada pasa de 21 % a **41 %** de la demora y la ganancia que una sola capa de semáforos podría
   dar cae (mejor plan fijo −4,8 % contra Webster, antes −9,8 %; max-pressure +8,5 %, antes +5,8 %). El x p90 sube de 0,41 a
   **0,55** (M7 pide 0,6, casi llega), pero M1 (espera de entrada ≤ 25 %) deja de pasar.
3. **Coordinación (centro-este, 5 semillas): no paga** en ninguna variante (|Δ| ≤ 1 %, dentro del ruido de ±1 %).
4. **La red `e4-ce` (entrenada con la demanda y el modelo viejos) queda +6,5 ± 1,1 % peor que Webster** en el escenario nuevo
   (0 de 3 semillas): solo referencia, como se pidió.
5. Recomendación para la próxima corrida: ver sección 6.

## 1. Datos: crecimiento del parque (INE)

Fuente pública: INE, «Parque de vehículos en circulación» (permisos de circulación, Encuesta anual de vehículos en circulación),
cuadros por región, provincia y comuna. Descargados de `ine.cl` el 14-12-2026, sin API de pago ni datos personales:

- 2010: https://www.ine.cl/docs/default-source/parque-de-vehiculos/cuadros-estadisticos/resultados/2010.xlsx (cuadro 2, por comuna)
- 2024: https://www.ine.cl/docs/default-source/parque-de-vehiculos/cuadros-estadisticos/resultados/2024.xlsx (cuadro 3)
- 2025: https://www.ine.cl/docs/default-source/parque-de-vehiculos/cuadros-estadisticos/resultados/2025.xlsx (cuadro 3; es el último año publicado)
- Series intermedias: la misma ruta con `2012.xlsx`, `2014.xlsx`, `2020.xlsx`, `2022.xlsx`. Nota de prensa 2024:
  https://www.ine.gob.cl/sala-de-prensa/prensa/general/noticia/2025/08/14/permisos-de-circulaci%C3%B3n-crecieron-un-2-9-en-2024

Vehículos **motorizados** (excluye remolques y semirremolques, que no generan viajes):

| | 2010 | 2012 | 2014 | 2020 | 2022 | 2024 | 2025 | 2025 / 2010 |
|---|---|---|---|---|---|---|---|---|
| La Serena | 47.887 | 61.175 | 69.857 | 76.136 | 85.417 | 94.892 | 99.723 | **2,08** |
| Coquimbo | 30.197 | 37.848 | 46.598 | 58.845 | 64.211 | 67.383 | 69.200 | **2,29** |
| **La Serena + Coquimbo** | **78.084** | 99.023 | 116.455 | 134.981 | 149.628 | 162.275 | **168.923** | **2,163** |
| Región de Coquimbo | 126.118 | 158.381 | 187.893 | 233.656 | 264.031 | 286.933 | 292.291 | 2,32 |
| Chile | 3.299.446 | | | | | 6.592.807 | | 2,00 (a 2024) |

Se usa la suma de las dos comunas porque la red del modelo es el Gran La Serena–Coquimbo. Aviso: la serie crece +26 % entre 2010
y 2012 (contra ~+10 % anual después); parte podría ser método de conteo, así que ×2,16 es más bien una cota alta del parque.

**Elasticidad viajes/parque.** Los viajes en vehículo no crecen 1:1 con el parque (más autos por hogar, menos viajes por auto,
congestión que los frena). Hay tres variantes (`eod_demand.DEMAND_SCENARIOS`):

| Escenario | Elasticidad | Factor 2010 → 2026 | Comentario |
|---|---|---|---|
| `demanda-2026` | 1,0 | **×2,163** | cota alta (el dueño la pidió como referencia) |
| `demanda-2026-e075` | 0,75 | ×1,784 | variante intermedia |
| `demanda-2026-e05` | 0,5 | ×1,471 | reproduce el 1,5 anterior (parque nacional 2008→2024 ×2,23, elevado a 0,5 = 1,49) |
| (sin variable) | — | ×1,5 | comportamiento de siempre |

**Entradas de la Ruta 5.** El factor **no** se aplica: esas entradas se escalan después al TMDA (A39: 12.149 veh/día, Vialidad
2018, K 0,10, D 0,60) y por tanto no dependen del factor urbano (solo crece la demanda urbana de la EOD, `eod_demand`: el tráfico
interurbano siempre fue ×factor de mes y nada de crecimiento, A41). El TMDA es de 2018; el parque regional creció ×1,25 entre
2018 y 2025, así que esas dos entradas (1.215 veh/h de ~16.000 veh/h de pedido en la hora punta) son probablemente un piso.
No se subieron: queda como sensibilidad abierta (A57).

## 2. Implementación (todo apagado por defecto)

- `SEMAFOROS_DEMAND=<nombre|número>` fija el crecimiento por defecto de `apply_eod_demand` (`growth=None` → variable → 1,5).
  `src/ai/env.py::base_spec` y `compare_controls.py` lo ponen explícito en `demand_options` (así la caché de corridas distingue
  las demandas). Mismo patrón que `SEMAFOROS_SIGNAL_REALISM`: los procesos hijos lo heredan.
- Escenario completo de esta fase = `SEMAFOROS_DEMAND=demanda-2026 SEMAFOROS_SIGNAL_REALISM=abc`.
- **Webster y el conflicto peatonal (A58)**: antes `ped_conflict` no entraba en Webster. Ahora, con `ped_conflict` y
  `webster_sat`, la saturación de Webster y de la x del diagnóstico es `1.646 × (1 − 0,55 × 0,25) = 1.420` veh/h/pista (0,55 =
  pérdida medida de capacidad por unidad de proporción de virajes con 300 peatones/h; 0,25 = proporción de virajes supuesta, no
  medida). Sube Y y el ciclo.
- **Coordinación y verdes mínimos (A59)**: `Coordination` calcula un piso por etapa (máximo entre el verde mínimo y el piso
  peatonal del controlador); el ciclo común mínimo del grupo es `pérdida + Σ pisos` del miembro más exigente; `fit_greens`
  acepta un piso por etapa; el lazo de desfase no baja el verde de la etapa 0 de su piso. Así `Core.set_plan` ya no estira el ciclo
  por encima de C. Pruebas: `tests/test_coordination.py` (pisos por etapa, límites del grupo con `ped_min_green`).
- Pruebas nuevas: `test_demand_scenarios_by_fleet_growth` (`tests/test_eod_demand.py`) y `test_webster_discounts_the_pedestrian_conflict`.

## 3. Centro-este (85 semáforos), c0, hora 7

Procedimiento = `scripts/screen_realism.sh` (Webster recalculado con la variante, 5 semillas; descomposición, sensibilidad y
M1–M8 con 3 semillas 3001–3003; max-pressure 3 semillas; ruido entre planes ±4 %). Resultados en `results/realism/d2026-abc/`
(×2,16), `results/realism/d2026e075-abc/` (×1,78). «Antes» = columnas de `docs/capacidad-semaforos.md` (demanda ×1,5).

| | ×1,5 apagado | ×1,5 `abc` | ×1,78 `abc` (e075) | **×2,16 `abc`** |
|---|---|---|---|---|
| Ciclo común de Webster | 41 s | 62 s | 68 s | **68 s** |
| Webster por grupo p50 / p90 / máx | 28 / 34 / 42 | 48 / 57 / 66 | 50 / 60 / 71 | **50 / 61 / 74** |
| Y medio | 0,18 | 0,17 | 0,22 | **0,23** |
| x p50 / p90 / máx (M7) | 0,20 / 0,41 / 0,73 | 0,19 / 0,41 / 0,64 | 0,24 / 0,49 / 0,82 | **0,26 / 0,55 / 1,01** |
| TTI B abierto de Webster | 4,23 | 4,82 | 5,91 | **7,20** |
| Viajes terminados / pedidos | — | 66 % | 62 % | **54 %** |
| Demora: entrada / semáforos / sin semáforo | 15 / 36 / 29 % | 21 / 32 / 28 % | 33 / 27 / 24 % | **41 / 22 / 22 %** |
| Plan fijo de la red | −8,5 % | +2,9 % | +8,2 % | +11,2 % |
| C60 / C90 / C120 | −13,7 / −6,0 / −7,5 | +2,1 / −6,8 / −9,8 | +3,4 / −2,9 / −2,3 | **+6,7 / −4,8 / −1,7** |
| max-pressure | +10,8 ± 3,0 % | +5,8 ± 2,1 % | +12,0 ± 1,9 % (0/3) | **+8,5 ± 1,1 % (0/3)** |
| M1 / M2 / M3 | 15 / 47 / 55 % | 21 / 39 / 49 % | 33 / 33 / 49 % | **41 / 27 / 47 %** |
| M5 (mejor plan) | 13,9 % (C60) | 9,8 % (C120) | 3,0 % (C90) | **4,8 % (C90)** |
| M6 (verdes iguales) | — | +11 % | +14 % | +15 % |
| M8 | 7/10 | 5/10 | 5/10 | **6/10** |
| Pasa | M1 M2 M5 M8 | M1 M5 M8 | M8 | **M8** |

(Webster por grupo: el ciclo que pediría cada grupo por sí solo con los pisos peatonales. «Antes» `abc` de `capacidad-semaforos.md`
no tenía el descuento por viraje peatonal de A58: parte del salto de ciclo 62 → 68 s es ese descuento y parte es la demanda.)

### Sensibilidad en punta-sube

Demanda que sigue el reloj (ventana 7:00–8:00, calentamiento desde 6:45), mismo plan Webster de la hora 7, ×2,16 `abc`
(`results/realism/d2026-abc-ps/`; el c0 repetido coincide bit a bit con el de arriba):

| punta-sube | Webster |
|---|---|
| TTI B abierto | 5,39 (c0: 7,20) |
| Demora: entrada / semáforos / sin semáforo | 29 / 29 / 25 % |
| Plan fijo / C60 / C90 / C120 | +6,5 / +5,3 / −2,3 / +1,0 % |
| max-pressure | +12,6 ± 1,3 % (0/3) |
| M1 / M2 / M3 | 29 / 35 / 50 % |
| M5 (mejor plan) | 2,3 % (C90) |
| M8 | 5/10 |

Con la demanda subiendo en vez de estática la carga es menor (TTI 5,4) y el margen todavía más chico (mejor plan fijo 2,3 %,
max-pressure +12,6 %): el espacio para un controlador no aparece en la subida de la punta.

## 4. Aguirre v2 (60 semáforos), c0, hora 7

| | ×1,5 apagado | ×1,5 `abc` | **×2,16 `abc`** |
|---|---|---|---|
| Ciclo común de Webster | 40 s | 58 s | **72 s** |
| Webster por grupo p50 / p90 / máx | 27 / 32 / 40 | 50 / 59 / 63 | **51 / 62 / 80** |
| Y medio | 0,15 | 0,15 | **0,22** |
| x p50 / p90 / máx | 0,17 / 0,40 / 0,69 | 0,15 / 0,37 / 0,56 | **0,24 / 0,51 / 0,83** |
| TTI B abierto de Webster | 3,85 | 5,07 | **6,62** |
| Demora: entrada / semáforos / sin semáforo | 18 / 27 / 32 % | 21 / 29 / 26 % | **33 / 26 / 24 %** |
| Plan fijo de la red | +8,1 % | +8,1 % | +7,4 % |
| C60 / C90 / C120 | −2,6 / +3,7 / +7,5 | +4,6 / −3,5 / −13,7 | **+5,1 / +3,5 / −0,5** |
| max-pressure | +22,0 ± 1,5 % | +3,1 ± 4,4 % | **+15,4 ± 1,5 % (0/3)** |
| M1 / M2 / M3 | 18 / 34 / 42 % | 21 / 39 / 50 % | **33 / 34 / 51 %** |
| M5 (mejor plan) | 3,5 % (C40) | 13,8 % (C120) | **0,5 % (C120)** |
| M8 | 4/10 | 4/10 | 4/10 |
| Pasa | M1 | M1 M5 | **ninguno** |

## 5. Coordinación (centro-este, ×2,16 `abc`, 5 semillas)

`scripts/coordination_study.py` con el plan Webster corregido (ciclo común 68 s, pisos peatonales), hora 7, 900 s + 3600 s,
semillas 1–5 pareadas. La optimización (1+λ, 5 generaciones de 5 candidatos, semillas de optimización 11–12) arrancó de la
mejor regla en esas semillas (`wave-axis1−`). Resultados: `results/coordination-d2026-la-serena-centro-este.json`.

| Variante | TTI B | Δ % pareado (sd; ee) | paradas Δ % | derrame Δ % |
|---|---|---|---|---|
| independent (Webster corregido) | 7,155 | — | — | — |
| sync0 | 7,094 | −0,8 (1,8; 0,8) | +0,7 | +4,1 |
| random-0 / random-1 | 7,368 / 7,071 | +3,0 / −1,2 (1,6 / 1,5) | +6,5 / +3,5 | +11,0 / +1,2 |
| wave eje0+ / eje0− | 7,197 / 7,088 | +0,6 / −0,9 (0,9 / 1,0) | +1,7 / +1,4 | +1,3 / −3,3 |
| wave eje1+ / eje1− | 7,113 / 7,166 | −0,6 / +0,2 (1,1 / 1,7) | +0,7 / +2,2 | −7,5 / −3,5 |
| optimizado | 7,085 | −1,0 (3,1; 1,4) | +2,7 | −2,9 |

Misma medición con la demanda intermedia (`demanda-2026-e075`, ×1,78; plan Webster de esa demanda, sin optimización larga:
la regla se elige en las semillas 11–12 y el «optimizado» es esa regla; `results/coordination-d2026e075-la-serena-centro-este.json`):

| Variante | TTI B | Δ % pareado (sd; ee) | paradas Δ % |
|---|---|---|---|
| independent | 5,925 | — | — |
| sync0 | 5,919 | −0,1 (1,0; 0,5) | −0,8 |
| wave eje0+ / eje0− | 5,981 / 5,853 | +1,0 / −1,2 (2,9 / 2,7) | −1,0 / +1,1 |
| wave eje1+ / eje1− | 5,966 / 5,886 | +0,7 / −0,6 (3,9 / 5,5) | −2,6 / −1,6 |
| regla elegida (eje1−, sin búsqueda) | 5,860 | −1,1 (3,8; 1,7) | +0,3 |

**Lectura.** Como en la medición anterior (`coordinacion-desfases.md`), ninguna regla ni la optimización mejora de forma sostenida:
los cambios están en ±1 % con error estándar de 0,4–1,4 %. La búsqueda baja el objetivo en sus semillas (7,03 → 6,88, −2,1 %) y
**no generaliza** a las semillas de evaluación (−1,0 ± 1,4 %). Con el ciclo largo (68 s, antes 40 s) y los pisos peatonales la
coordinación sigue sin pagar: la hora está limitada por la entrada y por las cuadras cortas, no por la progresión.

## 6. Red `e4-ce` como referencia (entrenada con la demanda y el modelo viejos)

Copia de `runs/e4-ce/theta.npy` del 14-12-2026 (huella `f50847c385`, generación ~200), evaluada con `validate_policy.py` en el escenario
nuevo (c0, hora 7, semillas 3001–3003): TTI 7,666 contra 7,198 de Webster: **+6,5 ± 1,1 %** (gana 0 de 3), termina 51 % de los
viajes (Webster 54 %). Antes, con el modelo viejo, ganaba ~10 % a un Webster débil (`capacidad-semaforos.md`). Esperable: no vio
ni los verdes mínimos peatonales ni el conflicto ni esta carga. No dice nada de lo que lograría una red entrenada aquí.

## 7. Lectura sin tecnicismos

- **¿La IA tiene ahora más espacio?** No más; **menos** en este recorte. Al subir la demanda a lo que el parque sugiere, lo que
  se satura primero son las **entradas del recorte** (41 % de la demora es espera para entrar) y los cruces sin semáforo, no los
  semáforos. El mejor plan fijo de ciclo largo le gana a Webster solo por 3–5 % (antes 10 %), max-pressure queda 8–12 % peor y el
  tope de lo que puede ganar un controlador de verdes se estrecha. Lo que sí mejora el realismo: x p90 0,55 (el filtro M7 pide 0,6) y ciclos de 68–72 s, que es lo que se ve en la calle.
- **¿La coordinación vale la pena?** Todavía no: ±1 %, ruido. No entrenar sus cabezas todavía.
- **¿Es creíble el ×2,16?** Es una cota: un parque que se duplicó no duplica los viajes, y la tabla de ×1,78 ya muestra un sector
  que pierde casi la mitad de los viajes pedidos. Hay que decidir con conteos reales de la hora punta de 2025–2026 (ver abajo).

### Recomendación para el próximo entrenamiento

1. Entrenar con `SEMAFOROS_SIGNAL_REALISM=abc` y **`demanda-2026-e075`** (×1,78) como demanda central, y evaluar también con ×2,16:
   la cota alta desborda el recorte y no distingue controladores.
2. La referencia honesta es **el mejor plan fijo** (C90–C120) además de Webster corregido, no solo Webster: la ventaja de la red
   será de pocos puntos.
3. Antes de gastar cómputo en un entrenamiento largo: el cuello es la **entrada** (M1 33–41 %). Revisar el modelo de entradas
   (capacidad A49, abortos A1) o ampliar el recorte con tramos de amortiguación; si no, la métrica `tti_b_open` premia lo que pasa
   fuera de los semáforos.
4. Sin coordinación (`env.coordination` apagado) hasta que algún escenario muestre > 3 % pareado.
5. Pendiente de datos: conteos de peatones (300 peatones/h sin calibrar) y de vehículos en la hora punta para fijar la elasticidad.

## 8. Qué no se hizo / límites

- `punta-tarde` no se corrió (CPU: 1 proceso, ~15 min por escenario y sector). Aguirre v2 solo c0 (sin `punta-sube`). `punta-sube` solo en centro-este y con el plan Webster de la hora 7.
- Semillas: 3 en descomposición, sensibilidad y max-pressure (±4 % entre planes); 5 en Webster y en coordinación.
- El «antes» del conflicto peatonal en Webster (A58) no se separó de la demanda: no se corrió `abc` ×1,5 con el Webster nuevo.
- El 0,25 de proporción de virajes (A58) es una suposición; la elasticidad (A57) también.
- Coordinación solo en centro-este y hora 7; la optimización con presupuesto chico (5 × 5 candidatos × 2 semillas).

Archivos: `src/simulation/eod_demand.py` (`DEMAND_SCENARIOS`, `demand_growth_from_env`), `src/simulation/signal_realism.py`
(`webster_params`), `src/ai/coordination.py` (pisos), `results/realism/d2026*-abc*/`, `results/coordination-d2026*.json`.
