# Plan de conteos vehiculares para calibrar el simulador

Fecha: 06-12-2026. Es la fase E de `docs/plan-demanda-real.md`.

## 1. Para qué

El simulador ya tiene demanda real de la encuesta EOD 2010. Tres números
siguen siendo supuestos, y solo se pueden fijar con conteos:

| Supuesto | Valor hoy | Qué conteo lo fija |
|---|---|---|
| Crecimiento de viajes en vehículo 2010 → 2026 | 1,5 | Todos: es el factor que mejor cuadra el total contado |
| Efecto del verano en la ciudad | 30 % del alza de la carretera (febrero ×1,29) | Los mismos cruces, contados un martes de febrero |
| Ocupación de los colectivos | 2,5 pasajeros | Conteo de colectivos por separado (columna `observaciones` o una columna extra) |

Además sirven para ver dónde el modelo se equivoca de reparto. Por ejemplo,
si carga de más la Ruta 5 y de menos Aguirre: hoy le asigna ~6.700 veh/h en la
punta, contando los dos sentidos, cerca de su capacidad.

## 2. Qué cruces contar (por prioridad)

La lista sale de la asignación del modelo (`junction_flows_survey_level` en
`data/demand/la-serena-aguirre-ruta5-cordon.json`): son los cruces con semáforo
de mayor flujo, con crecimiento 1,5. «Rec.» = dentro del recorte Ruta 5 /
Aguirre, que es el área de la prueba de concepto.

| # | Cruce | Rec. | Modelo 7 h | 13 h | 18 h | Por qué |
|---|---|---|---|---|---|---|
| 1 | Ruta 5 / Av. Francisco de Aguirre (los dos lados del bandejón) | sí | 2.967 | 2.384 | 3.454 | Cruce central del recorte |
| 2 | Ruta 5 / enlace sur del recorte (-29,9136; -71,2603) | sí | 4.340 | 1.670 | 2.001 | El de más flujo del recorte |
| 3 | Av. El Santo / Huanhualí | sí | 987 | 1.294 | 1.854 | Punta tarde fuerte |
| 4 | Av. Amunátegui / Av. El Santo | sí | 1.262 | 1.250 | 1.590 | Eje Amunátegui (gestionado por la UOCT) |
| 5 | Av. Amunátegui / Av. Balmaceda | sí | 1.185 | 1.130 | 1.395 | Centro |
| 6 | Juan de Dios Pení / Larraín Alcalde | sí | 920 | 1.533 | 1.258 | Centro, punta de mediodía |
| 7 | Av. Francisco de Aguirre / Manuel Antonio Matta | sí | 1.305 | 252 | 506 | Perfil muy de mañana: prueba la forma horaria |
| 8 | Ruta 5 / Gerónimo Méndez (Peñuelas) | no | 6.262 | 3.462 | 5.590 | El de más flujo de la conurbación |
| 9 | Ruta 5 / Av. Peñuelas Sur | no | 3.801 | 1.707 | 2.610 | Corredor Ruta 5 entre las dos ciudades |
| 10 | Ruta 5 / Santa Ester (Coquimbo) | no | 3.790 | 2.436 | 3.252 | Entrada a Coquimbo |
| 11 | Regimiento Arica / Miramar (Coquimbo) | no | 2.319 | 1.797 | 1.794 | Centro de Coquimbo |
| 12 | Av. Balmaceda / Av. Talca | no | 2.008 | 1.868 | 1.539 | Eje Balmaceda en Coquimbo |
| 13 | Larraín Alcalde / Av. Cuatro Esquinas | no | 1.578 | 1.287 | 1.100 | Cuatro Esquinas |
| 14 | Av. Colo Colo / Florencia Fontecilla | no | 1.576 | 735 | 984 | Oriente de La Serena (crecimiento posterior a 2010) |
| 15 | Av. Islón / Los Libertadores | no | 1.496 | 1.090 | 1.366 | Norte de La Serena |

Mínimo útil: los 7 del recorte (calibran la prueba de concepto). Con 8 a 15
se calibra la conurbación. Si hay que elegir, contar primero 1, 2, 8 y 9: son
el corredor de la Ruta 5, donde el modelo concentra más carga.

Complemento sin cruce: un conteo de sección en la **Ruta 5** (desde una
pasarela peatonal entre Peñuelas y La Serena), los dos sentidos. Es la vía
que más pesa y la más fácil de contar.

## 3. Cuándo

- Día laboral normal: **martes, miércoles o jueves** (la EOD usa ese día
  típico), fuera de vacaciones y sin feriado cerca.
- Tres franjas, que son las puntas de la encuesta:
  - **Punta mañana: 7:00–9:00.**
  - **Mediodía: 12:45–14:15.** La Serena tiene un pico de almuerzo casi igual a la punta.
  - **Punta tarde: 17:30–19:30.**
- **Un martes de febrero** en los mismos cruces (al menos 1, 2, 8 y 9): fija el
  factor de verano urbano.
- Diciembre es mes de transición, con compras de fin de año. Si el primer conteo
  es en diciembre, se registra igual (el factor de diciembre está en la serie de
  la concesión) y se usa `--month 12` al comparar.

## 4. Cómo contar

**Video y conteo posterior** (recomendado):
- Teléfono en trípode o en altura (2.º piso, pasarela), mirando el cruce
  completo. Una cámara por cruce, o una por calzada en los bandejones.
- 2 horas por franja. Se filman las tres franjas el mismo día.
- El conteo se hace después, mirando el video:
  - **A mano**, con una planilla de clics por movimiento. Para 15 cruces × 3 franjas son ~90 horas de video; una persona cuenta ~1 hora de video en 1,5 horas.
  - **Automático**, con detección y seguimiento de vehículos más el cruce de líneas virtuales (p. ej. YOLO + ByteTrack). Hay que validarlo a mano en 15 minutos por cruce.
- Se cuenta **cada movimiento por separado** (izquierda, recto, derecha,
  retorno) de cada aproximación, en intervalos de **15 minutos**, por tipo de
  vehículo: livianos (incluye colectivos), pesados, motos, buses.

**Bandejones:** cada calzada es un cruce propio en el modelo. Se registra con
`cruce_id` distinto y las coordenadas de su línea de detención (p. ej. `C01a` lado
poniente, `C01b` lado oriente).

**Alternativa: pedir los conteos a la UOCT** (de pago o por Transparencia; borradores
en `docs/datos-trafico-la-serena-coquimbo.md`). Si llegan, entran en la misma
planilla con `fuente = UOCT`.

## 5. Formato

Planilla `data/counts/plantilla-conteos.csv`, una fila por intervalo de 15
minutos, aproximación y movimiento:

| Columna | Contenido |
|---|---|
| `cruce_id`, `cruce_nombre` | Identificador propio (C01, C01a…) y nombre legible |
| `cruce_lat`, `cruce_lon` | Coordenadas de la línea de detención (5 decimales) |
| `fecha`, `dia_semana` | 2026-12-15, martes |
| `hora_inicio`, `duracion_min` | 07:00, 15 |
| `aproximacion` | Calle por la que llegan los vehículos, con el nombre de OSM (es como el modelo la reconoce) |
| `sentido_llegada` | N, S, E u O: desde dónde vienen |
| `movimiento` | izquierda, recto, derecha, retorno |
| `livianos`, `pesados`, `motos`, `buses` | Cantidad en el intervalo |
| `fuente`, `observaciones` | video, manual o UOCT; notas (lluvia, accidente, colectivos) |

## 6. Cómo se usan

```bash
.venv/bin/python -m src.simulation.calibration data/counts/conteos-2026-12.csv \
    --model data/demand/la-serena-aguirre-ruta5-cordon.json --month 12
```

1. Junta los intervalos en volúmenes por hora, aproximación y cruce, y los compara con el modelo.
2. Imprime el GEH de cada comparación. La meta es GEH < 5 en al menos el 85 %.
3. Imprime el **crecimiento que mejor ajusta**. Se adopta como `GROWTH_2010_2026` si los cruces cubren las tres franjas.
4. Si después de eso quedan cruces con GEH alto y siempre del mismo lado (por ejemplo, la Ruta 5 sobrecargada y Aguirre descargada), el siguiente paso es corregir la red (capacidad o velocidad de esos tramos) o ajustar la matriz por zona. Este segundo ajuste todavía no está programado.
5. Se guarda 1 de cada 4 cruces sin usarlo en el ajuste, para validar.

Hoy la comparación usa las horas de las 7, 13 y 18 h, que son las que guarda la
asignación. Contar 7:00–9:00, 12:45–14:15 y 17:30–19:30 cubre esas horas
enteras.

## 7. Costo y tiempo, a grandes rasgos

- Filmación: 1 día laboral por cada 4–5 cruces si hay 2 personas con 2–3 teléfonos.
- Los 7 cruces del recorte se filman en 2 días. Contarlos a mano lleva ~30 h de
  trabajo; con conteo automático, 1 día de configuración más la validación.
- Febrero: 1 día más (4 cruces).

Para la prueba de concepto ANID (31-12-2026), alcanza con los 7 cruces del
recorte en diciembre. El factor de verano queda como supuesto declarado hasta
febrero.
