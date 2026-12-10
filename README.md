# semaforos-ia

Herramienta IA para semáforos.

## Simulador

Microsimulación de tránsito urbano para entrenar y evaluar el control de
semáforos. Grilla de cuadras con pistas por sentido, pistas de viraje,
controladores por cruce (etapas, amarillo, todo rojo, flecha protegida),
conductores con el modelo ACC (IDM + CAH), cambios de pista MOBIL, caja del
cruce con conflictos y preferencia de paso, demanda por hora del día con
matriz origen-destino, y medidas de ingeniería de tránsito.

```bash
uv pip install --python .venv/bin/python pygame-ce pytest
.venv/bin/python run_simulation.py --traffic 1.0 --profile weekday --start-hour 7
.venv/bin/python run_simulation.py --lanes 2 --arrows       # 2 pistas + flecha izquierda
.venv/bin/python -m pytest -q -p no:asyncio tests
```

`--traffic 1.0` = hora punta al ~90 % de la capacidad de la grilla 4×4 de
una pista (~4.700 veh/h); sobre ~1.15 se satura.

### API para un optimizador

```python
from src.simulation.parallel import EnvSpec, VecSim, build_sim, run_many

sim = build_sim(EnvSpec(seed=1, external_control=True, config={"traffic_level": 1.0}))
ids = sim.signalised_ids               # cruces en orden fijo (por posición)
sim.request_stage(ids[0], 1)           # pedir etapa; respeta verde mínimo, amarillo y todo rojo
sim.step(5.0)                          # avanzar 5 s (pasos fijos de 0,1 s)
sim.observe(ids[0])                    # etapa, tiempo en ella; por acceso: cola, llegando, desborde
sim.metrics.window()                   # demora, detenciones, viajes, espera de entrada… desde la última llamada

# Muchas simulaciones a la vez, una por núcleo, en lock-step:
with VecSim([EnvSpec(seed=i, external_control=True) for i in range(14)]) as vec:
    out = vec.step(5.0, actions)       # actions[env][k] = etapa para ids[k] (o None)
```

Mismo `EnvSpec` ⇒ mismos números en cualquier proceso e intérprete (tests/test_parallel.py).

### Controles de referencia y entorno para el agente

`control.py` tiene los controles contra los que se mide el agente, que
deciden por *grupo* de semáforos (las dos calzadas de un bandejón corren
como uno):

| control | qué hace |
|---|---|
| `fixed` | plan propio de la red (OSM: 30 s por etapa) |
| `webster` | tiempo fijo con ciclo de Webster común a la red y repartos por flujo crítico de cada cruce, medido en una corrida de calibración |
| `actuated` | actuado por brecha: mantiene el verde mientras llegan vehículos al detector (30 m), corta tras 2 s sin uno o en el verde máximo (60 s) y salta etapas sin demanda |
| `max_pressure` | cada 5 s, verde a la etapa con mayor presión (en espera por pista menos los que ya ocupan la calle de salida); verde mínimo 15 s |

```bash
.venv/bin/python compare_controls.py                    # Aguirre / Ruta 5, EOD 7:30, 5 semillas
.venv/bin/python compare_controls.py --grid --warmup 300 --seconds 1800
.venv/bin/python compare_controls.py --engine rust      # mismo cálculo en el núcleo Rust
```

Deja `results/controls-<red>.json` (con `--engine rust`,
`results/controls-<red>-rust.json`) y una tabla (media ± desviación).

`EnvSpec(control="actuated"|"max_pressure", control_options={...})` corre
un control en cualquier simulación; `demand="eod"` usa la demanda real
EOD 2010 en una ciudad OSM.

Resultados en Aguirre / Ruta 5 (punta mañana EOD, 5 semillas): ningún
control de referencia supera con claridad al ciclo fijo y los adaptativos
casi duplican el desborde de colas; ver `results/` y docs/supuestos-modelo.md.

Rendimiento (Ryzen 7 5700G, tráfico 1.0, grilla 4×4): ~50× tiempo real por
proceso en CPython, ~100× en PyPy (`uv python install pypy@3.11`, y
`python="pypy"` en `VecSim`/`run_many` o `SEMAFOROS_PYTHON=pypy`). PyPy escala
mal con muchos procesos: con 8–15 ambos topan en ~400 s simulados por segundo.
Úsalo con pocos workers. numpy no ayuda: ~70 % del paso son decisiones con
ramas (semáforo, derecho de paso, pistas) que no se vectorizan.

Núcleo Rust (`core/`, docs/nucleo-rust.md): `EnvSpec(engine="rust")` corre
el mismo episodio en el paso compilado, ~200× tiempo real en Aguirre cargado,
con los mismos controles (`control.py`, que actúan desde Python cada
`period`) y la misma interfaz para `build_sim`, `run_many` y `VecSim`
(workers CPython). Compilar: `cd core && maturin develop --uv --release`.

Módulos: `simulator.py` (motor), `car_following.py` (ACC), `right_of_way.py`
(caja del cruce), `movements.py` (geometría de virajes), `demand.py`,
`metrics.py`, `parallel.py`, `models/` (calle, pista, vehículo, conductor,
controlador), `cities/grid_city.py`.

## Stack

- **Backend:** FastAPI (Python 3.11)
- **Base de datos:** PostgreSQL
- **ORM:** SQLAlchemy (async)
- **Infraestructura:** Docker + docker-compose

## Requisitos

- Python 3.11+
- Docker y docker-compose (opcional pero recomendado)

## Setup local

```bash
# Crear entorno virtual
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Instalar dependencias
pip install -r requirements-dev.txt

# Copiar variables de entorno
cp .env.example .env
# Editar .env con tus valores

# Levantar la base de datos
docker-compose up db -d

# Iniciar el servidor
uvicorn src.main:app --reload
```

## Con Docker

```bash
docker-compose up --build
```

La API estará disponible en: http://localhost:8000

Documentación interactiva: http://localhost:8000/docs

## Scripts útiles

```bash
# Linting
ruff check .

# Formateo
black .

# Tests
pytest
```
