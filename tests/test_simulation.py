"""Invariantes del simulador que el entrenamiento va a dar por ciertas."""
from src.simulation.cities.grid_city import build_grid_city
from src.simulation.config import SimulationConfig
from src.simulation.enums import TrafficLightState
from src.simulation.simulator import Simulator

DT = 0.1  # same as SimulationConfig.physics_dt


def _run(seconds: float, seed: int = 42) -> Simulator:
    city = build_grid_city(cols=3, rows=3, block_size=120)
    sim = Simulator(city, SimulationConfig(traffic_level=0.5), seed=seed)
    for _ in range(int(seconds / DT)):
        sim.tick(DT)
    return sim


def test_every_removed_vehicle_completed_its_trip():
    # Antes del fix de origen de ruta, ~50 % desaparecía con la ruta "rota".
    sim = _run(180)
    assert sim.total_despawned > 0
    assert sim.completed_trips == sim.total_despawned


def test_no_conflicting_greens():
    city = build_grid_city(cols=3, rows=3, block_size=120)
    sim = Simulator(city, SimulationConfig(traffic_level=0.5))
    go = (TrafficLightState.GREEN, TrafficLightState.YELLOW)
    for _ in range(int(120 / DT)):
        sim.tick(DT)
        for iid in city.intersections:
            open_dirs = {
                abs(light.orientation_deg % 180 - 90) < 45
                for light in city.lights_at_intersection(iid)
                if light.current_state in go
            }
            assert len(open_dirs) <= 1, f"verde en conflicto en {iid}"


def test_same_seed_same_result():
    a, b = _run(60, seed=7), _run(60, seed=7)
    assert (a.total_spawned, a.completed_trips) == (b.total_spawned, b.completed_trips)
    assert abs(a.avg_optimality - b.avg_optimality) < 1e-9
