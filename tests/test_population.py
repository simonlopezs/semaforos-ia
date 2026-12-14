"""Vehicle subclasses, driver types, distraction, kerb stops and motorcycle filtering."""
import random
from collections import Counter

from src.simulation.config import SimulationConfig
from src.simulation.enums import VehicleType
from src.simulation.parallel import EnvSpec, build_sim
from src.simulation.population import LIMITS, sample_driver, sample_vehicle

AGUIRRE = dict(city="data/cities/la-serena-aguirre-ruta5-v1.json", demand="eod", start_hour=7.5,
               randomize_signals=False)


def test_subclasses_and_lengths_follow_the_config():
    cfg = SimulationConfig()
    rng = random.Random(1)
    cars = [sample_vehicle(rng, VehicleType.CAR, cfg) for _ in range(3000)]
    shares = Counter(v.subclass for v in cars)
    assert set(shares) == {"citycar", "sedan", "suv_pickup"}
    assert abs(shares["citycar"] / 3000 - 0.30) < 0.04
    citycars = [v.length for v in cars if v.subclass == "citycar"]
    assert 3.5 < sum(citycars) / len(citycars) < 3.9
    trucks = [sample_vehicle(rng, VehicleType.TRUCK, cfg) for _ in range(500)]
    assert max(v.length for v in trucks) > 15.0 and min(v.length for v in trucks) < 12.0


def test_driver_types_keep_their_parameters_apart():
    cfg = SimulationConfig()
    rng = random.Random(2)
    drivers = [sample_driver(rng, cfg.driver_types) for _ in range(3000)]
    by = {t: [d for d in drivers if d.driver_type == t] for t in cfg.driver_types}
    mean = lambda ds, p: sum(getattr(d, p) for d in ds) / len(ds)  # noqa: E731
    assert mean(by["impulsive"], "stopped_gap_m") < mean(by["normal"], "stopped_gap_m") \
        < mean(by["cautious"], "stopped_gap_m")
    for d in drivers:
        for p, (lo, hi) in LIMITS.items():
            assert lo <= getattr(d, p) <= hi
    assert drivers[0].min_gap == drivers[0].stopped_gap_m


def test_stops_filtering_and_distraction_happen_without_overlaps():
    sim = build_sim(EnvSpec(seed=1, config={"traffic_level": 1.0, "max_vehicles": 3000,
                                            "stopper_prob_per_street": 1.0,
                                            "moto_filter_share": 1.0,
                                            "distraction_prob": 1.0}, **AGUIRRE))
    stopped = filtering = distracted = 0
    for _ in range(18):
        sim.step(10)
        vs = list(sim.city.vehicles.values())
        stopped = max(stopped, sum(v.stop_until is not None for v in vs))
        filtering = max(filtering, sum(v.filtering for v in vs))
        distracted = max(distracted, sum(v.distract_extra > 0 for v in vs))
    assert stopped > 0 and filtering > 0 and distracted > 0
    assert sim.overlap_corrections < 200
    assert sim.box_conflicts < 20
