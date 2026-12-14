"""Real demand from the EOD 2010 survey on an OSM network."""
import random
from pathlib import Path

from src.simulation.cities.osm_city import build_osm_city
from src.simulation.config import SimulationConfig
from src.simulation.demand import DemandModel
from src.simulation.eod_demand import apply_eod_demand, month_factor, urban_month_factor
from src.simulation.models.spawn_point import DespawnPoint, SpawnPoint
from src.simulation.simulator import Simulator

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "data/cities/la-serena-centro.json"


def test_month_factors_follow_the_concession_series():
    assert 1.8 < month_factor(2) < 2.1          # February: summer peak
    assert month_factor(6) < 1.0                # June: low season
    assert abs(urban_month_factor(2, 0.3) - (1 + 0.3 * (month_factor(2) - 1))) < 1e-9


def test_hourly_table_gives_rates_and_destinations():
    sp = SpawnPoint(name="o")
    a, b = DespawnPoint(name="a"), DespawnPoint(name="b")
    d = DemandModel(start_hour=0.0, od_by_hour={
        7: {sp.id: {a.id: 300.0, b.id: 100.0}},
        8: {sp.id: {a.id: 100.0}},
    })
    # 07:30 is the middle of hour 7: exactly its row
    t = 7.5 * 3600
    assert abs(d.rate_per_s(sp, t, 1.0) - 400.0 / 3600) < 1e-9
    # 08:00 halfway between hours 7 and 8
    assert abs(d.total_rate_h(8 * 3600) - 250.0) < 1e-9
    rng = random.Random(1)
    picks = [d.choose_destination(sp, [a, b], rng, t_s=t) for _ in range(2000)]
    share_a = sum(p is a for p in picks) / len(picks)
    assert 0.70 < share_a < 0.80


def test_eod_demand_on_la_serena_centre_runs():
    city = build_osm_city(NET)
    demand, info = apply_eod_demand(city, NET, month=2, start_hour=7.5)
    assert info["zones_with_points"] >= 5
    assert info["veh_h_peak"] > 1000
    assert info["urban_month_factor"] > 1.0
    sim = Simulator(city, SimulationConfig(max_vehicles=3000), demand=demand)
    for _ in range(int(120 / sim.config.physics_dt)):
        sim.tick(sim.config.physics_dt)
    assert len(city.vehicles) > 50


def test_cordon_matrix_matches_the_cutout_borders():
    """The committed cordon matrix (assignment.py on the whole conurbation)
    maps every entry and exit onto a border node of the cut-out."""
    net = ROOT / "data/cities/la-serena-aguirre-ruta5-v1.json"
    city = build_osm_city(net)
    _, info = apply_eod_demand(city, net, start_hour=7.5)
    assert info["cordon"] == "la-serena-aguirre-ruta5-v1-cordon.json"
    assert info["veh_day"].get("cordon_unmatched", 0) == 0
    assert info["veh_day"]["cordon_through"] > 10_000


def test_heavy_share_follows_concession_range():
    from src.simulation.eod_demand import HEAVY_SHARE_BASE, heavy_share, intercity_mix
    shares = [heavy_share(m) for m in range(1, 13)]
    assert 0.18 < min(shares) < 0.20          # February, summer peak
    assert 0.25 < max(shares) < 0.30          # June, valley
    assert heavy_share(None) == HEAVY_SHARE_BASE
    mix = intercity_mix(2)
    assert abs(sum(mix.values()) - 1.0) < 1e-9
    assert abs(mix["truck"] + mix["bus"] - heavy_share(2)) < 1e-9


def test_eod_simulation_is_deterministic():
    """Same seed, same numbers: nothing may depend on the random UUIDs."""
    from src.simulation.parallel import EnvSpec, build_sim
    spec = EnvSpec(seed=3, city="data/cities/la-serena-aguirre-ruta5-v1.json", demand="eod",
                   start_hour=7.5, randomize_signals=False,
                   config={"traffic_level": 1.0, "max_vehicles": 3000})
    runs = []
    for _ in range(2):
        sim = build_sim(spec)
        sim.step(20)
        runs.append((len(sim.city.vehicles), sim.metrics.window()["total_delay_s"]))
    assert runs[0] == runs[1]


def test_static_demand_stays_at_the_peak_hour():
    from src.simulation.cities.osm_city import build_osm_city
    from src.simulation.eod_demand import apply_eod_demand
    path = "data/cities/la-serena-aguirre-ruta5-v1.json"
    demand, info = apply_eod_demand(build_osm_city(path), path, static=True)
    assert info["static_hour"] == demand.peak_hour() + 0.5
    assert demand.total_rate_h(0) == demand.total_rate_h(5400)
    assert round(demand.total_rate_h(0)) == info["veh_h_peak"]


def test_ruta5_entries_follow_the_tmda():
    """Aguirre v2: the two Ruta 5 entries carry TMDA x K x D in the peak hour
    (data/demand/la-serena-aguirre-ruta5-calibracion.json, A39-A42)."""
    net = ROOT / "data/cities/la-serena-aguirre-ruta5.json"
    city = build_osm_city(net)
    demand, info = apply_eod_demand(city, net, start_hour=7.5, static=True, static_hour=7)
    cal = {c["name"].split(",")[1].strip()[:13]: c for c in info["calibration"]}
    assert cal["entrada sur ("]["target_veh_h"] == round(12149 * 0.10 * 0.60, 1)
    assert cal["entrada norte"]["target_veh_h"] == round(12149 * 0.10 * 0.40, 1)
    assert all(0.15 < c["factor"] < 0.2 for c in info["calibration"])
    assert demand.frozen_hour == 7.5


def test_entry_capacity_moves_the_excess_and_conserves_the_demand():
    """A49: Justo Donoso (one lane) is handed 1.391 veh/h by the static cordon; with the capacity file it keeps
    0.3 x 1.800 and the excess goes to other entries; `entry_capacity_path=False` is the old behaviour."""
    net = ROOT / "data/cities/la-serena-centro-este.json"

    def run(**kw):
        city = build_osm_city(net)
        demand, info = apply_eod_demand(city, net, start_hour=7.5, static=True, static_hour=7, **kw)
        rows = demand.od_by_hour[7]
        by_street = {}
        for sid, row in rows.items():
            st = city.get_street(city.spawn_points[sid].street_id)
            if city.spawn_points[sid].kind.name == "CITY_BORDER":
                by_street[st.name] = by_street.get(st.name, 0.0) + sum(row.values())
        return by_street, info

    old, i_old = run(entry_capacity_path=False)
    new, i_new = run()
    assert i_old["entry_capacity"] == {} and i_new["entry_capacity"]["moved_veh_h_by_hour"]["7"] > 300
    assert old["Justo Donoso"] > 1200 and new["Justo Donoso"] <= 0.3 * 1800 + i_new["entry_capacity"]["unplaced_veh_h"] + 1
    assert abs(sum(old.values()) - sum(new.values())) < 1.0


def test_demand_scenarios_by_fleet_growth(monkeypatch):
    import pytest
    """A57: demanda-2026 = INE fleet ratio (La Serena + Coquimbo, 2010 -> 2025) ** elasticity; the default stays 1.5."""
    from src.simulation import eod_demand as E
    assert E.FLEET_RATIO_2010_2025 == pytest.approx(168923 / 78084)
    assert E.DEMAND_SCENARIOS["demanda-2026"] == pytest.approx(2.1633, abs=1e-3)
    assert E.DEMAND_SCENARIOS["demanda-2026-e075"] == pytest.approx(E.FLEET_RATIO_2010_2025 ** 0.75)
    monkeypatch.delenv("SEMAFOROS_DEMAND", raising=False)
    assert E.demand_growth_from_env() is None and E.GROWTH_2010_2026 == 1.5
    monkeypatch.setenv("SEMAFOROS_DEMAND", "demanda-2026")
    assert E.demand_growth_from_env() == E.DEMAND_SCENARIOS["demanda-2026"]
    monkeypatch.setenv("SEMAFOROS_DEMAND", "1.8")
    assert E.demand_growth_from_env() == 1.8
