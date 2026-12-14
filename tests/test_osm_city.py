"""Real map: OSM import and a short run on La Serena's centre."""
import json
from pathlib import Path

from src.simulation.cities.osm_city import build_osm_city
from src.simulation.cities.osm_import import (FIELD_DEFAULT, _main_road, _split_by_axis,
                                              _split_fallback, import_overpass, load_field)
from src.simulation.config import SimulationConfig
from src.simulation.simulator import Simulator

ROOT = Path(__file__).resolve().parents[1]
OSM = ROOT / "data/osm/la-serena-centro.json"
NET = ROOT / "data/cities/la-serena-centro.json"
BBOX = (-29.9110, -71.2640, -29.8950, -71.2400)


def test_import_is_deterministic_and_matches_committed_network():
    data = json.loads(OSM.read_text())
    field = load_field(ROOT / FIELD_DEFAULT, BBOX)
    a = import_overpass(data, BBOX, name="La Serena centro", field=field)
    b = import_overpass(data, BBOX, name="La Serena centro", field=field)
    assert a == b
    committed = json.loads(NET.read_text())
    assert a["report"] == committed["report"]
    r = a["report"]
    assert r["signalised_junctions"] >= 45
    assert r["border_nodes"] >= 30


def test_split_by_axis_pairs_opposite_headings():
    stages = _split_by_axis([("n", 270.0), ("s", 92.0), ("e", 178.0), ("w", 3.0)])
    assert sorted(map(sorted, stages)) == [["e", "w"], ["n", "s"]]
    assert _split_by_axis([("a", 0.0), ("b", 181.0)]) is None


def test_split_fallback_keeps_streets_together():
    # Amunátegui / Ruta 5 Norte: every approach within 45° of one axis
    names = {"am1": "Avenida Amunátegui", "am2": "Avenida Amunátegui", "r5": "Ruta 5 Norte"}
    stages = _split_fallback([("am1", 205.0), ("am2", 30.0), ("r5", 69.0)], names, 30.0)
    assert stages == [["am1", "am2"], ["r5"]]
    assert _split_fallback([("a", 0.0)], {}, 0.0) is None


def _leg(key, a, b, pts, rank=2, name="", lanes=1):
    return {"key": key, "a": a, "b": b, "pts": pts, "rank": rank, "lanes": lanes,
            "speed": 50, "name": name, "yield_ends": set()}


def test_main_road_is_a_straight_pair_never_three():
    legs = [
        _leg("e", 0, 1, [(0, 0), (100, 0)], name="Bologna"),
        _leg("w", 0, 2, [(0, 0), (-100, 0)], name="Bologna"),
        _leg("n", 0, 3, [(0, 0), (0, 100)], name="Bari"),
        _leg("s", 0, 4, [(0, 0), (0, -100)], name="Messina", rank=1),
    ]
    assert _main_road(0, legs) == ["e", "w"]
    legs[3]["yield_ends"].add(0)  # a stop sign on the south leg
    assert _main_road(0, legs) == ["e", "n", "w"]


def test_real_centre_runs_without_aborts():
    city = build_osm_city(NET)
    one_way = [s for s in city.streets.values() if not s.is_bidirectional]
    assert len(one_way) > 100
    sim = Simulator(city, SimulationConfig(traffic_level=0.4, max_vehicles=3000), seed=2)
    sim.step(240)
    assert sim.completed_trips > 80
    assert sim.aborted_trips == 0
    assert sim.box_conflicts <= 3


def test_boulevard_carriageways_are_separate_and_signals_switch_together():
    """A boulevard's two carriageways stay two junctions; the signals of a
    complex put the same road axis in the same stage."""
    from src.simulation.cities.osm_import import _axis_diff

    net = json.loads(NET.read_text())
    assert net["report"]["signal_complexes"] < net["report"]["signalised_junctions"]
    by_complex = {}
    for sg in net["signals"]:
        by_complex.setdefault(sg["complex"], []).append(sg)
    multi = [sgs for sgs in by_complex.values() if len(sgs) > 1]
    assert multi
    for sgs in multi:
        # junctions whose approaches all share one axis are split by street
        # (_split_fallback): the complex axis does not apply to them
        sgs = [sg for sg in sgs if sg.get("split") != "fallback"]
        if not sgs:
            continue
        ref = sgs[0]["headings"][sgs[0]["stages"][0][0]]
        for sg in sgs:
            for k in sg["stages"][0]:
                assert _axis_diff(sg["headings"][k], ref) < 45.0
            for k in sg["stages"][1]:
                assert _axis_diff(sg["headings"][k], ref) >= 45.0


def test_utm_to_latlon_la_serena():
    """UTM 19S of the EOD zoning → lat/lon (a point in central La Serena)."""
    from src.simulation.cities.eod_import import utm_to_latlon

    lat, lon = utm_to_latlon(280_000.0, 6_690_000.0)
    # Reference: pyproj EPSG:32719 → EPSG:4326 gives -29.901029017, -71.278467227
    assert abs(lat - -29.901029017) < 1e-6 and abs(lon - -71.278467227) < 1e-6
