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


def _toy_cross():
    def node(i, lat, lon):
        return {"type": "node", "id": i, "lat": lat, "lon": lon}

    def way(i, nodes, name):
        return {"type": "way", "id": i, "nodes": nodes, "tags": {"highway": "residential", "name": name}}
    return {"elements": [
        node(1, 0.0, -0.0040), node(2, 0.0, -0.0015), node(3, 0.0, 0.0), node(4, 0.0, 0.0040),
        node(5, -0.0040, 0.0), node(6, 0.0040, 0.0),
        way(10, [1, 2, 3], "Oeste"), way(11, [3, 4], "Este"), way(12, [5, 3, 6], "Norte-Sur"),
    ]}


def test_entry_buffer_prolongs_border_streets_and_keeps_the_bbox_crossing():
    bbox = (-0.001, -0.001, 0.001, 0.001)
    a = import_overpass(_toy_cross(), bbox, field=[])
    b = import_overpass(_toy_cross(), bbox, field=[], entry_buffer_m=200.0)

    def west_len(net):
        st = [s for s in net["streets"] if s["name"] == "Oeste"][0]
        return sum(((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 for p, q in zip(st["points"], st["points"][1:]))
    assert abs(west_len(b) - west_len(a) - 200.0) < 1.0
    assert not any("anchor" in i for i in a["intersections"])
    anchors = [i["anchor"] for i in b["intersections"] if i["border"]]
    assert len(anchors) == 4
    # the anchor is where the street crosses the bbox (x = -111 m for the west street), not the border node
    west = [i for i in b["intersections"] if i["border"] and i["y"] == 0 and i["x"] < 0][0]
    assert abs(west["anchor"][0] + 111.3) < 1.0 and west["x"] < west["anchor"][0] - 150.0
