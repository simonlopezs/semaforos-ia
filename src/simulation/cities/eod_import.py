"""
EOD 2010 Gran La Serena–Coquimbo (SECTRA) → vehicle demand for the simulator.

    uv run --no-project --with access-parser --with pyshp python -m \\
        src.simulation.cities.eod_import data/eod -o data/demand/eod2010-laboral.json

Input (see data/eod/README.md for where to download it):
  data/eod/EODH_2010_LaSerena_Coquimbo.mdb   household survey (MS Access)
  data/eod/LaSerenaCoq_zonas.shp (+ .dbf …)  107 zones, UTM 19S

The survey covers working days (Monday–Friday, May 2010 – Dec 2011); its
person expansion factor (`Persona.Factor`) reproduces the official
928,209 trips on a working day. Weekends are not surveyed.

Output: zones (polygon in lat/lon, comuna) and the expanded *vehicle*
trips of a working day by origin zone, destination zone and start hour:
  - car driver and taxi: one vehicle per trip
  - taxi colectivo: passengers / COLECTIVO_OCCUPANCY
  - school transport: passengers / SCHOOL_OCCUPANCY
Bus passengers are counted per hour but not turned into vehicles (buses
run fixed routes; they come from GTFS, not from the survey). Walking,
cycling and car passengers produce no extra vehicles.

Only this build step needs access-parser and pyshp; the output JSON is
plain data that the simulator reads in pure Python.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

# Mode ids (table Modo)
CAR_DRIVER, CAR_PASSENGER, COLECTIVO, BUS, TAXI = 1, 2, 3, 4, 5
PRIVATE_BUS, WALK, BIKE, INTERCITY_BUS, OTHER, SCHOOL = 6, 7, 8, 9, 10, 11

COLECTIVO_OCCUPANCY = 2.5   # passengers per taxi colectivo (assumed; to calibrate)
SCHOOL_OCCUPANCY = 8.0      # pupils per school van (assumed)

VEHICLES_PER_TRIP = {
    CAR_DRIVER: 1.0,
    TAXI: 1.0,
    COLECTIVO: 1.0 / COLECTIVO_OCCUPANCY,
    SCHOOL: 1.0 / SCHOOL_OCCUPANCY,
}

MDB = "EODH_2010_LaSerena_Coquimbo.mdb"
SHP = "LaSerenaCoq_zonas.shp"


def utm_to_latlon(x: float, y: float, zone: int = 19, south: bool = True) -> tuple[float, float]:
    """WGS84 UTM → (lat, lon) in degrees (Snyder's series, < 1 m error)."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    x -= 500000.0
    if south:
        y -= 10000000.0
    m = y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu)
            + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    s, c, t = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    n1 = a / math.sqrt(1 - e2 * s * s)
    t1 = t * t
    c1 = ep2 * c * c
    r1 = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    d = x / (n1 * k0)
    lat = phi1 - (n1 * t / r1) * (
        d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d ** 3 / 6
           + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / c
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    return math.degrees(lat), math.degrees(lon0 + lon)


def _hour(value) -> int | None:
    """Access time '1899-12-30 07:45:00' (or a datetime) → 7."""
    s = str(value)
    try:
        return int(s[11:13]) % 24
    except ValueError:
        return None


def read_survey(folder: Path) -> dict:
    from access_parser import AccessParser  # build-time only

    db = AccessParser(str(folder / MDB))
    persona = db.parse_table("Persona")
    factor = {(f, p): float(x or 0.0) for f, p, x in
              zip(persona["IDFolio"], persona["IDPersona"], persona["Factor"])}
    v = db.parse_table("Viaje")
    veh = defaultdict(float)            # (o, d, hour) → vehicles
    pax = defaultdict(lambda: [0.0] * 24)  # mode → expanded trips per hour
    skipped = 0
    for i in range(len(v["IDFolio"])):
        k = (v["IDFolio"][i], v["IDPersona"][i])
        h = _hour(v["HoraInicio"][i])
        o, d = int(v["ZonaOrigen"][i] or -1), int(v["ZonaDestino"][i] or -1)
        mode = int(v["IDModo"][i] or -1)
        w = factor.get(k, 0.0)
        if h is None or o <= 0 or d <= 0 or w <= 0:
            skipped += 1
            continue
        pax[mode][h] += w
        if mode in VEHICLES_PER_TRIP:
            veh[(o, d, h)] += w * VEHICLES_PER_TRIP[mode]
    return {"veh": veh, "pax": pax, "skipped": skipped,
            "trips_total": sum(sum(x) for x in pax.values())}


def read_zones(folder: Path) -> dict[int, dict]:
    import shapefile  # pyshp, build-time only

    r = shapefile.Reader(str(folder / SHP))
    names = [f[0] for f in r.fields[1:]]
    zones = {}
    for rec, shp in zip(r.records(), r.shapes()):
        row = dict(zip(names, rec))
        parts = list(shp.parts) + [len(shp.points)]
        rings = [[list(map(lambda q: round(q, 6), utm_to_latlon(*shp.points[j])))
                  for j in range(parts[p], parts[p + 1])] for p in range(len(parts) - 1)]
        zones[int(row["ZONA"])] = {
            "comuna": row["COMUNA"], "macrozona": str(row["MACROZONA"]),
            "area_ha": round(float(row["SUP_HA"]), 2), "rings_latlon": rings,
        }
    return zones


def build(folder: Path) -> dict:
    survey = read_survey(folder)
    zones = read_zones(folder)
    od = [[o, d, h, round(x, 3)] for (o, d, h), x in sorted(survey["veh"].items()) if x > 0]
    by_hour = [0.0] * 24
    for _, _, h, x in od:
        by_hour[h] += x
    return {
        "source": "SECTRA, Encuesta Origen Destino de Hogares 2010, Gran La Serena-Coquimbo",
        "day_type": "laboral",
        "assumptions": {"colectivo_occupancy": COLECTIVO_OCCUPANCY,
                        "school_occupancy": SCHOOL_OCCUPANCY,
                        "expansion_factor": "Persona.Factor"},
        "zones": {str(k): z for k, z in sorted(zones.items())},
        "vehicles_by_hour": [round(x) for x in by_hour],
        "passengers_by_mode_hour": {str(m): [round(x) for x in hs]
                                    for m, hs in sorted(survey["pax"].items())},
        "od": od,
        "report": {
            "expanded_trips": round(survey["trips_total"]),
            "vehicle_trips": round(sum(by_hour)),
            "od_cells": len(od),
            "zones": len(zones),
            "records_skipped": survey["skipped"],
            "zones_without_polygon": sorted({o for o, _, _, _ in od} - set(zones)
                                            | {d for _, d, _, _ in od} - set(zones)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="folder with the .mdb and the zones shapefile")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    out = build(Path(args.folder))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(json.dumps(out["report"], indent=1))
    print("vehicles by hour:", out["vehicles_by_hour"])


if __name__ == "__main__":
    main()
