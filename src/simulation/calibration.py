"""
Compare traffic counts with the model, and fit the growth factor.

    python -m src.simulation.calibration data/counts/conteos.csv \\
        --model data/demand/la-serena-aguirre-ruta5-cordon.json --month 3

Counts: CSV in the format of data/counts/plantilla-conteos.csv, one row per
15-minute interval, approach and movement (docs/plan-conteos.md). Rows are
added up to hourly volumes per junction approach and compared with the
assigned volumes the model stored for the survey's peak hours
(`junction_flows_survey_level` in the cordon file, made by assignment.py).

Model volume = survey-level volume × growth × month factor (urban).
GEH = sqrt(2 (M − C)² / (M + C)); the usual target is GEH < 5 in at least
85 % of hourly counts. The growth that best fits the counts (least
squares through the origin: Σ C·m / Σ m²) is printed, to replace the
assumed 1.5 once enough junctions are counted.

Equivalence: light vehicles and motorcycles count 1, heavy vehicles and
buses count 1 (the model's demand is in vehicles, not passenger car units).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import unicodedata
from collections import defaultdict
from pathlib import Path

from src.simulation.eod_demand import GROWTH_2010_2026, urban_month_factor

MATCH_M = 60.0
VEHICLE_COLUMNS = ("livianos", "pesados", "motos", "buses")


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    for w in ("avenida ", "av. ", "av ", "calle ", "pasaje "):
        s = s.replace(w, "")
    return " ".join(s.split())


def geh(m: float, c: float) -> float:
    return math.sqrt(2 * (m - c) ** 2 / (m + c)) if m + c > 0 else 0.0


def read_counts(path: Path) -> dict[tuple, float]:
    """(lat, lon, approach, hour) → vehicles in that hour."""
    out = defaultdict(float)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("cruce_lat"):
                continue
            hour = int(row["hora_inicio"].split(":")[0])
            n = sum(float(row.get(c) or 0) for c in VEHICLE_COLUMNS)
            key = (float(row["cruce_lat"]), float(row["cruce_lon"]), row["aproximacion"], hour)
            out[key] += n
    return out


def compare(counts: dict, junctions: dict, scale: float) -> list[dict]:
    def dist(a, b):
        kx = math.cos(math.radians(a[0])) * 111_320.0
        return math.hypot((a[1] - b[1]) * kx, (a[0] - b[0]) * 110_540.0)

    rows = []
    for (lat, lon, approach, hour), c in sorted(counts.items()):
        best, bd = None, MATCH_M
        for key, j in junctions.items():
            d = dist((lat, lon), j["latlon"])
            if d < bd:
                best, bd = key, d
        if best is None:
            rows.append({"junction": None, "approach": approach, "hour": hour, "count": c,
                         "problem": "no model junction within 60 m"})
            continue
        flows = junctions[best]["veh_h"].get(str(hour))
        if flows is None:
            rows.append({"junction": best, "approach": approach, "hour": hour, "count": c,
                         "problem": f"model stores hours {sorted(junctions[best]['veh_h'])} only"})
            continue
        want = _norm(approach)
        names = [n for n in flows if _norm(n) == want] or \
                [n for n in flows if want in _norm(n) or _norm(n) in want]
        if not names:
            rows.append({"junction": best, "approach": approach, "hour": hour, "count": c,
                         "problem": f"approach not found; model has {sorted(flows)}"})
            continue
        m_survey = sum(flows[n] for n in names)
        m = m_survey * scale
        rows.append({"junction": best, "approach": approach, "hour": hour, "count": c,
                     "model_survey": m_survey, "model": round(m), "geh": round(geh(m, c), 2)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("counts")
    ap.add_argument("--model", required=True, help="cordon file with junction_flows_survey_level")
    ap.add_argument("--month", type=int, default=None, help="month the counts were taken")
    ap.add_argument("--growth", type=float, default=GROWTH_2010_2026)
    args = ap.parse_args()
    junctions = json.loads(Path(args.model).read_text())["junction_flows_survey_level"]
    season = urban_month_factor(args.month) if args.month else 1.0
    rows = compare(read_counts(Path(args.counts)), junctions, args.growth * season)
    ok = [r for r in rows if "geh" in r]
    for r in rows:
        if "geh" in r:
            flag = "" if r["geh"] < 5 else "  <-- GEH ≥ 5"
            print(f"{r['junction']:>14} {r['approach'][:28]:28} {r['hour']:02d}h  "
                  f"conteo {r['count']:6.0f}  modelo {r['model']:6.0f}  GEH {r['geh']:5.2f}{flag}")
        else:
            print(f"   sin comparar: {r['approach']} {r['hour']:02d}h: {r['problem']}")
    if ok:
        share = sum(r["geh"] < 5 for r in ok) / len(ok)
        fit = sum(r["count"] * r["model_survey"] for r in ok) / sum(r["model_survey"] ** 2 for r in ok)
        print(f"\n{len(ok)} comparaciones, GEH < 5 en {share:.0%} (meta ≥ 85 %)")
        print(f"crecimiento que mejor ajusta: {fit / season:.2f} (hoy {args.growth})")


if __name__ == "__main__":
    main()
