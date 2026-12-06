"""Counts vs model: GEH and the fitted growth factor."""
import csv
import json
from pathlib import Path

from src.simulation.calibration import compare, geh, read_counts

ROOT = Path(__file__).resolve().parents[1]
CORDON = ROOT / "data/demand/la-serena-aguirre-ruta5-cordon.json"


def test_geh():
    assert geh(100, 100) == 0
    assert abs(geh(1200, 1000) - 6.03) < 0.01


def test_synthetic_counts_recover_the_growth(tmp_path):
    """Counts made from the model × 1.8 fit a growth of 1.8 with GEH 0."""
    junctions = json.loads(CORDON.read_text())["junction_flows_survey_level"]
    key = next(k for k, j in junctions.items() if j["signal"] and "7" in j["veh_h"])
    j = junctions[key]
    path = tmp_path / "c.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cruce_lat", "cruce_lon", "hora_inicio", "aproximacion",
                    "livianos", "pesados", "motos", "buses"])
        for name, v in j["veh_h"]["7"].items():
            for q in range(4):  # four 15-minute rows
                w.writerow([j["latlon"][0], j["latlon"][1], f"07:{15 * q:02d}", name,
                            v * 1.8 / 4, 0, 0, 0])
    rows = compare(read_counts(path), {key: j}, scale=1.8)
    ok = [r for r in rows if "geh" in r]
    assert ok and all(r["geh"] < 0.1 for r in ok)
    fit = sum(r["count"] * r["model_survey"] for r in ok) / sum(r["model_survey"] ** 2 for r in ok)
    assert abs(fit - 1.8) < 0.01
