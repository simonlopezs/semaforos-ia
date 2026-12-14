#!/usr/bin/env python3
"""Before/after table of the signal_realism variants (scripts/screen_realism.sh, docs/capacidad-semaforos.md).

    .venv/bin/python scripts/resumen_realism.py la-serena-centro-este off a ab abc
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

R = Path("results/realism")


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def row(st, tag):
    d, m, w = load(R / tag / f"diag-{st}.json"), load(R / tag / f"mp-{st}.json"), load(R / tag / f"controls-{st}-c40.json")
    if not d:
        return None
    s = d["summary"]
    wb = s["webster"]
    ig = sum(d.get("signal_realism", {}).get("intergreen", [4.0, 2.0]))
    cycles = sorted({round(sum(g) + ig * len(g)) for g in w["webster_greens"]})
    cu = np.array([g["C_unclamped"] if g["C_unclamped"] else np.nan for g in wb["groups"]])
    # Webster cycle per group with the variant's parameters (floors included), before the common cycle
    from src.simulation.control import webster_greens
    from src.simulation.signal_realism import webster_params_for_city
    wp = webster_params_for_city(d["args"]["city"], d.get("signal_realism") or {})
    L = wp.get("lost_per_stage", 6.0)
    per = webster_greens(d["flows_mean_c0_fixed"], [g["group"] for g in wb["groups"]], min_green=5.0, max_green=None,
                         min_cycle=0.0, max_cycle=1e9, common_cycle=False, **wp)
    cg = np.array([sum(per[g["group"][0]]) + L * len(per[g["group"][0]]) for g in wb["groups"]])
    out = {"tag": tag, "cycles": cycles, "Cg_p50": float(np.median(cg)), "Cg_p90": float(np.percentile(cg, 90)),
           "Cg_max": float(cg.max()), "C_p50": float(np.nanmedian(cu)), "C_p90": float(np.nanpercentile(cu, 90)),
           "Y_mean": float(np.mean([g["Y"] for g in wb["groups"]])),
           "x_mean": wb["x_webster"]["mean"], "x_p50": float(np.median([x["x_webster"] for x in wb["stages"]])),
           "x_p90": wb["x_webster"]["p90"], "x_max": wb["x_webster"]["max"], "n_over_0.9": wb["x_webster"]["n_over_0.9"]}
    for sc in d["scenarios"]:
        x = s["decomposition"][f"webster|{sc}"]
        p = x["pct"]
        f = s["filter"][sc]
        sens = {pl: s["sensitivity"][f"{pl}|{sc}"]["pct_vs_webster"] for pl in
                ("webster_C40", "webster_C60", "webster_C90", "webster_C120", "equal_C60")
                if f"{pl}|{sc}" in s["sensitivity"]}
        mp = m["summary"][sc]["max_pressure"]["pct_vs_webster"] if m and sc in m.get("summary", {}) else None
        fx = s["sensitivity"].get(f"fixed|{sc}")
        out[sc] = {"tti": x["tti_b_open"], "entry": p["entry_wait_s"], "d1": p["d1_spill_self"], "d2": p["d2_blocked_downstream"],
                   "b": p["b_signalized"], "c": p["c_unsignalized"], "completed": x.get("completion_ratio"),
                   "sens": sens, "fixed_pct": fx["pct_vs_webster"] if fx else None,
                   "mp": None if mp is None else (mp["mean"], mp["se"], mp["wins"], mp["n"]),
                   "M": {k: f[k] for k in ("M1_entry_wait", "M2_signal_delay", "M3_signal_delay_in_network", "M5_headroom",
                                           "M5_best", "M6_equal_greens", "M7_x_p90", "M8_hot_signalised")},
                   "pass": f["pass"]}
    return out


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    rows = [r for t in tags if (r := row(st, t))]
    print(f"# {st}")
    for r in rows:
        print(f"\n## {r['tag']}: Webster cycles {r['cycles']} | C unclamped p50 {r['C_p50']:.0f} p90 {r['C_p90']:.0f} | "
              f"Webster per group (floors) p50 {r['Cg_p50']:.0f} p90 {r['Cg_p90']:.0f} max {r['Cg_max']:.0f} | Y mean {r['Y_mean']:.2f} | x mean {r['x_mean']:.2f} p50 {r['x_p50']:.2f} p90 {r['x_p90']:.2f} max {r['x_max']:.2f} >0.9: {r['n_over_0.9']}")
        for sc in ("c0", "punta-sube"):
            if sc not in r:
                continue
            v = r[sc]
            mp = "-" if v["mp"] is None else f"{v['mp'][0]:+.1f}±{v['mp'][1]:.1f} ({v['mp'][2]}/{v['mp'][3]})"
            print(f"  {sc}: TTI {v['tti']:.2f} | a {v['entry']:.1f} d1 {v['d1']:.1f} d2 {v['d2']:.1f} b {v['b']:.1f} c {v['c']:.1f} | "
                  f"fixed {v['fixed_pct'] if v['fixed_pct'] is None else round(v['fixed_pct'], 1)} | "
                  + " ".join(f"{k.replace('webster_', '')} {x:+.1f}" for k, x in v["sens"].items()) + f" | MP {mp}")
            M = v["M"]
            print("     M1 {:.0f}% M2 {:.0f}% M3 {:.0f}% M5 {:.1f}% ({}) M6 {} M7 {} M8 {}/10 | pass {}".format(
                100 * M["M1_entry_wait"], 100 * M["M2_signal_delay"], 100 * M["M3_signal_delay_in_network"], 100 * M["M5_headroom"],
                M["M5_best"], "-" if M["M6_equal_greens"] is None else f"{100 * M['M6_equal_greens']:+.0f}%",
                "-" if M["M7_x_p90"] is None else f"{M['M7_x_p90']:.2f}", M["M8_hot_signalised"],
                ",".join(k for k, ok in v["pass"].items() if ok) or "none"))
    Path(R / f"resumen-{st}.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
