#!/usr/bin/env python3
"""Tables of the sector search (docs/busqueda-sector-e4.md) from the outputs of scripts/screen_sector.sh.

    .venv/bin/python scripts/resumen_sectores.py coquimbo-centro la-serena-damero ...
"""
import json
import math
import sys
from pathlib import Path

R = Path("results")


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def cyc(plan, lost=6.0):
    return sorted({round(sum(g) + lost * len(g)) for g in plan})


def stress(st, lv):
    """One line block of results/diag-<st>-x<lv>.json (scripts/stress_sector.sh)."""
    d = load(R / f"diag-{st}-x{lv}.json")
    w = load(R / f"controls-{st}-c40-x{lv}.json")
    if not d:
        return
    s = d["summary"]
    wb = s["webster"]
    x = s["decomposition"]["webster|c0"]
    p = x["pct"]
    cu = sorted(g["C_unclamped"] for g in wb["groups"])
    print(f"\n# {st} demand x{lv}: Webster cycles {cyc(w['webster_greens'])} unclamped C p50 {cu[len(cu) // 2]:.0f} p90 {cu[int(.9 * len(cu))]:.0f} "
          f"max {cu[-1]:.0f}; x mean {wb['x_webster']['mean']:.2f} p90 {wb['x_webster']['p90']:.2f} max {wb['x_webster']['max']:.2f} over0.9 {wb['x_webster']['n_over_0.9']}")
    print(f"  TTI {x['tti_b_open']:.2f} total {x['total_s'] / 3600:.0f} veh h | a {p['entry_wait_s']:.1f}% d1 {p['d1_spill_self']:.1f} d2 {p['d2_blocked_downstream']:.1f} "
          f"b {p['b_signalized']:.1f} c {p['c_unsignalized']:.1f} | sig/total {100 * x['signalized_total_s'] / x['total_s']:.1f}% "
          f"| completed {x.get('completion_ratio', 0) * 100:.0f}% aborted {x.get('aborted_trips', 0):.0f} alive max {x['alive_max']:.0f}")
    print("  " + " | ".join(f"{pl.replace('webster', 'W')} {v['tti_b_open']:.2f} ({v['pct_vs_webster']:+.1f}%)"
                            for pl in ("webster", "webster_C40", "webster_C60", "webster_C90", "webster_C120", "equal_C60", "swapped")
                            if (v := s["sensitivity"].get(f"{pl}|c0"))))
    f = s["filter"]["c0"]
    print("  M1 {:.0f}% M2 {:.0f}% M3 {:.0f}% M4 {:.1f}% M5 {:.1f}% ({}) M6 {:+.0f}% M7 {:.2f} M8 {}/10".format(
        100 * f["M1_entry_wait"], 100 * f["M2_signal_delay"], 100 * f["M3_signal_delay_in_network"], 100 * f["M4_reasonable_range"],
        100 * f["M5_headroom"], f["M5_best"], 100 * (f["M6_equal_greens"] or 0), f["M7_x_p90"], f["M8_hot_signalised"]))


def main():
    if sys.argv[1] == "--stress":
        for lv in sys.argv[3:]:
            stress(sys.argv[2], lv)
        return
    for st in sys.argv[1:]:
        city = load(f"data/cities/{st}.json")
        rep = city["report"]
        ent = {e["street"] for e in city["entries"]}
        S = {s["key"]: s for s in city["streets"]}
        L = sorted(sum(math.dist(a, b) for a, b in zip(S[k]["points"], S[k]["points"][1:])) for k in ent)
        print(f"\n# {st}: signals {rep['signalised_junctions']} in {rep['signal_complexes']} complexes, "
              f"{rep['intersections']} junctions, {rep['border_nodes']} border nodes, {rep['total_km']} km; "
              f"entries {len(L)}, link median {L[len(L) // 2]:.0f} m, < 50 m: {sum(1 for x in L if x < 50)}")
        for tag, diag, mp, w in (("c0 + punta-sube", f"diag-{st}.json", f"mp-{st}.json", f"controls-{st}-c40.json"),
                                 ("punta-tarde", f"diag-{st}-tarde.json", f"mp-{st}-tarde.json", f"controls-{st}-c40-h18.json")):
            d, m, wj = load(R / diag), load(R / mp), load(R / w)
            if not d:
                continue
            s = d["summary"]
            wb = s["webster"]
            cu = sorted(g["C_unclamped"] for g in wb["groups"])
            print(f"## {tag}: Webster cycles {cyc(wj['webster_greens'])}  unclamped C p50 {cu[len(cu) // 2]:.0f} p90 {cu[int(.9 * len(cu))]:.0f} "
                  f"max {cu[-1]:.0f}; groups C>40: {sum(1 for c in cu if c > 40)}/{len(cu)}; Y mean {sum(g['Y'] for g in wb['groups']) / len(cu):.2f}; "
                  f"x mean {wb['x_webster']['mean']:.2f} p90 {wb['x_webster']['p90']:.2f} max {wb['x_webster']['max']:.2f}")
            for sc in d["scenarios"]:
                k = f"webster|{sc}"
                x = s["decomposition"][k]
                p = x["pct"]
                print(f"  {sc}: TTI {x['tti_b_open']:.2f} total {x['total_s'] / 3600:.0f} veh h | a entry {p['entry_wait_s']:.1f}% "
                      f"d1 {p['d1_spill_self']:.1f} d2 {p['d2_blocked_downstream']:.1f} b signal {p['b_signalized']:.1f} c unsig {p['c_unsignalized']:.1f} | "
                      f"sig/total {100 * x['signalized_total_s'] / x['total_s']:.1f}% unsig/total {100 * x['unsignalized_total_s'] / x['total_s']:.1f}% "
                      f"| completed {x.get('completion_ratio', float('nan')) * 100:.0f}% aborted {x.get('aborted_trips', 0):.0f}")
                row = []
                for pl in ("webster", "webster_C40", "webster_C60", "webster_C90", "webster_C120", "equal_C60", "swapped"):
                    v = s["sensitivity"].get(f"{pl}|{sc}")
                    if v:
                        row.append(f"{pl.replace('webster', 'W')} {v['tti_b_open']:.2f} ({v['pct_vs_webster']:+.1f}%)")
                if m and sc in m["summary"] and "max_pressure" in m["summary"][sc]:
                    mp_ = m["summary"][sc]["max_pressure"]["pct_vs_webster"]
                    row.append(f"MP {mp_['mean']:+.1f}±{mp_['se']:.1f}% wins {mp_['wins']}/{mp_['n']}")
                print("     " + " | ".join(row))
                f = s["filter"][sc]
                print("     M1 {:.0f}% M2 {:.0f}% M3 {:.0f}% M4 {:.1f}% M5 {:.1f}% ({}) M6 {:+.0f}% M7 {} M8 {}/10".format(
                    100 * f["M1_entry_wait"], 100 * f["M2_signal_delay"], 100 * f["M3_signal_delay_in_network"],
                    100 * f["M4_reasonable_range"], 100 * f["M5_headroom"], f["M5_best"], 100 * (f["M6_equal_greens"] or 0),
                    "-" if f["M7_x_p90"] is None else f"{f['M7_x_p90']:.2f}", f["M8_hot_signalised"]))
                top = s["top_nodes"].get(k, [])[:10]
                print("     hot:", "; ".join(f"{t['label'][:28]} ({t['kind'][:3]} {100 * t['share']:.0f}%)" for t in top[:5]))


if __name__ == "__main__":
    main()
