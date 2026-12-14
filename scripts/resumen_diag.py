#!/usr/bin/env python3
"""Print the tables of a diag_demora.py output: decomposition, sensitivity, A1, top nodes, M1-M8.

    .venv/bin/python scripts/resumen_diag.py results/diag-demora-v2.json
"""
import json
import sys

d = json.load(open(sys.argv[1]))["summary"]
print("## decomposition (% of total)")
for k, v in d["decomposition"].items():
    p = v["pct"]
    print(f"{k:28s} TTI {v['tti_b_open']:.2f} total {v['total_s'] / 3600:.0f} veh·h  a {p['entry_wait_s']:.1f}  "
          f"d1 {p['d1_spill_self']:.1f}  d2 {p['d2_blocked_downstream']:.1f}  b {p['b_signalized']:.1f}  "
          f"c {p['c_unsignalized']:.1f}  e {p['e_border_links']:.1f} | sig/total {100 * v['signalized_total_s'] / v['total_s']:.1f} "
          f"sig/net {v['pct_network']['signalized']:.1f}")
    if "tti_completed" in v:
        print(f"{'':28s} requests {v['requests']:.0f} completed {v['completed_trips']:.0f} ({100 * v['completion_ratio']:.0f} %) "
              f"TTI completed {v['tti_completed']:.2f} aborted {v['aborted_trips']:.0f} backlog {v['entry_backlog']:.0f} "
              f"delay/request {v['delay_per_request_s']:.0f} s")
        print(f"{'':28s} aborts at: {v['abort_top'][:4]}")
print("## sensitivity")
for k, v in d["sensitivity"].items():
    print(f"{k:32s} {v['tti_b_open']:.2f} ({v['sd']:.2f}) {v['pct_vs_webster']:+.1f} %  cycles {v['cycles']}")
for k, v in d.get("extras", {}).items():
    print(f"extra {k:26s} TTI {v['tti_b_open']:.2f} entry wait {v['entry_wait_pct']:.0f} % completed {v['completed']:.0f}")
w = d["webster"]
print("## webster", {k: w[k] for k in ("Y", "C_unclamped", "stage_lane_flow_veh_h", "x_webster")})
print("## top nodes webster|c0")
for t in d["top_nodes"]["webster|c0"]:
    print(f"  {t['label'][:60]:60s} {t['kind']:11s} {100 * t['share']:.1f} %")
print("## filter")
for sc, m in d["filter"].items():
    print(sc, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "M4_plans"})
