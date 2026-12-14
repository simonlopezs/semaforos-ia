#!/usr/bin/env python3
"""Where is the time lost? (docs/arquitectura-red.md, «¿Dónde se pierde el tiempo?»)

Diagnostic, no training. Every controller ties Webster within +-2 % while TTI B
open is ~10 and the entry queue reaches hundreds of vehicles. Hypothesis: the
signalised intersections are not the bottleneck. This script

  1. decomposes the delay (veh*s) of the controlled hour (episode of
     src/ai/env.py: 900 s warm-up on the fixed plan + 3600 s) into
       a  entry wait (requests not yet in the network, virtual backlog included)
       d1 links whose queue fills the whole link (spillback, the link is full)
       d2 approaches not full themselves, but whose exit node has an outgoing
          link in spillback (blocked from downstream)
       b  approaches to signalised controllers (the rest)
       c  approaches to unsignalised nodes (stop, roundabout, priority) (the rest)
       e  links that end at the border (no node)
     attributing every 5 s of the delay of every dir (Core.approach_stats) to
     the first class that applies at the end of the interval; per-node top 10;
  2. Webster diagnostics: stage lane flows measured under the fixed plan, y, Y,
     unclamped cycle (1.5 L + 5)/(1 - Y), degree of saturation x of every
     approach under the Webster plan;
  3. sensitivity: TTI B open of fixed / Webster / Webster C=90, 120 / shortest
     cycle / equal greens / greens swapped / every green 5 s / CMA plan / net,
     plus demand sweep and max_vehicles cap.

    systemd-run --user --scope -p CPUQuota=200% -p MemoryMax=8G -- \
        .venv/bin/python scripts/diag_demora.py --out results/diag-demora.json

Another cut (sector filter of docs/revision-realismo-2026-12.md, 4.1): --city, its
Webster plan (--webster, from compare_controls.py), no CMA plan or net (--cma '' --net ''),
--static-hour to freeze an hour other than the busiest, --no-extras to skip the demand
sweep and the max_vehicles runs. The summary carries the filter metrics M1-M8 (`filter_metrics`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ai import env as E                                        # noqa: E402
from src.ai.env import Setup, plan_from_json, run_episode          # noqa: E402
from src.ai.params import AIParams                                 # noqa: E402
from src.ai.scenarios import setup_for                             # noqa: E402
from src.simulation.control import (SAT_FLOW_LANE, signal_groups,  # noqa: E402
                                    stage_lane_flows, webster_greens, MIN_CYCLE_S)
from src.simulation.fast_export import export_network             # noqa: E402

CMA_JSON = Path("results/cmaes-fixed-plan-aguirre-rust.json")
WEBSTER_JSON = Path("results/controls-la-serena-aguirre-ruta5-rust-g5-60.json")
SCEN = {"c0": 1.0, "punta-sube": 1.0}
FLOW_SC = "c0"            # scenario whose fixed-plan flows calibrate Webster and its diagnostics (--flows-sc)
CHUNK_S = 5.0
TOP_N = int(os.environ.get("DIAG_TOP_N", "10"))   # nodes listed per episode (scripts/audit_top_nodos.py sets 25)
SAT_MEASURED = 1646.0     # veh/h per lane, measured with the vehicle mix (turning.py)
# signal_realism (SEMAFOROS_SIGNAL_REALISM, docs/capacidad-semaforos.md): Webster's keyword
# arguments, its saturation flow and lost time per stage, and the real intergreen per stage.
# Off: 1800 veh/h, 6 s and 6 s, as before.
WP: dict = {}
WP_SAT = SAT_FLOW_LANE
WP_LOST = 6.0
IG = 6.0


# ---------------------------------------------------------------------------
# topology (from the export of the core): node type of every dir
# ---------------------------------------------------------------------------

class Topo:
    def __init__(self, sim):
        ex = export_network(sim._shell, demand=True)
        self.nodes, self.dirs = ex["nodes"], ex["dirs"]
        self.ids = ex["ids"]
        self.names = ex["streets"]["name"]
        self.nd = len(self.dirs["street"])
        n = self.nodes
        self.exit_node = np.asarray(self.dirs["exit_node"])
        self.entry_node = np.asarray(self.dirs["entry_node"])
        kind = []
        for k in range(len(n["x"])):
            if n["ctrl"][k] >= 0:
                kind.append("signalized")
            elif n["roundabout"][k]:
                kind.append("roundabout")
            elif n["stop_sign"][k]:
                kind.append("stop")
            elif n["border"][k]:
                kind.append("border")
            else:
                kind.append("priority")
        self.kind = np.array(kind)
        self.dir_kind = np.array([self.kind[x] if x >= 0 else "none" for x in self.exit_node])
        # outgoing dirs of every node (dirs whose entry node it is)
        self.out = {}
        for d, e in enumerate(self.entry_node):
            if e >= 0:
                self.out.setdefault(int(e), []).append(d)
        self.in_dirs = {}
        for d, x in enumerate(self.exit_node):
            if x >= 0:
                self.in_dirs.setdefault(int(x), []).append(d)
        self.entry_link = np.array([self.kind[e] == "border" if e >= 0 else False for e in self.entry_node])

    def node_label(self, k: int) -> str:
        names = sorted({self.names[self.dirs["street"][d]] for d in self.in_dirs.get(k, [])} - {""})
        return " / ".join(names[:3]) or self.ids["nodes"][k]


# ---------------------------------------------------------------------------
# instrumentation of one episode (patches env.step_with_events)
# ---------------------------------------------------------------------------

CLASSES = ["d1_spill_self", "d2_blocked_downstream", "b_signalized", "c_unsignalized", "e_border_links"]


class Collector:
    def __init__(self, topo: Topo):
        self.t = topo
        self.sim = None
        self.cls = {c: 0.0 for c in CLASSES}
        self.cls_by_kind = {}
        self.node_delay = np.zeros(len(topo.kind))
        self.node_spill_s = np.zeros(len(topo.kind))
        self.entry_link_delay = 0.0
        self.series = []
        self.q_signal = []     # queued vehicles at signalised approaches, per sample
        self.q_unsig = []
        self.spill_dirs_sum = 0.0
        self.n_samples = 0
        self._last = None
        self.since = None
        self.arr0 = None

    def start(self, sim):
        self.sim = sim
        a = sim.core.approach_stats()
        self._last = np.asarray(a["delay_s"])
        self.d0 = self._last.copy()
        self.arr0 = np.asarray(a["arrivals"]).copy()
        self.since = (sim.time, {k: s.arrivals for k, s in sim.metrics.approaches.items()})
        self.t_start = sim.time
        self.c0 = (sim.core.aborted, sim.core.arrivals, sim.core.total_spawned)

    def sample(self, sim):
        t = self.t
        a = sim.core.approach_stats()
        cur = np.asarray(a["delay_s"])
        dd = cur - self._last
        self._last = cur
        q = sim.core.queues()
        sp = np.asarray(q["spillback"], bool)
        veh = np.asarray(q["vehicles"])
        # dirs whose exit node has an outgoing dir in spillback
        blocked = np.zeros(t.nd, bool)
        for node, ds in t.in_dirs.items():
            if any(sp[o] for o in t.out.get(node, [])):
                for d in ds:
                    blocked[d] = True
        cls = np.full(t.nd, "", dtype=object)
        cls[:] = "c_unsignalized"
        cls[t.dir_kind == "signalized"] = "b_signalized"
        cls[t.dir_kind == "none"] = "e_border_links"
        cls[t.dir_kind == "border"] = "e_border_links"
        cls[blocked & (t.dir_kind != "none") & (t.dir_kind != "border")] = "d2_blocked_downstream"
        cls[sp] = "d1_spill_self"
        for c in CLASSES:
            m = cls == c
            self.cls[c] += float(dd[m].sum())
            if c in ("d1_spill_self", "d2_blocked_downstream"):
                for kd in ("signalized", "roundabout", "stop", "priority", "border", "none"):
                    mk = m & (t.dir_kind == kd)
                    if mk.any():
                        self.cls_by_kind.setdefault(c, {}).setdefault(kd, 0.0)
                        self.cls_by_kind[c][kd] += float(dd[mk].sum())
        ex = t.exit_node >= 0
        np.add.at(self.node_delay, t.exit_node[ex], dd[ex])
        np.add.at(self.node_spill_s, t.exit_node[ex & sp], CHUNK_S)
        self.entry_link_delay += float(dd[t.entry_link].sum())
        self.q_signal.append(float(veh[t.dir_kind == "signalized"].sum()))
        self.q_unsig.append(float(veh[(t.dir_kind != "signalized") & (t.dir_kind != "none") & (t.dir_kind != "border")].sum()))
        self.spill_dirs_sum += float(sp[t.dir_kind == "signalized"].sum())
        self.n_samples += 1
        if self.n_samples % 12 == 0:    # every 60 s
            self.series.append({"t": round(sim.time - self.t_start), "alive": int(sim.core.n_vehicles),
                                "entry_backlog": int(sim.core.entry_backlog),
                                "spill_dirs": int(sp.sum()), "queued_sig": self.q_signal[-1]})


def instrumented(collector: Collector):
    orig = E.step_with_events

    def wrapped(sim, seconds, events, state, stepper=None):
        if collector.sim is None:
            collector.start(sim)
        left = seconds
        while left > 1e-9:
            n = min(CHUNK_S, left)
            orig(sim, n, events, state, stepper)
            left -= n
            collector.sample(sim)
    return wrapped


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------

def run_job(j: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    sc, seed, name = j["sc"], j["seed"], j["name"]
    setup = setup_for(sc, j.get("level", 1.0))
    if j.get("city"):
        setup = replace(setup, city=j["city"])
    if j.get("static_hour") is not None and setup.static_demand and setup.static_hour is None:
        setup = replace(setup, static_hour=int(j["static_hour"]))
    if j.get("max_vehicles"):
        setup = replace(setup, max_vehicles=int(j["max_vehicles"]))
    params, theta, plan = AIParams(), None, j.get("plan")
    if j.get("net"):
        cfg = json.loads(Path(f"runs/{j['net']}/config.json").read_text())
        params = AIParams.from_dict(cfg["params"])
        theta = np.load(f"runs/{j['net']}/theta.npy")
    t0 = time.time()
    # topology needs a sim: take it from the warm world the episode will use
    w = E.warm_world(seed, 0.0, setup, params, None)
    topo = Topo(w.sim)
    col = Collector(topo)
    orig = E.step_with_events
    E.step_with_events = instrumented(col)
    try:
        r = run_episode(theta, seed=seed, curriculum=0.0, params=params, setup=setup, plan=plan)
    finally:
        E.step_with_events = orig
    sim = col.sim
    snap = sim.core.snapshot()
    win = {k: r[k] for k in ("tti_b_open", "tti_a_open", "tti_b", "pti", "spillback_s", "virtual_backlog",
                             "entry_backlog", "completed_trips", "entry_wait_veh_h", "delay_veh_h",
                             "tti_completed", "aborted_trips", "aborted_offmap", "requests",
                             "completion_ratio", "delay_per_request_s", "abort_top")}
    total_delay = float(col._last.sum() - col.d0.sum())
    out = {"name": name, "sc": sc, "seed": seed, "win": win, "wall_s": round(time.time() - t0, 1),
           "net_run": bool(j.get("net")),
           "entry_wait_s": r["entry_wait_veh_h"] * 3600.0, "network_delay_s": total_delay,
           "classes": col.cls, "classes_by_kind": col.cls_by_kind,
           "entry_link_delay_s": col.entry_link_delay,
           "queued_signalized_mean": float(np.mean(col.q_signal)),
           "queued_unsignalized_mean": float(np.mean(col.q_unsig)),
           "spill_signalized_dirs_mean": col.spill_dirs_sum / max(1, col.n_samples),
           "series": col.series,
           "requests": snap["requests"], "requests_served": snap["requests_served"],
           "alive_end": int(sim.core.n_vehicles),
           "aborted_win": sim.core.aborted - col.c0[0], "arrived_win": sim.core.arrivals - col.c0[1],
           "spawned_win": sim.core.total_spawned - col.c0[2]}
    if j.get("detail"):
        # top nodes, flows, plans
        order = np.argsort(-col.node_delay)[:TOP_N]
        tot = col.node_delay.sum()
        out["top_nodes"] = [{"node": topo.ids["nodes"][k], "label": topo.node_label(int(k)), "kind": str(topo.kind[k]),
                             "xy": [round(topo.nodes["x"][k]), round(topo.nodes["y"][k])], "xy_m": [float(topo.nodes["x"][k]), float(topo.nodes["y"][k])],
                             "delay_s": float(col.node_delay[k]), "share": float(col.node_delay[k] / max(tot, 1e-9)),
                             "spill_s": float(col.node_spill_s[k])} for k in order]
        by_kind = {}
        for k in range(len(topo.kind)):
            by_kind[str(topo.kind[k])] = by_kind.get(str(topo.kind[k]), 0.0) + float(col.node_delay[k])
        out["delay_by_node_kind"] = by_kind
        out["n_nodes_by_kind"] = {kd: int((topo.kind == kd).sum()) for kd in set(topo.kind)}
        flows = stage_lane_flows(sim, col.since)
        out["stage_flows"] = flows
        out["greens_end"] = [list(g) for g in sim.core.fixed_greens()]
        out["signal_plans"] = [(list(p[0]), p[2], p[3]) for p in sim.core.signal_plans()]
        out["groups"] = signal_groups(sim)
        lanes = {}
        for k, iid in enumerate(sim.signalised_ids):
            ctrl = sim.city.signal_controllers[iid]
            lanes[k] = [{"streets": list(s.streets)} for s in ctrl.stages]
        out["stage_streets"] = lanes
        out["controller_nodes"] = [topo.node_label(int(n)) for n in
                                   [list(topo.ids["nodes"]).index(i) for i in sim.signalised_ids]]
    return out


# ---------------------------------------------------------------------------
# plans
# ---------------------------------------------------------------------------

def plan_variants(flows_mean, groups, webster, cma_json: Path | None = CMA_JSON) -> dict:
    """Plans for the sensitivity table from the fixed-plan flows (the calibration of Webster)."""
    def wc(c):
        return webster_greens(flows_mean, groups, min_green=5.0, min_cycle=c, max_cycle=c, max_green=60.0, **WP)
    plans = {"webster": webster,
             "webster_C60": wc(60.0), "webster_C90": wc(90.0), "webster_C120": wc(120.0), "webster_C40": wc(40.0),
             "equal_C60": [[(60.0 - IG * len(g)) / len(g)] * len(g) for g in webster],
             "swapped": [list(reversed(g)) for g in webster],
             "min5": [[5.0] * len(g) for g in webster]}
    if cma_json:
        plans["cma"] = plan_from_json(json.loads(Path(cma_json).read_text()))
    return plans


def mean(v):
    return float(np.mean(v)) if len(v) else float("nan")


def summarize(res: dict, plans: dict) -> dict:
    """Aggregates over seeds: decomposition, Webster diagnostics, sensitivity."""
    out = {"decomposition": {}, "sensitivity": {}, "webster": {}, "top_nodes": {}, "extras": {}}
    nets = [n for n in res if res[n] and (res[n][0].get("net_run") or n == "e2-head-long")]
    for nm in ["fixed", "webster"] + nets:
        for sc in SCEN:
            rs = [r for r in res.get(nm, []) if r["sc"] == sc]
            if not rs:
                continue
            tot = mean([r["entry_wait_s"] + r["network_delay_s"] for r in rs])
            d = {"entry_wait_s": mean([r["entry_wait_s"] for r in rs]),
                 "network_delay_s": mean([r["network_delay_s"] for r in rs])}
            for c in CLASSES:
                d[c] = mean([r["classes"][c] for r in rs])
            d["total_s"] = tot
            d["pct"] = {k: 100 * d[k] / tot for k in ["entry_wait_s"] + CLASSES}
            d["classes_by_kind"] = {c: {k: mean([r["classes_by_kind"].get(c, {}).get(k, 0.0) for r in rs])
                                        for k in ("signalized", "priority", "stop", "roundabout", "border")}
                                    for c in ("d1_spill_self", "d2_blocked_downstream")}
            d["signalized_total_s"] = d["b_signalized"] + d["classes_by_kind"]["d1_spill_self"]["signalized"] \
                + d["classes_by_kind"]["d2_blocked_downstream"]["signalized"]
            d["unsignalized_total_s"] = d["network_delay_s"] - d["signalized_total_s"] - d["e_border_links"]
            d["pct_network"] = {"signalized": 100 * d["signalized_total_s"] / d["network_delay_s"],
                                "unsignalized": 100 * d["unsignalized_total_s"] / d["network_delay_s"]}
            d["queued_signalized_mean"] = mean([r["queued_signalized_mean"] for r in rs])
            d["queued_unsignalized_mean"] = mean([r["queued_unsignalized_mean"] for r in rs])
            d["spill_signalized_dirs_mean"] = mean([r["spill_signalized_dirs_mean"] for r in rs])
            d["entry_link_delay_s"] = mean([r["entry_link_delay_s"] for r in rs])
            d["alive_mean"] = mean([x["alive"] for r in rs for x in r["series"]])
            d["alive_max"] = max(x["alive"] for r in rs for x in r["series"])
            d["entry_backlog_end"] = mean([r["series"][-1]["entry_backlog"] for r in rs])
            d["requests"] = mean([r["requests"] for r in rs])
            d["requests_served"] = mean([r["requests_served"] for r in rs])
            d["aborted_win"] = mean([r["aborted_win"] for r in rs])
            d["arrived_win"] = mean([r["arrived_win"] for r in rs])
            d["spawned_win"] = mean([r["spawned_win"] for r in rs])
            d["tti_b_open"] = mean([r["win"]["tti_b_open"] for r in rs])
            d["tti_b_finished"] = mean([r["win"]["tti_b"] for r in rs])
            if "tti_completed" in rs[0]["win"]:      # A1 (runs from 14-12-2026 on)
                for k in ("tti_completed", "aborted_trips", "requests", "completion_ratio",
                          "delay_per_request_s", "completed_trips", "entry_backlog"):
                    d[k] = mean([r["win"][k] for r in rs])
                where = {}
                for r in rs:
                    for t in r["win"]["abort_top"]:
                        where[t["label"]] = where.get(t["label"], 0) + t["n"] / len(rs)
                d["abort_top"] = sorted(where.items(), key=lambda kv: -kv[1])[:10]
            d["delay_by_node_kind"] = {k: mean([r["delay_by_node_kind"].get(k, 0.0) for r in rs])
                                       for k in ("signalized", "priority", "roundabout", "border")}
            out["decomposition"][f"{nm}|{sc}"] = d
            out["top_nodes"][f"{nm}|{sc}"] = rs[0]["top_nodes"]
    # sensitivity
    names = [n for n in res if not n.startswith(("webster_x", "webster_max", "fixed_max"))]
    ref = {sc: mean([r["win"]["tti_b_open"] for r in res["webster"] if r["sc"] == sc]) for sc in SCEN}
    for nm in names:
        for sc in SCEN:
            rs = sorted([r for r in res[nm] if r["sc"] == sc], key=lambda r: r["seed"])
            if not rs:
                continue
            v = [r["win"]["tti_b_open"] for r in rs]
            w = [r["win"]["tti_b_open"] for r in sorted([r for r in res["webster"] if r["sc"] == sc], key=lambda r: r["seed"])]
            pct = [100 * (a / b - 1) for a, b in zip(v, w)]
            out["sensitivity"][f"{nm}|{sc}"] = {"tti_b_open": mean(v), "sd": float(np.std(v)), "pct_vs_webster": mean(pct),
                                                "virtual_backlog": mean([r["win"]["virtual_backlog"] for r in rs]),
                                                "completed": mean([r["win"]["completed_trips"] for r in rs]),
                                                "cycles": plan_cycles(plans.get(nm))}
    for nm in [n for n in res if n.startswith(("webster_x", "webster_max", "fixed_max"))]:
        rs = res[nm]
        out["extras"][nm] = {"tti_b_open": mean([r["win"]["tti_b_open"] for r in rs]),
                             "virtual_backlog": mean([r["win"]["virtual_backlog"] for r in rs]),
                             "alive_mean": mean([x["alive"] for r in rs for x in r["series"]]),
                             "entry_wait_pct": mean([100 * r["entry_wait_s"] / (r["entry_wait_s"] + r["network_delay_s"]) for r in rs]),
                             "completed": mean([r["win"]["completed_trips"] for r in rs])}
    out["webster"] = webster_diag(res, plans)
    out["filter"] = filter_metrics(out)
    return out


REASONABLE = ("webster", "webster_C40", "webster_C60", "webster_C90", "webster_C120", "webster_unconstrained", "cma")


def filter_metrics(summ: dict) -> dict:
    """Sector filter M1-M8 (docs/revision-realismo-2026-12.md, 4.1) per scenario."""
    out = {}
    for sc in SCEN:
        d = summ["decomposition"].get(f"webster|{sc}")
        if not d:
            continue
        sens = {k.split("|")[0]: v for k, v in summ["sensitivity"].items() if k.endswith(f"|{sc}")}
        ttis = {k: sens[k]["tti_b_open"] for k in REASONABLE if k in sens}
        w = ttis["webster"]
        top = summ["top_nodes"].get(f"webster|{sc}", [])
        out[sc] = {
            "M1_entry_wait": d["pct"]["entry_wait_s"] / 100,
            "M2_signal_delay": d["signalized_total_s"] / d["total_s"],
            "M3_signal_delay_in_network": d["signalized_total_s"] / d["network_delay_s"],
            "M4_reasonable_range": (max(ttis.values()) - min(ttis.values())) / w,
            "M4_plans": sorted(ttis),
            "M5_headroom": (w - min(ttis.values())) / w,
            "M5_best": min(ttis, key=ttis.get),
            "M6_equal_greens": (sens["equal_C60"]["tti_b_open"] - w) / w if "equal_C60" in sens else None,
            "M6b_swapped": (sens["swapped"]["tti_b_open"] - w) / w if "swapped" in sens else None,
            "M7_x_p90": summ["webster"]["x_webster"]["p90"] if sc == FLOW_SC else None,
            "M8_hot_signalised": sum(1 for t in top[:10] if t["kind"] == "signalized"),
        }
        m = out[sc]
        m["pass"] = {"M1<=0.25": m["M1_entry_wait"] <= 0.25, "M2>=0.40": m["M2_signal_delay"] >= 0.40,
                     "M5>=0.05": m["M5_headroom"] >= 0.05, "M8>=5": m["M8_hot_signalised"] >= 5}
        if m["M7_x_p90"] is not None:
            m["pass"]["M7>=0.6"] = m["M7_x_p90"] >= 0.6
    return out


def plan_cycles(plan):
    if not plan:
        return None
    c = sorted({round(sum(g) + IG * len(g)) for g in plan})
    return c


def webster_diag(res: dict, plans: dict) -> dict:
    """Y, unclamped cycle and degree of saturation per group, from the flows of the fixed plan."""
    fx = [r for r in res["fixed"] if r["sc"] == FLOW_SC]
    wb = [r for r in res["webster"] if r["sc"] == FLOW_SC]
    groups, nodes = fx[0]["groups"], fx[0]["controller_nodes"]
    flows = [[mean([r["stage_flows"][k][s] for r in fx]) for s in range(len(fx[0]["stage_flows"][k]))]
             for k in range(len(fx[0]["stage_flows"]))]
    wflows = [[mean([r["stage_flows"][k][s] for r in wb]) for s in range(len(wb[0]["stage_flows"][k]))]
              for k in range(len(wb[0]["stage_flows"]))]
    web = plans["webster"]
    rows = []
    for g in groups:
        n = len(flows[g[0]])
        y = [max(flows[k][s] for k in g) / WP_SAT for s in range(n)]
        Y = sum(y)
        L = WP_LOST * n
        c0 = None if Y >= 0.95 else (1.5 * L + 5.0) / (1.0 - Y)
        rows.append({"group": g, "label": nodes[g[0]], "n_stages": n, "y": y, "Y": Y, "L": L, "C_unclamped": c0})
    shared = max(max(MIN_CYCLE_S, min(120.0, r["C_unclamped"] if r["C_unclamped"] else 120.0)) for r in rows)
    # degree of saturation of every stage under the Webster plan, flows measured under that plan
    # (and under the fixed plan), cycle C = sum(green) + 6 n
    xs, xs_f = [], []
    for k in range(len(web)):
        g = web[k]
        C = sum(g) + IG * len(g)
        for s in range(len(g)):
            cap = WP_SAT * max(g[s] + IG - WP_LOST, 0.1) / C   # effective green
            xs.append({"ctrl": k, "stage": s, "green": g[s], "C": C, "q_webster": wflows[k][s],
                       "q_fixed": flows[k][s], "x_webster": wflows[k][s] / cap if cap else None,
                       "x_fixed_flows": flows[k][s] / cap if cap else None,
                       "x_webster_measured_sat": wflows[k][s] / (SAT_MEASURED * g[s] / C) if g[s] else None})
    xv = np.array([x["x_webster"] for x in xs])
    xf = np.array([x["x_fixed_flows"] for x in xs])
    Ys = np.array([r["Y"] for r in rows])
    c0s = np.array([r["C_unclamped"] if r["C_unclamped"] else np.nan for r in rows])
    allq = np.array([q for f in flows for q in f])
    return {"groups": rows, "shared_cycle": shared, "n_groups": len(rows),
            "Y": {"mean": float(Ys.mean()), "max": float(Ys.max()), "min": float(Ys.min()), "p50": float(np.median(Ys))},
            "C_unclamped": {"mean": float(np.nanmean(c0s)), "max": float(np.nanmax(c0s)), "min": float(np.nanmin(c0s)),
                            "n_below_60": int((c0s < 60).sum()), "n_below_min_cycle": int((c0s < MIN_CYCLE_S).sum()), "n": int(len(c0s))},
            "stage_lane_flow_veh_h": {"mean": float(allq.mean()), "max": float(allq.max()), "p90": float(np.percentile(allq, 90))},
            "x_webster": {"mean": float(xv.mean()), "p90": float(np.percentile(xv, 90)), "max": float(xv.max()),
                          "n_over_0.9": int((xv > 0.9).sum()), "n_over_1": int((xv > 1.0).sum()), "n": int(len(xv))},
            "x_fixed_flows": {"mean": float(xf.mean()), "p90": float(np.percentile(xf, 90)), "max": float(xf.max()),
                              "n_over_0.9": int((xf > 0.9).sum()), "n_over_1": int((xf > 1.0).sum())},
            "stages": xs}


def main():
    global SCEN, FLOW_SC, WP, WP_SAT, WP_LOST, IG
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/diag-demora.json")
    ap.add_argument("--seeds", default="3001,3002,3003")
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--net", default="e2-head-long", help="trained net in runs/ ('' = none)")
    ap.add_argument("--city", default=None, help="network JSON (default: the Setup's, Aguirre v1)")
    ap.add_argument("--webster", default=str(WEBSTER_JSON), help="compare_controls.py output with webster_greens")
    ap.add_argument("--cma", default=str(CMA_JSON), help="CMA plan JSON ('' = none)")
    ap.add_argument("--static-hour", type=int, default=None, help="static scenarios: this hour of the table")
    ap.add_argument("--scenarios", default=",".join(SCEN), help="comma list; the first runs the demand sweep")
    ap.add_argument("--flows-sc", default=None, help="scenario whose fixed-plan flows calibrate Webster (default: the first)")
    ap.add_argument("--level", type=float, default=1.0,
                    help="demand multiplier of every run (a stress test; --webster must come from compare_controls.py --traffic <level>)")
    ap.add_argument("--no-extras", action="store_true", help="skip the demand sweep and max_vehicles runs")
    ap.add_argument("--resummarize", action="store_true", help="only recompute the summary from --out")
    ap.add_argument("--stage3", action="store_true", help="add the plan from unconstrained demand flows to --out")
    a = ap.parse_args()
    SCEN = {sc: 1.0 for sc in a.scenarios.split(",")}
    from src.simulation.config import signal_realism_from_env
    from src.simulation.signal_realism import webster_params_for_city
    realism = signal_realism_from_env()
    WP = webster_params_for_city(a.city or E.Setup().city, realism)
    WP_SAT = WP.get("sat_flow", SAT_FLOW_LANE)
    WP_LOST = WP.get("lost_per_stage", 6.0)
    IG = float(sum(realism["intergreen"])) if realism.get("intergreen") else 6.0
    if realism:
        print(f"signal_realism {realism}: Webster sat {WP_SAT:.0f}, lost {WP_LOST:.1f} s/stage, intergreen {IG:.0f} s", flush=True)
    FLOW_SC = a.flows_sc or next(iter(SCEN))
    seeds = [int(s) for s in a.seeds.split(",")]
    t0 = time.time()
    base = {"city": a.city, "static_hour": a.static_hour, "level": a.level}

    def J(jobs):
        return [{**base, **j} for j in jobs]
    if a.resummarize or a.stage3:
        d = json.loads(Path(a.out).read_text())
        res, plans = d["runs"], d["plans"]
        if a.stage3:
            with ProcessPoolExecutor(a.processes) as ex:
                # flows at demand x0.6 / 0.6 ~ the demand the plan would see without upstream throttling
                jobs = [{"sc": FLOW_SC, "seed": s, "name": "webster_x0.6_flows", "plan": plans["webster"], "level": 0.6, "detail": True}
                        for s in seeds]
                lo = list(ex.map(run_job, J(jobs), chunksize=1))
                n_ctrl = len(lo[0]["stage_flows"])
                fl = [[mean([r["stage_flows"][k][s] for r in lo]) / 0.6 for s in range(len(lo[0]["stage_flows"][k]))]
                      for k in range(n_ctrl)]
                d["flows_unconstrained_c0"] = fl
                pl = webster_greens(fl, lo[0]["groups"], min_green=5.0, max_green=60.0, **WP)
                plans["webster_unconstrained"] = pl
                jobs = [{"sc": sc, "seed": s, "name": "webster_unconstrained", "plan": pl} for sc in SCEN for s in seeds]
                res["webster_unconstrained"] = list(ex.map(run_job, J(jobs), chunksize=1))
        d["summary"] = summarize(res, plans)
        d["plans"] = plans
        Path(a.out).write_text(json.dumps(d, indent=1, default=float))
        print("summary written", time.time() - t0)
        return
    res = {}
    with ProcessPoolExecutor(a.processes) as ex:
        # stage 1: fixed plan (the calibration of Webster): flows + decomposition
        jobs = [{"sc": sc, "seed": s, "name": "fixed", "detail": True} for sc in SCEN for s in seeds]
        res["fixed"] = list(ex.map(run_job, J(jobs), chunksize=1))
        print(f"stage 1 {time.time() - t0:.0f}s", flush=True)
        c0 = [r for r in res["fixed"] if r["sc"] == FLOW_SC]
        n_ctrl = len(c0[0]["stage_flows"])
        flows_mean = [[float(np.mean([r["stage_flows"][k][s] for r in c0])) for s in range(len(c0[0]["stage_flows"][k]))]
                      for k in range(n_ctrl)]
        groups = c0[0]["groups"]
        webster = json.loads(Path(a.webster).read_text())["webster_greens"]
        plans = plan_variants(flows_mean, groups, webster, Path(a.cma) if a.cma else None)
        # stage 2: every plan on every scenario and seed; detail on webster and net
        jobs = []
        for sc in SCEN:
            for s in seeds:
                for nm, pl in plans.items():
                    jobs.append({"sc": sc, "seed": s, "name": nm, "plan": pl, "detail": nm == "webster"})
                if a.net:
                    jobs.append({"sc": sc, "seed": s, "name": a.net, "net": a.net, "detail": True})
        # extras (c0, webster): demand sweep and the max_vehicles cap
        for lv in (() if a.no_extras else (0.4, 0.6, 0.8, 1.2)):
            for s in seeds:
                jobs.append({"sc": FLOW_SC, "seed": s, "name": f"webster_x{lv}", "plan": webster, "level": lv})
        for s in ([] if a.no_extras else seeds):
            jobs.append({"sc": FLOW_SC, "seed": s, "name": "webster_maxveh6000", "plan": webster, "max_vehicles": 6000})
            jobs.append({"sc": FLOW_SC, "seed": s, "name": "fixed_maxveh6000", "max_vehicles": 6000})
        for i, r in enumerate(ex.map(run_job, J(jobs), chunksize=1)):
            res.setdefault(r["name"], []).append(r)
            if i % 6 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    Path(a.out).write_text(json.dumps({"doc": __doc__, "args": vars(a), "signal_realism": realism, "webster_params": {k: v for k, v in WP.items() if k != "stage_min_greens"}, "seeds": seeds, "scenarios": SCEN, "runs": res,
                                       "plans": plans, "flows_mean_c0_fixed": flows_mean,
                                       "summary": summarize(res, plans),
                                       "wall_s": time.time() - t0}, indent=1, default=float))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
