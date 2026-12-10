#!/usr/bin/env python3
"""Analysis of merit_study.py (docs/investigacion/06-..., section 6).

    PYTHONPATH=build/core-dev .venv/bin/python merit_study.py analyse   # -> results/merit-study-aguirre.json
    python3 merit_analysis.py plots                                     # -> docs/investigacion/img/06-merito-*.png
"""
from __future__ import annotations

import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np

RESULT = Path("results/merit-study-aguirre.json")
IMG = Path("docs/investigacion/img")
KS = (1, 2, 4, 8)
RINGS = ("in", "r1", "r2", "global")
RING_LABEL = {"in": "accesos entrantes", "r1": "anillo 1 (1 cuadra)", "r2": "anillo 2 (2 cuadras)",
              "global": "red completa"}


def load():
    return [pickle.load(open(p, "rb")) for p in sorted(glob.glob("build/merit/state-*.pkl"))]


def val(run, ring, h, R, c):
    """Delay (veh*s) accumulated in `ring` over the first h pulses of a run."""
    if ring == "global":
        return run["tot"][h] - run["tot"][0]
    idx = R[c][ring] if isinstance(c, int) else c
    return float(run["ap"][h][idx].sum() - run["ap"][0][idx].sum())


def region(ring, c, R):
    return R[c][ring]


def pair_diffs(st, R, c, ring, h, n=16):
    """d_k = changed_k - base_k (same seed), plus the unpaired variance."""
    runs = st["runs"]
    if ring == "global":
        b = np.array([runs[("base", k)]["tot"][h] - runs[("base", k)]["tot"][0] for k in range(n)])
        o = np.array([runs[("one", c, k)]["tot"][h] - runs[("one", c, k)]["tot"][0] for k in range(n)])
    else:
        idx = R[c][ring]
        b = np.array([runs[("base", k)]["ap"][h][idx].sum() - runs[("base", k)]["ap"][0][idx].sum() for k in range(n)])
        o = np.array([runs[("one", c, k)]["ap"][h][idx].sum() - runs[("one", c, k)]["ap"][0][idx].sum() for k in range(n)])
    return o - b, b, o


def main():
    from merit_study import hop_dist, rings, topo
    t = topo()
    R = rings(t)
    states = load()
    print(len(states), "states")
    out = {"n_states": len(states), "ring_sizes": {r: float(np.mean([len(R[c][r]) for c in range(t.n_ctrl)]))
                                                   for r in ("in", "r1", "r2")}}
    trials = [(i, c) for i, st in enumerate(states) for c in st["chg"]]
    out["n_trials"] = len(trials)
    D = {}  # (ring,h) -> array [trial, 16]
    UNP = {}
    for ring in RINGS:
        for h in (1, 2, 3):
            ds, un = [], []
            for i, c in trials:
                d, b, o = pair_diffs(states[i], R, c, ring, h)
                ds.append(d)
                un.append(np.sqrt(b.var(ddof=1) + o.var(ddof=1)))
            D[ring, h] = np.array(ds)
            UNP[ring, h] = np.array(un)
    # 1. signal / noise
    sn = {}
    for ring in RINGS:
        for h in (1, 2, 3):
            d = D[ring, h]
            mu = d.mean(1)
            sig_trial = d.std(1, ddof=1)
            sigma = float(np.sqrt((sig_trial ** 2).mean()))
            sig2 = float(np.mean(mu ** 2 - sig_trial ** 2 / d.shape[1]))
            signal = float(np.sqrt(max(sig2, 0.0)))
            row = {"noise_pair": sigma, "noise_unpaired": float(np.sqrt((UNP[ring, h] ** 2).mean())),
                   "signal": signal, "mean_abs_effect16": float(np.abs(mu).mean()),
                   "sr_single": signal / sigma if sigma else 0.0}
            row["pair_gain"] = row["noise_unpaired"] / sigma
            for K in KS:
                row[f"sr_K{K}"] = row["sr_single"] * np.sqrt(K)
                m = d[:, :K].mean(1)
                row[f"frac_dist_K{K}"] = float((np.abs(m) > 2 * sig_trial / np.sqrt(K)).mean())
                # same test on pure noise: shuffle signs of each pair's difference around its mean
                rng = np.random.default_rng(0)
                z = (d - mu[:, None])[:, :K].mean(1)
                row[f"frac_null_K{K}"] = float((np.abs(z) > 2 * sig_trial / np.sqrt(K)).mean())
            row["K_for_sr2"] = float((2 / row["sr_single"]) ** 2) if row["sr_single"] > 0 else float("inf")
            ki = (2 * sig_trial / np.maximum(np.abs(mu), 1e-9)) ** 2
            row["K_median_trial"] = float(np.median(ki))
            sn[f"{ring}|{h}"] = row
    out["signal_noise"] = sn
    # 2. correlation local (K pairs 0..K-1) vs global truth (pairs 8..15)
    cor = {}
    scat = {}
    for h in (1, 2, 3):
        gtruth = D["global", h][:, 8:].mean(1)
        outside = None
        for ring in RINGS:
            for K in KS:
                x = D[ring, h][:, :K].mean(1)
                r = float(np.corrcoef(x, gtruth)[0, 1])
                rs = float(np.corrcoef(x.argsort().argsort(), gtruth.argsort().argsort())[0, 1])
                sg = float((np.sign(x) == np.sign(gtruth)).mean())
                cor[f"{ring}|{h}|{K}"] = {"pearson": r, "spearman": rs, "sign": sg}
        # reliability ceiling of the 8-pair truth
        g = D["global", h]
        var_t = g[:, 8:].mean(1).var() - (g[:, 8:].std(1, ddof=1) ** 2).mean() / 8
        rel = float(max(var_t, 0) / g[:, 8:].mean(1).var())
        cor[f"truth_reliability|{h}"] = rel
        # does the local effect predict the part of the global effect OUTSIDE ring 2?
        for ring in ("r1", "r2"):
            tr_out = np.array([ (D["global", h][j, 8:] - D[ring, h][j, 8:]).mean() for j in range(len(trials))])
            for K in KS:
                x = D[ring, h][:, :K].mean(1)
                cor[f"outside_{ring}|{h}|{K}"] = float(np.corrcoef(x, tr_out)[0, 1])
        scat[str(h)] = {"x_r2_K4": D["r2", h][:, :4].mean(1).tolist(), "x_r2_K8": D["r2", h][:, :8].mean(1).tolist(), "x_in_K8": D["in", h][:, :8].mean(1).tolist(),
                        "g_truth": gtruth.tolist(),
                        "x_global_K8": D["global", h][:, :8].mean(1).tolist()}
    out["correlation"] = cor
    out["scatter"] = scat
    # 3. additivity: joint vs alone, per node, in its own ring
    add = {}
    for kind in ("near", "far"):
        for ring in ("r1", "r2"):
            for h in (1, 2, 3):
                zs, jv, av = [], [], []
                for st in states:
                    nodes = st[kind]
                    for c in nodes:
                        idx = R[c][ring]
                        e, jj, aa = [], [], []
                        for k in range(8):
                            def cum(run):
                                return run["ap"][h][idx].sum() - run["ap"][0][idx].sum()
                            b = cum(st["runs"][("base", k)])
                            j = cum(st["runs"][(kind, k)]) - b
                            a = cum(st["runs"][("one", c, k)]) - b
                            e.append(j - a); jj.append(j); aa.append(a)
                        e = np.array(e)
                        se = e.std(ddof=1) / np.sqrt(8)
                        zs.append(e.mean() / se if se > 0 else 0.0)
                        jv.append(np.mean(jj)); av.append(np.mean(aa))
                zs, jv, av = map(np.array, (zs, jv, av))
                add[f"{kind}|{ring}|{h}"] = {
                    "n": len(zs), "rms_z": float(np.sqrt((zs ** 2).mean())), "mean_z": float(zs.mean()),
                    "r": float(np.corrcoef(jv, av)[0, 1]), "slope": float((jv * av).sum() / (av ** 2).sum()),
                    "mean_abs_alone": float(np.abs(av).mean()), "mean_abs_gap": float(np.abs(jv - av).mean())}
    # union of the 4 nodes: joint vs sum of alone, on the union of ring-1 regions
    for kind in ("near", "far"):
        for ring in ("r1", "r2"):
            for h in (1, 2, 3):
                zs, jv, sv = [], [], []
                for st in states:
                    idx = sorted(set().union(*(R[c][ring] for c in st[kind])))
                    e, jj, ss = [], [], []
                    for k in range(8):
                        def cum(run):
                            return run["ap"][h][idx].sum() - run["ap"][0][idx].sum()
                        b = cum(st["runs"][("base", k)])
                        j = cum(st["runs"][(kind, k)]) - b
                        s = 0.0
                        for c in st[kind]:
                            s += cum(st["runs"][("one", c, k)]) - b
                        e.append(j - s); jj.append(j); ss.append(s)
                    e = np.array(e)
                    se = e.std(ddof=1) / np.sqrt(8)
                    zs.append(e.mean() / se if se > 0 else 0.0)
                    jv.append(np.mean(jj)); sv.append(np.mean(ss))
                jv, sv, zs = map(np.array, (jv, sv, zs))
                add[f"union_{kind}|{ring}|{h}"] = {
                    "n": len(zs), "rms_z": float(np.sqrt((zs ** 2).mean())),
                    "r": float(np.corrcoef(jv, sv)[0, 1]), "slope": float((jv * sv).sum() / (sv ** 2).sum()),
                    "mean_abs_sum": float(np.abs(sv).mean()), "mean_abs_gap": float(np.abs(jv - sv).mean())}
    out["additivity"] = add
    # 4. CPU cost
    run_cpu = np.array([r["cpu"] for st in states for r in st["runs"].values()])
    clone = np.array([c for st in states for c in st["clone_cpu"]])
    step = (run_cpu.mean() - clone.mean()) / 3
    out["cost"] = {"run3_cpu_s": float(run_cpu.mean()), "clone_cpu_s": float(clone.mean()),
                   "step_per_pulse_cpu_s": float(step), "n_runs": int(len(run_cpu))}
    # batching: greedy colouring, nodes in a batch have disjoint ring regions and >= 5 hops apart
    hd = [hop_dist(t, c) for c in range(t.n_ctrl)]
    batches = {}
    for ring in ("r1", "r2"):
        for gap in (1, 3, 5):
            left = list(range(t.n_ctrl))
            nb = 0
            while left:
                used, pick = set(), []
                for c in left:
                    if set(R[c][ring]) & used or any(hd[c][p] < gap for p in pick):
                        continue
                    pick.append(c); used |= set(R[c][ring])
                left = [c for c in left if c not in pick]
                nb += 1
            batches[f"{ring}|gap{gap}"] = nb
    out["cost"]["batches"] = batches
    RESULT.write_text(json.dumps(out, indent=1))
    report(out)


def report(o):
    sn = o["signal_noise"]
    print("ring sizes", o["ring_sizes"], "trials", o["n_trials"])
    print("\nring h | noise_pair noise_unp gain | signal | s/r(K=1) | s/r K=2,4,8 | frac_dist K1,2,4,8 | null K1.. | K for s/r2 | K med trial")
    for ring in RINGS:
        for h in (1, 2, 3):
            r = sn[f"{ring}|{h}"]
            print(f"{ring:6s}{h} | {r['noise_pair']:8.0f} {r['noise_unpaired']:8.0f} {r['pair_gain']:.2f} | {r['signal']:7.0f} | "
                  f"{r['sr_single']:.2f} | {r['sr_K2']:.2f} {r['sr_K4']:.2f} {r['sr_K8']:.2f} | "
                  + " ".join(f"{r[f'frac_dist_K{k}']:.2f}" for k in KS) + " | "
                  + " ".join(f"{r[f'frac_null_K{k}']:.2f}" for k in KS)
                  + f" | {r['K_for_sr2']:.1f} | {r['K_median_trial']:.1f}  (mean|eff|16={r['mean_abs_effect16']:.0f})")
    print("\ncorrelation local(K) vs global truth")
    c = o["correlation"]
    for h in (1, 2, 3):
        print(f"h={h} truth reliability {c[f'truth_reliability|{h}']:.2f}")
        for ring in RINGS:
            print("  ", ring, " ".join(f"K{K}: r={c[f'{ring}|{h}|{K}']['pearson']:.2f} rho={c[f'{ring}|{h}|{K}']['spearman']:.2f} sg={c[f'{ring}|{h}|{K}']['sign']:.2f}" for K in KS))
        for ring in ("r1", "r2"):
            print("   outside", ring, " ".join(f"K{K}:{c[f'outside_{ring}|{h}|{K}']:.2f}" for K in KS))
    print("\nadditivity")
    for k, v in o["additivity"].items():
        print(k, {a: round(b, 2) for a, b in v.items()})
    print("\ncost", o["cost"])


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = json.loads(RESULT.read_text())
    sn = o["signal_noise"]
    cols = {"in": "#6a8caf", "r1": "#2a9d8f", "r2": "#e9a23b", "global": "#9a2d2d"}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    Ks = np.arange(1, 17)
    for ax, h in zip(axs, (1, 2, 3)):
        for ring in RINGS:
            sr = sn[f"{ring}|{h}"]["sr_single"]
            ax.plot(Ks, sr * np.sqrt(Ks), color=cols[ring], lw=2, label=RING_LABEL[ring])
        ax.axhline(2, color="#444", ls="--", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.set_title(f"{h} pulso{'s' if h > 1 else ''}")
        ax.set_xlabel("pares de futuros K")
        ax.grid(alpha=.25)
    axs[0].set_ylabel("señal / ruido")
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Señal/ruido del cambio de ±5 s según el anillo y los pares con semillas comunes", fontsize=10)
    fig.tight_layout()
    fig.savefig(IMG / "06-merito-senal-ruido.png", dpi=130)
    fig2, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, h in zip(axs, (1, 2, 3)):
        s = o["scatter"][str(h)]
        x, g = np.array(s["x_in_K8"]), np.array(s["g_truth"])
        ax.scatter(x, g, s=14, color="#2a9d8f", alpha=.7)
        r = o["correlation"][f"in|{h}|8"]["pearson"]
        ax.set_title(f"{h} pulso{'s' if h > 1 else ''}: r = {r:.2f}")
        ax.axhline(0, color="#999", lw=.6); ax.axvline(0, color="#999", lw=.6)
        ax.set_xlabel("mérito local (accesos entrantes, K = 8) [veh·s]")
        ax.set_ylabel("efecto global (8 pares distintos) [veh·s]")
        ax.grid(alpha=.25)
    fig2.suptitle("El mérito local contra el efecto global medido con otros futuros", fontsize=10)
    fig2.tight_layout()
    fig2.savefig(IMG / "06-merito-local-vs-global.png", dpi=130)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plots":
        plots()
    else:
        main()
