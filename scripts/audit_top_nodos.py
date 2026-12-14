#!/usr/bin/env python3
"""Top-25 nodes by delay (Webster, c0, seeds 3001-3003) with kind and metric coordinates.

Companion of docs/revision-realismo-2026-12.md. Reuses scripts/diag_demora.py (same
episode and instrumentation) but lists 25 nodes instead of 10 and keeps the
exact node position (metres from the city origin).

    systemd-run --user --scope -p CPUQuota=200% -p MemoryMax=8G -- \
        .venv/bin/python scripts/audit_top_nodos.py --out results/audit-top-nodos.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DIAG_TOP_N", "25")   # read by the workers when they import diag_demora
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_demora as D                                            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/audit-top-nodos.json")
    ap.add_argument("--seeds", default="3001,3002,3003")
    ap.add_argument("--processes", type=int, default=2)
    a = ap.parse_args()
    webster = json.loads(D.WEBSTER_JSON.read_text())["webster_greens"]
    jobs = [{"sc": "c0", "seed": int(s), "name": "webster", "plan": webster, "detail": True}
            for s in a.seeds.split(",")]
    with ProcessPoolExecutor(a.processes) as ex:
        res = list(ex.map(D.run_job, jobs, chunksize=1))
    out = [{"seed": r["seed"], "top_nodes": r["top_nodes"], "network_delay_s": r["network_delay_s"],
            "entry_wait_s": r["entry_wait_s"], "win": r["win"]} for r in res]
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print("written", a.out)


if __name__ == "__main__":
    main()
