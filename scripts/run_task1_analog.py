"""Task 1 (a, b, c) with the ANALOG reference model, all five configurations.

Usage:
  python scripts/run_task1_analog.py --n 1000000 --tag pilot
  python scripts/run_task1_analog.py --n-none 60000000 --n-sphere 20000000 --tag prod
  python scripts/run_task1_analog.py --n 10000000 --no-sample --tag nosample
Each configuration uses a disjoint block of history indices (stream_offset), so
the runs are statistically independent.  Results: results/task1/<tag>_<config>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuromc.simulation import RunConfig, simulate, save_result  # noqa: E402

CONFIGS = ["none", "S5", "S10", "S19", "S31"]
OFFSET_BLOCK = 10_000_000_000      # 1e10 histories per block
STREAM_BASE = {"pilot": 1, "prod": 11, "nosample": 21, "nosample_pilot": 31}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--n-none", type=int, default=None)
    ap.add_argument("--n-sphere", type=int, default=None)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--no-sample", action="store_true")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    a = ap.parse_args()
    out = ROOT / "results" / "task1"
    out.mkdir(parents=True, exist_ok=True)
    base = STREAM_BASE.get(a.tag, 41)
    rows = []
    for k, c in enumerate(a.configs.split(",")):
        n = a.n or (a.n_none if c == "none" else a.n_sphere)
        cfg = RunConfig(sphere=c, n_hist=n, target_radius=0.0 if a.no_sample else 0.05,
                        stream_offset=(base + CONFIGS.index(c)) * OFFSET_BLOCK, label=f"{a.tag}_{c}")
        r = simulate(cfg)
        save_result(r, out / f"{a.tag}_{c}.json")
        s = r["scalars"]
        rows.append((c, n, r["time_s"], s["T_capture_TL"], s["T_capture_COL"], s["T_capture_AN"],
                     s["D_counts_EV"], s["D_counts_AN"]))
        print(f"{c:5s} N={n:.2e} t={r['time_s']:.1f}s "
              f"T_TL={s['T_capture_TL']['mean']:.4e}({s['T_capture_TL']['rel']:.3f}) "
              f"T_COL={s['T_capture_COL']['mean']:.4e}({s['T_capture_COL']['rel']:.3f}) "
              f"T_AN={s['T_capture_AN']['mean']:.4e}({s['T_capture_AN']['rel']:.3f}) "
              f"D_EV={s['D_counts_EV']['mean']:.4e}({s['D_counts_EV']['rel']:.3f}) "
              f"lost={r['diag']['lost']:.0f}", flush=True)
    (out / f"{a.tag}_summary.json").write_text(json.dumps(
        [{"config": c, "N": n, "time_s": t, "T_TL": tl, "T_COL": tc, "T_AN": ta, "D_EV": de, "D_AN": da}
         for (c, n, t, tl, tc, ta, de, da) in rows], indent=1))


if __name__ == "__main__":
    main()
