"""High-precision estimates of the D counts and iron profiles with the best validated
variance-reduction set-up (geometric splitting r = 1.5/cm in the hatch + implicit capture).

These runs complement (do not replace) the analog reference results: both are reported,
and their agreement is a further unbiasedness check.
Usage: python scripts/run_best_estimates.py [--n 10000000]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuromc.simulation import RunConfig, simulate, save_result  # noqa: E402
from neuromc.variance_reduction import hatch_importance  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000_000)
    a = ap.parse_args()
    out = ROOT / "results" / "task1"
    ix, iv = hatch_importance(ratio_per_cm=1.5)
    for k, conf in enumerate(("none", "S31")):
        cfg = RunConfig(sphere=conf, n_hist=a.n, splitting=True, imp_x=ix, imp_val=iv, implicit_capture=True,
                        stream_offset=(700 + k) * 10_000_000_000, label=f"best_{conf}")
        r = simulate(cfg)
        save_result(r, out / f"best_{conf}.json")
        p = __import__("json").loads((out / f"prod_{conf}.json").read_text())
        d, d0 = r["scalars"]["D_counts_EV"], p["scalars"]["D_counts_EV"]
        z = (d["mean"] - d0["mean"]) / np.hypot(d["sem"], d0["sem"])
        print(f"{conf}: D = {d['mean']:.4e} +- {d['sem']:.1e} (R={d['rel']:.4f}, T={r['time_s']:.0f}s) "
              f"vs analog {d0['mean']:.4e} +- {d0['sem']:.1e}: z = {z:+.2f}; lost={r['diag']['lost']}, "
              f"bank overflow={r['diag']['bank_overflow']}", flush=True)
