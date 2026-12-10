"""NeuroMC experiment: learned source proposal vs analog vs hand-made bias.

Observable: D counts (and T capture) in the configuration WITHOUT sphere.
Protocol (all on disjoint random-number streams):
  1. training: N_train analog histories with recorded (E0, phi0, score);
  2. model selection + fit (validation fold inside the training data);
  3. test: N_test NEW histories sampled from the learned q (weights p/q);
  4. references: analog run and hand-made sector-bias run (independent streams).
FOM_test  = 1/(R^2 T_test);  FOM_total = 1/(R^2 (T_train + T_fit + T_test)).
Output: results/neuromc/neuromc.json, .md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuromc.simulation import RunConfig, simulate  # noqa: E402
from neuromc.neuromc_ml import select_and_fit, E_EDGES, N_PHI  # noqa: E402
from neuromc.variance_reduction import table_source_bias, sector_source_bias  # noqa: E402

BLOCK = 10_000_000_000


def stats_of(r, key):
    s = r["scalars"][key]
    return {"mean": s["mean"], "sem": s["sem"], "rel": s["rel"], "time_s": r["time_s"], "N": r["N"],
            "fom": 1.0 / (s["rel"] ** 2 * r["time_s"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3_000_000)
    ap.add_argument("--n-test", type=int, default=20_000_000)
    ap.add_argument("--n-ref", type=int, default=20_000_000)
    a = ap.parse_args()
    out = ROOT / "results" / "neuromc"
    out.mkdir(parents=True, exist_ok=True)
    report = {"protocol": __doc__}
    # 1. training data (analog, recorded)
    rt = simulate(RunConfig(sphere="none", n_hist=a.n_train, record=True, stream_offset=600 * BLOCK))
    rec = rt["_rec"]
    T_train = rt["time_s"]
    E0, phi0 = rec[:, 0], rec[:, 1]
    phi_edges = np.linspace(0, 2 * np.pi, N_PHI + 1)
    # analog reference (independent)
    ra = simulate(RunConfig(sphere="none", n_hist=a.n_ref, stream_offset=601 * BLOCK))
    # hand-made classical bias (independent)
    rs = simulate(RunConfig(sphere="none", n_hist=a.n_ref, stream_offset=602 * BLOCK,
                            source_bias=sector_source_bias(-75.0, -15.0, beta=0.6)))
    for obs, col, key, off in (("D_counts", 4, "D_counts_EV", 610), ("T_capture", 5, "T_capture_TL", 620)):
        y = rec[:, col]
        q, m2, info = select_and_fit(E0, phi0, y, seed=1)
        sb = table_source_bias(E_EDGES, phi_edges, q)
        p = sb["p"] / sb["p"].sum()
        rl = simulate(RunConfig(sphere="none", n_hist=a.n_test, source_bias=sb, stream_offset=off * BLOCK))
        L = stats_of(rl, key)
        A = stats_of(ra, key)
        S = stats_of(rs, key)
        T_total = T_train + info["fit_time_s"] + L["time_s"]
        L["fom_total_incl_training"] = 1.0 / (L["rel"] ** 2 * T_total)
        z_learned = (L["mean"] - A["mean"]) / np.hypot(L["sem"], A["sem"])
        z_sector = (S["mean"] - A["mean"]) / np.hypot(S["sem"], A["sem"])
        report[obs] = {
            "training": {"N": a.n_train, "time_s": T_train, **{k: v for k, v in info.items() if k != "grid"}},
            "model_selection_grid": info["grid"],
            "learned": L, "analog": A, "sector_bias": S,
            "gain_FOM_test_vs_analog": L["fom"] / A["fom"],
            "gain_FOM_total_vs_analog": L["fom_total_incl_training"] / A["fom"],
            "gain_FOM_sector_vs_analog": S["fom"] / A["fom"],
            "z_learned_vs_analog": z_learned, "z_sector_vs_analog": z_sector,
            "max_weight": float((p / q).max()), "min_weight": float((p / q).min()),
            "q_table": q.tolist(), "m2_table": m2.tolist(),
        }
        print(f"{obs}: analog {A['mean']:.4e}±{A['sem']:.1e} FOM {A['fom']:.3g} | sector {S['mean']:.4e}±{S['sem']:.1e} "
              f"FOM {S['fom']:.3g} | learned {L['mean']:.4e}±{L['sem']:.1e} FOM_test {L['fom']:.3g} "
              f"FOM_total {L['fom_total_incl_training']:.3g} | z_learned {z_learned:.2f} | "
              f"pred var ratio {info['predicted_variance_ratio']:.3f} best {info['best']}", flush=True)
    (out / "neuromc.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
