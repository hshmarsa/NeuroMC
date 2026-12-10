"""Phase E: efficiency of classical variance-reduction methods (FOM = 1/(R^2 T)).

Each method is run on an independent stream block; FOM is computed for
  * T capture (track-length)  - configurations 'none' and 'S19'
  * D counts (expected value) - configurations 'none' and 'S31'
  * Fe activation, deepest bin (54 < x < 55 cm): 56Fe(n,p) [fast] and 58Fe(n,g) [slow]
Unbiasedness is checked against the analog reference (difference / combined sigma).
Usage: python scripts/run_vr_study.py [--scale 1.0]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuromc.simulation import RunConfig, simulate  # noqa: E402
from neuromc.variance_reduction import hatch_importance, sector_source_bias  # noqa: E402

BLOCK = 10_000_000_000


def methods():
    out = {"analog": {}}
    out["implicit"] = {"implicit_capture": True}
    for r in (1.3, 1.5, 1.8):
        ix, iv = hatch_importance(ratio_per_cm=r)
        out[f"split_r{r}"] = {"splitting": True, "imp_x": ix, "imp_val": iv}
    ix, iv = hatch_importance(ratio_per_cm=1.5)
    out["split_r1.5+implicit"] = {"splitting": True, "imp_x": ix, "imp_val": iv, "implicit_capture": True}
    sb = sector_source_bias(-75.0, -15.0, beta=0.6)
    out["srcbias_sector"] = {"source_bias": sb}
    out["srcbias_sector+split_r1.5"] = {"source_bias": sb, "splitting": True, "imp_x": ix, "imp_val": iv}
    return out


def observables(r):
    s = r["scalars"]
    act_m = np.array(r["act_TL"]["mean"])
    act_s = np.array(r["act_TL"]["sem"])
    lab = r["act_labels"]
    i_np = lab.index("56Fe(n,p)56Mn")
    i_ng = lab.index("58Fe(n,g)59Fe")
    o = {"T_TL": (s["T_capture_TL"]["mean"], s["T_capture_TL"]["sem"]),
         "D_EV": (s["D_counts_EV"]["mean"], s["D_counts_EV"]["sem"]),
         "Fe56np_bin9": (act_m[i_np, -1], act_s[i_np, -1]),
         "Fe58ng_bin9": (act_m[i_ng, -1], act_s[i_ng, -1])}
    return {k: {"mean": float(m), "sem": float(e), "rel": float(e / m) if m > 0 else float("inf"),
                "fom": float(1.0 / ((e / m) ** 2 * r["time_s"])) if m > 0 and e > 0 else 0.0}
            for k, (m, e) in o.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    out = ROOT / "results" / "vr"
    out.mkdir(parents=True, exist_ok=True)
    table = []
    base_n = {"none": 20_000_000, "S19": 6_000_000, "S31": 6_000_000}
    k = 0
    for conf in ("none", "S19", "S31"):
        for name, kw in methods().items():
            k += 1
            n = int(base_n[conf] * a.scale * (0.1 if "split" in name else 1.0))
            cfg = RunConfig(sphere=conf, n_hist=n, stream_offset=(200 + k) * BLOCK, label=f"vr_{conf}_{name}", **kw)
            r = simulate(cfg)
            obs = observables(r)
            row = {"config": conf, "method": name, "N": n, "time_s": r["time_s"], "obs": obs,
                   "diag": r["diag"]}
            table.append(row)
            print(f"{conf:4s} {name:26s} N={n:.1e} t={r['time_s']:6.1f}s " +
                  " ".join(f"{q}:R={v['rel']:.3f},FOM={v['fom']:.3g}" for q, v in obs.items()), flush=True)
    # unbiasedness w.r.t. analog
    for row in table:
        ref = next(t for t in table if t["config"] == row["config"] and t["method"] == "analog")
        row["z_vs_analog"] = {q: (row["obs"][q]["mean"] - ref["obs"][q]["mean"]) /
                              max(np.hypot(row["obs"][q]["sem"], ref["obs"][q]["sem"]), 1e-300)
                              for q in row["obs"]}
    (out / "vr_study.json").write_text(json.dumps(table, indent=1))
    lines = ["| config | method | N | T (s) | T_TL R | T_TL FOM | D_EV R | D_EV FOM | Fe56(n,p) bin9 FOM | "
             "Fe58(n,g) bin9 FOM | max abs z vs analog |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in table:
        o = row["obs"]
        z = max(abs(v) for v in row["z_vs_analog"].values())
        lines.append(f"| {row['config']} | {row['method']} | {row['N']:.1e} | {row['time_s']:.1f} | "
                     f"{o['T_TL']['rel']:.3f} | {o['T_TL']['fom']:.3g} | {o['D_EV']['rel']:.3f} | "
                     f"{o['D_EV']['fom']:.3g} | {o['Fe56np_bin9']['fom']:.3g} | {o['Fe58ng_bin9']['fom']:.3g} | {z:.2f} |")
    (out / "vr_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
