"""Unbiasedness check of the VR study against the independent long analog production runs.

z = (VR estimate - production analog) / combined sigma, for every method and observable.
Under the hypothesis of no bias the z are ~N(0,1).  Output: results/vr/z_vs_production.json
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    t = json.loads((ROOT / "results/vr/vr_study.json").read_text())
    out = {}
    allz = []
    for conf in ("none", "S19", "S31"):
        p = json.loads((ROOT / f"results/task1/prod_{conf}.json").read_text())
        lab = p["act_labels"]
        i1, i2 = lab.index("56Fe(n,p)56Mn"), lab.index("58Fe(n,g)59Fe")
        ref = {"T_TL": (p["scalars"]["T_capture_TL"]["mean"], p["scalars"]["T_capture_TL"]["sem"]),
               "D_EV": (p["scalars"]["D_counts_EV"]["mean"], p["scalars"]["D_counts_EV"]["sem"]),
               "Fe56np_bin9": (p["act_TL"]["mean"][i1][-1], p["act_TL"]["sem"][i1][-1]),
               "Fe58ng_bin9": (p["act_TL"]["mean"][i2][-1], p["act_TL"]["sem"][i2][-1])}
        rows = {}
        for r in (r for r in t if r["config"] == conf):
            rows[r["method"]] = {k: (r["obs"][k]["mean"] - ref[k][0]) / np.hypot(r["obs"][k]["sem"], ref[k][1])
                                 for k in ref}
        z = np.array([v for d in rows.values() for v in d.values()])
        allz.extend(z.tolist())
        out[conf] = {"z": rows, "mean": float(z.mean()), "sd": float(z.std(ddof=1)), "max_abs": float(abs(z).max())}
        print(f"{conf}: mean z {z.mean():+.2f}, sd {z.std(ddof=1):.2f}, max |z| {abs(z).max():.2f} (n={len(z)})")
    allz = np.array(allz)
    out["all"] = {"mean": float(allz.mean()), "sd": float(allz.std(ddof=1)), "n": int(len(allz)),
                  "frac_abs_gt_2": float((abs(allz) > 2).mean()), "frac_abs_gt_3": float((abs(allz) > 3).mean())}
    print(out["all"])
    (ROOT / "results/vr/z_vs_production.json").write_text(json.dumps(out, indent=1))
