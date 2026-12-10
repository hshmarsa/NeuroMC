"""Final audit (P1-05, D-013): are the track-length (TL) and collision (COL) capture estimators
consistent when implicit capture (+ splitting) is active?

Trigger: in the archived high-precision D run best_none (split r=1.5 + implicit capture, 1e7
histories) the T-capture estimates TL and COL differ by -39 % with a paired batch-means z = -3.2
(T capture is NOT an observable of that run; official T results come from the analog runs).
This script runs NEW, independent histories (stream blocks below 1e10, unused by any archived run,
checked by scripts/check_stream_overlaps.py) and compares TL and COL with a PAIRED test on
independent batches (same histories => the independent-runs formula would be wrong), and both
with the archived analog production value.
Usage: python scripts/audit_estimator_check.py  ->  results/audit/estimator_check.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuromc.simulation import RunConfig, simulate  # noqa: E402
from neuromc.variance_reduction import hatch_importance  # noqa: E402

RUNS = {
    "implicit_none": dict(sphere="none", n_hist=100_000_000, implicit_capture=True, stream_offset=100_000_000),
    "split1.5_implicit_none": dict(sphere="none", n_hist=20_000_000, implicit_capture=True, splitting=True,
                                   stream_offset=300_000_000),
}


def paired(r, i, j):
    n = np.array(r["batch"]["n"], float)
    S1 = np.array(r["batch"]["S1"])
    bm = S1 / n[:, None]
    d = bm[:, i] - bm[:, j]
    md = (S1[:, i].sum() - S1[:, j].sum()) / n.sum()
    se = d.std(ddof=1) / np.sqrt(len(n))
    return md, se


def main():
    out_dir = ROOT / "results" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    prod = json.loads((ROOT / "results/task1/prod_none.json").read_text())["scalars"]
    ix, iv = hatch_importance(1.5)
    rows = {}
    for name, kw in RUNS.items():
        if kw.get("splitting"):
            kw = dict(kw, imp_x=ix, imp_val=iv)
        r = simulate(RunConfig(n_batch=200, label=f"audit_{name}", **kw))
        s = r["scalars"]
        md, se = paired(r, 0, 1)
        row = {"N": r["N"], "stream_offset": kw["stream_offset"], "n_batch": 200,
               "TL": [s["T_capture_TL"]["mean"], s["T_capture_TL"]["sem"], s["T_capture_TL"]["vov"]],
               "COL": [s["T_capture_COL"]["mean"], s["T_capture_COL"]["sem"], s["T_capture_COL"]["vov"]],
               "TL_minus_COL_rel": md / s["T_capture_TL"]["mean"], "z_paired_TL_COL": md / se}
        for k, key in (("TL", "T_capture_TL"), ("COL", "T_capture_COL")):
            m, e = s[key]["mean"], s[key]["sem"]
            row[f"z_{k}_vs_prod_analog_same_estimator"] = (m - prod[key]["mean"]) / np.hypot(e, prod[key]["sem"])
        row["diag"] = r["diag"]
        rows[name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != "diag"}), flush=True)
    (out_dir / "estimator_check.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
