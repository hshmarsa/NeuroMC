"""Follow-up of the NeuroMC T-capture z-score: replicate the learned proposal and the analog
estimate on NEW independent stream blocks and report mean, sem, VOV.

A genuine bias would reproduce; a heavy-tail fluctuation would not.
Output: results/neuromc/check_T_replicas.json
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuromc.simulation import RunConfig, simulate  # noqa: E402
from neuromc.neuromc_ml import E_EDGES, N_PHI  # noqa: E402
from neuromc.variance_reduction import table_source_bias  # noqa: E402

BLOCK = 10_000_000_000

if __name__ == "__main__":
    nm = json.loads((ROOT / "results/neuromc/neuromc.json").read_text())
    q = np.array(nm["T_capture"]["q_table"])
    sb = table_source_bias(E_EDGES, np.linspace(0, 2 * np.pi, N_PHI + 1), q)
    rows = []
    for k, (name, kw) in enumerate([("learned_rep1", {"source_bias": sb}), ("learned_rep2", {"source_bias": sb}),
                                    ("learned_rep3", {"source_bias": sb}), ("analog_rep1", {}),
                                    ("analog_rep2", {})]):
        r = simulate(RunConfig(sphere="none", n_hist=40_000_000, stream_offset=(800 + k) * BLOCK, **kw))
        s = r["scalars"]["T_capture_TL"]
        rows.append({"run": name, "N": r["N"], "mean": s["mean"], "sem": s["sem"], "rel": s["rel"],
                     "vov": s["vov"], "time_s": r["time_s"]})
        print(f"{name}: T = {s['mean']:.4e} +- {s['sem']:.1e} (R={s['rel']:.3f}, VOV={s['vov']:.3f}, t={r['time_s']:.0f}s)",
              flush=True)
    prod = json.loads((ROOT / "results/task1/prod_none.json").read_text())["scalars"]["T_capture_TL"]
    for row in rows:
        row["z_vs_prod"] = (row["mean"] - prod["mean"]) / np.hypot(row["sem"], prod["sem"])
        print(row["run"], f"z vs prod analog (1e8): {row['z_vs_prod']:+.2f}")
    (ROOT / "results/neuromc/check_T_replicas.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
