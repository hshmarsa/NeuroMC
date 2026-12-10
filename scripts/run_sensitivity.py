"""Sensitivity of the official observables to the modelling choices (DECISION_LOG.md).

Each variant changes ONE assumption with respect to the reference model and is
run on an independent stream block for configurations 'none', 'S19' and 'S31'.
Variants:
  ref            reference model (D-001...D-015)
  rT_0.025/0.10  target radius 0.025 / 0.10 cm instead of 0.05 cm        (D-001)
  lab_iso        lab-isotropic directions (energy from CM law)          (D-003)
  bpe_0.95/1.05  borated-PE density 0.95 / 1.05 g/cm3 instead of 1.00    (D-009)
  no_cd_hatch    no Cd sheet on the inner face of the hatch             (D-010)
  no_freegas     target at rest at all energies (no thermal motion)      (D-008)
Output: results/sensitivity/sensitivity.json and .md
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

BLOCK = 10_000_000_000
VARIANTS = {
    "ref": {},
    "rT_0.025": {"target_radius": 0.025},
    "rT_0.10": {"target_radius": 0.10},
    "lab_iso": {"lab_isotropic": True},
    "bpe_0.95": {"bpe_density": 0.95},
    "bpe_1.05": {"bpe_density": 1.05},
    "no_cd_hatch": {"cd_on_hatch": False},
    "no_freegas": {"e_freegas_kT": 0.0},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000_000)
    a = ap.parse_args()
    out = ROOT / "results" / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    table = []
    k = 0
    for conf in ("none", "S19", "S31"):
        for name, kw in VARIANTS.items():
            k += 1
            n = a.n * (3 if conf == "none" else 1)
            cfg = RunConfig(sphere=conf, n_hist=n, stream_offset=(400 + k) * BLOCK, label=f"sens_{conf}_{name}", **kw)
            r = simulate(cfg)
            s = r["scalars"]
            row = {"config": conf, "variant": name, "N": n, "time_s": r["time_s"],
                   "T": [s["T_capture_TL"]["mean"], s["T_capture_TL"]["sem"]],
                   "D": [s["D_counts_EV"]["mean"], s["D_counts_EV"]["sem"]],
                   "Fe55_bin0": [r["act_TL"]["mean"][0][0], r["act_TL"]["sem"][0][0]],
                   "leak": [s["leakage_weight"]["mean"], s["leakage_weight"]["sem"]]}
            table.append(row)
            print(f"{conf:4s} {name:12s} T={row['T'][0]:.4e}±{row['T'][1]:.1e} D={row['D'][0]:.4e}±{row['D'][1]:.1e} "
                  f"Fe55(bin0)={row['Fe55_bin0'][0]:.3e}", flush=True)
    for row in table:
        ref = next(t for t in table if t["config"] == row["config"] and t["variant"] == "ref")
        for q in ("T", "D", "Fe55_bin0"):
            m, s = row[q]
            m0, s0 = ref[q]
            row[q + "_ratio"] = [m / m0, (m / m0) * np.hypot(s / m, s0 / m0)] if m0 > 0 and m > 0 else [np.nan, np.nan]
    (out / "sensitivity.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    lines = ["| config | variant | N | T/T_ref | D/D_ref | Fe-55 prod. (1st cm)/ref |", "|---|---|---|---|---|---|"]
    for row in table:
        f = lambda q: f"{row[q + '_ratio'][0]:.3f} ± {row[q + '_ratio'][1]:.3f}"
        lines.append(f"| {row['config']} | {row['variant']} | {row['N']:.0e} | {f('T')} | {f('D')} | {f('Fe55_bin0')} |")
    (out / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
