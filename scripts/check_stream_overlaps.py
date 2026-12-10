"""Final audit (P1-03, D-014): check that no two runs share random-number sub-streams.

History g of a run uses the sub-stream starting at skip(seed, g * 2^24) of the 63-bit LCG
(period 2^63), so only 2^39 sub-streams are distinct and global indices act modulo 2^39.
Two runs with the same seed are independent (under the usual RNG-quality assumption) iff their
windows [offset, offset + N) do not overlap modulo 2^39 AND no history draws more than 2^24
numbers (measured by scripts/audit_instrumented_reruns.py).
Stream offsets: read from the result files when recorded (task1, convergence), otherwise
reconstructed from the generating scripts (run_vr_study, run_sensitivity, run_neuromc,
check_neuromc_T) -- the reconstruction assumes the archived scripts are those that were run.
Usage: python scripts/check_stream_overlaps.py  ->  results/audit/stream_overlaps.json
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = 10_000_000_000
M = 2 ** 39
SEED = 20261210


def runs():
    out = []
    for f in sorted(glob.glob(str(ROOT / "results/task1/*.json"))):
        if "summary" in f:
            continue
        d = json.loads(Path(f).read_text())
        out.append((Path(f).stem, d["config"]["stream_offset"], d["N"], d["config"]["seed"], "recorded"))
    d = json.loads((ROOT / "results/convergence/convergence_S19.json").read_text())
    out.append(("convergence_S19", d["config"]["stream_offset"], d["N"], d["config"]["seed"], "recorded"))
    for k, row in enumerate(json.loads((ROOT / "results/vr/vr_study.json").read_text()), start=1):
        out.append((f"vr_{row['config']}_{row['method']}", (200 + k) * B, row["N"], SEED, "reconstructed"))
    for k, row in enumerate(json.loads((ROOT / "results/sensitivity/sensitivity.json").read_text()), start=1):
        out.append((f"sens_{row['config']}_{row['variant']}", (400 + k) * B, row["N"], SEED, "reconstructed"))
    nm = json.loads((ROOT / "results/neuromc/neuromc.json").read_text())
    out += [("nm_train", 600 * B, nm["D_counts"]["training"]["N"], SEED, "reconstructed"),
            ("nm_analog", 601 * B, nm["D_counts"]["analog"]["N"], SEED, "reconstructed"),
            ("nm_sector", 602 * B, nm["D_counts"]["sector_bias"]["N"], SEED, "reconstructed"),
            ("nm_learned_D", 610 * B, nm["D_counts"]["learned"]["N"], SEED, "reconstructed"),
            ("nm_learned_T", 620 * B, nm["T_capture"]["learned"]["N"], SEED, "reconstructed")]
    for k, row in enumerate(json.loads((ROOT / "results/neuromc/check_T_replicas.json").read_text())):
        out.append((f"checkT_{row['run']}", (800 + k) * B, row["N"], SEED, "reconstructed"))
    est = ROOT / "results/audit/estimator_check.json"
    if est.exists():
        for name, row in json.loads(est.read_text()).items():
            out.append((f"audit_{name}", row["stream_offset"], row["N"], SEED, "recorded"))
    return out


def overlap(a, b):
    d = (b[1] - a[1]) % M
    return d < a[2] or (a[1] - b[1]) % M < b[2]


def main():
    rs = runs()
    w = [(n, off % M, N, seed, src) for (n, off, N, seed, src) in rs]
    pairs = [(w[i][0], w[j][0]) for i in range(len(w)) for j in range(i + 1, len(w))
             if w[i][3] == w[j][3] and overlap(w[i], w[j])]
    res = {"n_runs": len(w), "n_substreams": M, "n_wrapped_offsets": sum(1 for r in rs if r[1] + r[2] > M),
           "overlapping_pairs": pairs,
           "runs": [{"run": n, "offset": off, "N": N, "start_mod_2^39": s, "offset_source": src}
                    for (n, off, N, seed, src), (_, s, _, _, _) in zip(rs, w)]}
    (ROOT / "results/audit").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/audit/stream_overlaps.json").write_text(json.dumps(res, indent=1))
    print(f"{len(w)} runs checked, {res['n_wrapped_offsets']} with global indices beyond 2^39, "
          f"{len(pairs)} overlapping pairs: {pairs}")
    return 1 if pairs else 0


if __name__ == "__main__":
    sys.exit(main())
