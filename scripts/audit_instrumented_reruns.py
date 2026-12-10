"""Final audit (P1-03, P1-06): instrumented re-runs of selected archived V1 runs.

Purpose (diagnostic only, archived results are NOT replaced):
  1. measure the random numbers drawn per history (all progeny included), which V1 did not
     record, for the official runs and the most splitting-intensive VR runs;
  2. check that the current kernel on the current machine reproduces the archived histories
     (identical integer diagnostics, tallies equal to round-off).
Each run uses exactly the archived configuration and stream block (offsets reconstructed from
scripts/run_task1_analog.py, run_best_estimates.py and run_vr_study.py).
Timings of these re-runs are NOT used in any FOM (different machine).
Usage: python scripts/audit_instrumented_reruns.py  ->  results/audit/instrumented_reruns.json
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from neuromc.simulation import RunConfig, simulate  # noqa: E402
from neuromc.variance_reduction import hatch_importance  # noqa: E402
from neuromc import transport as tr  # noqa: E402
import run_vr_study  # noqa: E402

B = 10_000_000_000
INT_DIAG = ("collisions", "segments", "splits", "roulette_kills", "multi_D_entries", "lost", "bank_overflow")


def task1_runs():
    out = []
    for k, c in enumerate(["none", "S5", "S10", "S19", "S31"]):
        ref = json.loads((ROOT / f"results/task1/prod_{c}.json").read_text())
        cfg = RunConfig(sphere=c, n_hist=ref["N"], stream_offset=(11 + k) * B, label=f"prod_{c}")
        assert cfg.stream_offset == ref["config"]["stream_offset"]
        out.append((f"prod_{c}", cfg, ref["scalars"], ref["diag"]))
    ix, iv = hatch_importance(1.5)
    for k, c in enumerate(("none", "S31")):
        ref = json.loads((ROOT / f"results/task1/best_{c}.json").read_text())
        cfg = RunConfig(sphere=c, n_hist=ref["N"], splitting=True, imp_x=ix, imp_val=iv, implicit_capture=True,
                        stream_offset=(700 + k) * B, label=f"best_{c}")
        assert cfg.stream_offset == ref["config"]["stream_offset"]
        out.append((f"best_{c}", cfg, ref["scalars"], ref["diag"]))
    return out


def vr_runs(selected=("split_r1.8", "split_r1.5+implicit")):
    table = json.loads((ROOT / "results/vr/vr_study.json").read_text())
    out, k = [], 0
    for conf in ("none", "S19", "S31"):
        for name, kw in run_vr_study.methods().items():
            k += 1
            row = table[k - 1]
            assert row["config"] == conf and row["method"] == name
            if name in selected:
                cfg = RunConfig(sphere=conf, n_hist=row["N"], stream_offset=(200 + k) * B,
                                label=f"vr_{conf}_{name}", **kw)
                out.append((f"vr_{conf}_{name}", cfg, row["obs"], row["diag"]))
    return out


def compare(name, r, ref_scalars, ref_diag):
    res = {"int_diag_identical": all(r["diag"][k] == ref_diag.get(k, r["diag"][k]) for k in INT_DIAG
                                     if k in ref_diag)}
    worst = 0.0
    if name.startswith("vr_"):
        obs = run_vr_study.observables(r)
        for q, d in ref_scalars.items():
            for s in ("mean", "sem"):
                x, y = d[s], obs[q][s]
                worst = max(worst, abs(x - y) / abs(x) if x else abs(y))
    else:
        for q, d in ref_scalars.items():
            for s in ("mean", "sem"):
                x, y = d[s], r["scalars"][q][s]
                worst = max(worst, abs(x - y) / abs(x) if x else abs(y))
    res["max_rel_diff_vs_archive"] = worst
    return res


def main():
    out_dir = ROOT / "results" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cfg, ref_s, ref_d in task1_runs() + vr_runs():
        t0 = time.perf_counter()
        r = simulate(cfg)
        cmp_ = compare(name, r, ref_s, ref_d)
        row = {"run": name, "N": cfg.n_hist, "stream_offset": cfg.stream_offset,
               "max_draws_per_history": r["diag"]["max_draws_per_history"],
               "histories_over_stride": r["diag"]["histories_over_stride"],
               "stride": tr.STRIDE, "source_sampling_failures": r["diag"]["source_sampling_failures"],
               "lost": r["diag"]["lost"], "bank_overflow": r["diag"]["bank_overflow"],
               "z_escape_weight": r["diag"]["z_escape_weight"], **cmp_,
               "wall_s_this_machine": time.perf_counter() - t0}
        rows.append(row)
        print(f"{name:28s} N={cfg.n_hist:.1e} max draws/history={row['max_draws_per_history']:.0f} "
              f"(> stride: {row['histories_over_stride']:.0f}) identical int diag={row['int_diag_identical']} "
              f"max rel diff={row['max_rel_diff_vs_archive']:.2e}", flush=True)
    meta = {"machine": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
            "note": "diagnostic re-runs; timings not comparable with archived V1 timings (other machine)"}
    (out_dir / "instrumented_reruns.json").write_text(json.dumps({"meta": meta, "runs": rows}, indent=1))


if __name__ == "__main__":
    main()
