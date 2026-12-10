"""Convergence run (relative error versus N from cumulative independent batches).

Usage: python scripts/run_convergence.py  -> results/convergence/convergence_S19.json
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuromc.simulation import RunConfig, simulate, save_result  # noqa: E402

if __name__ == "__main__":
    (ROOT / "results" / "convergence").mkdir(parents=True, exist_ok=True)
    r = simulate(RunConfig(sphere="S19", n_hist=20_000_000, n_batch=400, stream_offset=51 * 10 ** 10))
    save_result(r, ROOT / "results" / "convergence" / "convergence_S19.json")
    print("convergence run done in", r["time_s"], "s")
