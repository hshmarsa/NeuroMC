"""Level 3 tests: variance-reduction methods reproduce the analog estimates
(real geometry and data, independent streams, agreement within 4 sigma)."""

import numpy as np
import pytest

from conftest import PROCESSED
from neuromc.simulation import RunConfig, simulate
from neuromc.variance_reduction import hatch_importance, sector_source_bias

need_data = pytest.mark.skipif(not (PROCESSED / "In115.npz").exists(),
                               reason="processed nuclear data not generated")


def _agree(r1, r2, key, nsig=4.0):
    a, b = r1["scalars"][key], r2["scalars"][key]
    diff = abs(a["mean"] - b["mean"])
    comb = np.hypot(a["sem"], b["sem"])
    assert diff < nsig * comb, (key, a["mean"], b["mean"], comb)
    return diff / comb


@pytest.fixture(scope="module")
def analog():
    return simulate(RunConfig(sphere="none", n_hist=2_000_000, stream_offset=9_000_000_000_000))


@need_data
def test_splitting_unbiased(analog):
    imp_x, imp_val = hatch_importance(ratio_per_cm=1.5)
    r = simulate(RunConfig(sphere="none", n_hist=300_000, splitting=True, imp_x=imp_x, imp_val=imp_val,
                           stream_offset=9_100_000_000_000))
    for key in ("D_current", "D_counts_EV", "leakage_weight"):
        _agree(analog, r, key)
    assert r["diag"]["splits"] > 0
    # deepest iron bin, fast (n,p) activation (track-length)
    a = np.array(analog["act_TL"]["mean"])[2, -1], np.array(analog["act_TL"]["sem"])[2, -1]
    b = np.array(r["act_TL"]["mean"])[2, -1], np.array(r["act_TL"]["sem"])[2, -1]
    assert abs(a[0] - b[0]) < 4 * np.hypot(a[1], b[1])


@need_data
def test_implicit_capture_unbiased(analog):
    r = simulate(RunConfig(sphere="none", n_hist=1_000_000, implicit_capture=True,
                           stream_offset=9_200_000_000_000))
    for key in ("D_current", "leakage_weight", "T_capture_TL"):
        _agree(analog, r, key)


@need_data
def test_source_bias_unbiased_and_support(analog):
    sb = sector_source_bias(phi_lo_deg=-75.0, phi_hi_deg=-15.0, beta=0.6)
    assert np.all(np.asarray(sb["q"]) > 0)                     # q > 0 wherever p > 0
    r = simulate(RunConfig(sphere="none", n_hist=1_000_000, source_bias=sb,
                           stream_offset=9_300_000_000_000))
    for key in ("D_current", "leakage_weight", "absorbed_weight"):
        _agree(analog, r, key)
