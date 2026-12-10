"""Tests added by the final audit (2026-12-10), see reports/FINAL_CHANGELOG.md.

P1-01  source sampling never silently accepts an energy outside the selected class;
P1-02  the diagnostic spectral tally uses the exact 3D length of a segment inside the disk;
P1-03  random-number consumption per history is counted; sub-stream windows modulo 2^39;
P1-06  the Mac environment reproduces an archived V1 run (same histories).
"""

import json
import math

import numpy as np
import pytest
from numba import njit

from conftest import PROCESSED, ROOT
from neuromc import transport as tr
from neuromc.simulation import check_source_bias_classes, stream_window, N_SUBSTREAMS
from helpers import synthetic_xs, synthetic_tfs, disc_geometry, base_opt, base_iopt, run


# ------------------------------------------------------------------ P1-02 segment / disk
R2 = 1.25 ** 2


def chord_reference(x, y, u, v, s, r):
    """Independent reference: in-plane geometry (impact parameter), then 3D length = 2D / sin(theta)."""
    a = math.hypot(u, v)
    if a == 0.0:
        return s if x * x + y * y < r * r else 0.0
    ex, ey = u / a, v / a                      # unit in-plane direction
    tc = -(x * ex + y * ey)                    # in-plane abscissa of closest approach
    d2 = (x + tc * ex) ** 2 + (y + tc * ey) ** 2
    if d2 >= r * r:
        return 0.0
    half = math.sqrt(r * r - d2)
    lo2, hi2 = max(tc - half, 0.0), min(tc + half, s * a)   # in-plane interval inside the disk
    return max(hi2 - lo2, 0.0) / a


@pytest.mark.parametrize("case,x,y,u,v,s,expected", [
    ("inside", 0.1, 0.2, 0.6, 0.0, 0.5, 0.5),                       # segment fully inside
    ("outside_line_misses", -5.0, 2.0, 1.0, 0.0, 10.0, 0.0),        # line never meets the disk
    ("outside_before_disk", -5.0, 0.0, 1.0, 0.0, 2.0, 0.0),         # stops before the disk
    ("partial_exit", 0.0, 0.0, 1.0, 0.0, 3.0, 1.25),                # starts inside, ends outside
    ("partial_entry", -3.0, 0.0, 1.0, 0.0, 3.0, 1.25),              # starts outside, ends inside
    ("full_traversal", -3.0, 0.0, 1.0, 0.0, 6.0, 2.5),              # both endpoints outside
    ("full_traversal_3d", -3.0, 0.0, 0.5, 0.0, 12.0, 5.0),          # in-plane 2.5 cm, sin(theta)=0.5
    ("tangent", -3.0, 1.25, 1.0, 0.0, 6.0, 0.0),                    # grazing line: zero length
    ("along_z_inside", 0.3, 0.3, 0.0, 0.0, 7.0, 7.0),               # projected direction = 0
    ("along_z_outside", 3.0, 0.3, 0.0, 0.0, 7.0, 0.0),
    ("nearly_z_inside", 0.0, 0.0, 1e-12, 0.0, 7.0, 7.0),            # projected direction ~ 0
])
def test_disk_chord_cases(case, x, y, u, v, s, expected):
    got = tr.disk_chord(x, y, u, v, s, R2)
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12), case
    assert got == pytest.approx(chord_reference(x, y, u, v, s, 1.25), rel=1e-12, abs=1e-12), case


def test_disk_chord_random_segments_against_reference():
    rng = np.random.default_rng(7)
    for _ in range(20000):
        x, y = rng.uniform(-3, 3, 2)
        w = rng.uniform(-1, 1)
        phi = rng.uniform(0, 2 * np.pi)
        st = math.sqrt(1 - w * w)
        u, v = st * math.cos(phi), st * math.sin(phi)
        s = rng.exponential(2.0)
        got = tr.disk_chord(x, y, u, v, s, R2)
        ref = chord_reference(x, y, u, v, s, 1.25)
        assert got == pytest.approx(ref, rel=1e-9, abs=1e-9)


def test_spectral_tally_exact_without_tracking_surface():
    """Vacuum disk of radius 5 WITHOUT a surface at r_spec = 1.25: each history is one straight
    flight from an off-centre source to the boundary.  The kernel tally must equal the sum of the
    exact chords (the V1 midpoint criterion would be wrong here)."""
    n = 20000
    xs = synthetic_xs(sig_s=0.0, sig_c=0.0)
    tfs = synthetic_tfs(0.0)
    geo = disc_geometry(5.0, flag=0)
    src = (0.7, -0.4)
    opt = base_opt(src=src)
    iopt = base_iopt(neb=10)
    iopt[6] = 1                                        # record source variables
    rec = np.zeros((n, 6))
    nt = tr.N_SCALAR + tr.N_MAT + 2 * tr.N_ACT * iopt[4] + 3 * iopt[5]
    S1, S2, S34, DG = tr.run_kernel(n, 4, np.uint64(3), nt, geo, xs, tfs, opt, iopt, np.zeros(0), np.ones(1),
                                    np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), rec)
    o_spec = tr.N_SCALAR + tr.N_MAT + 2 * tr.N_ACT * iopt[4]
    tally = S1.sum(0)[o_spec:o_spec + iopt[5]].sum()
    phi, w = rec[:, 1], rec[:, 2]
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - w * w))
    u, v = sin_t * np.cos(phi), sin_t * np.sin(phi)
    expected, midpoint = 0.0, 0.0
    for i in range(n):
        # path length to the outer circle r = 5 (3D)
        a = u[i] ** 2 + v[i] ** 2
        b = src[0] * u[i] + src[1] * v[i]
        c = src[0] ** 2 + src[1] ** 2 - 25.0
        s = (-b + math.sqrt(b * b - a * c)) / a
        expected += chord_reference(src[0], src[1], u[i], v[i], s, 1.25)
        xm, ym = src[0] + 0.5 * s * u[i], src[1] + 0.5 * s * v[i]
        midpoint += s if xm * xm + ym * ym < R2 else 0.0
    assert tally == pytest.approx(expected, rel=1e-9)
    assert abs(midpoint - expected) > 0.05 * expected  # documents why V1 relied on the r=1.25 surface
    assert DG.sum(0)[11] == 0


# ------------------------------------------------------------------ P1-01 source sampling
@njit
def _sample_source_once(seed, opt, sb_e, sb_phi, sb_cdf, sb_ratio):
    st = np.zeros(2, dtype=np.uint64)
    st[0] = np.uint64(seed)
    return tr.sample_source(st, opt, sb_e, sb_phi, sb_cdf, sb_ratio)


def test_watt_truncation_failure_is_flagged():
    opt = base_opt(emax=2e-5)                          # P(1e-5 < E < 2e-5 eV) ~ 1e-19
    e = np.zeros(0)
    out = _sample_source_once(5, opt, e, e, e, e)
    assert out[6] == -2 and out[4] == 0.0              # flagged, zero weight


def test_energy_class_rejection_failure_is_flagged():
    opt = base_opt()                                   # emax = 20 MeV
    sb_e = np.array([2e7, 3e7])                        # class above emax: never sampled
    sb_phi = np.array([0.0, 2 * np.pi])
    out = _sample_source_once(5, opt, sb_e, sb_phi, np.array([1.0]), np.array([1.0]))
    assert out[6] == -2 and out[4] == 0.0


def test_energy_class_sampling_stays_in_class():
    opt = base_opt()
    sb_e = np.array([1e-5, 1e5, 2e7])                  # rare class first (P ~ 5e-4)
    sb_phi = np.array([0.0, 2 * np.pi])
    for seed in range(1, 200):
        E, u, v, w, wgt, phi, k = _sample_source_once(seed, opt, sb_e, sb_phi, np.array([1.0, 1.0]),
                                                      np.array([0.3, 0.7]))
        assert k == 0 and 1e-5 <= E < 1e5 and wgt == 0.3


def test_kernel_does_not_score_failed_histories():
    xs = synthetic_xs(sig_s=1.0, sig_c=0.5)
    tfs = synthetic_tfs(0.5)
    S1, S2, DG = run(disc_geometry(1.0), xs, tfs, base_opt(emax=2e-5), base_iopt(), n=500)
    assert DG[9] == 500
    assert np.all(S1 == 0.0)


def test_source_bias_classes_feasibility_check():
    p2 = np.array([[1e-11], [1.0 - 1e-11]])           # class with negligible physical probability
    with pytest.raises(ValueError):
        check_source_bias_classes(np.array([1e-5, 1.0, 2e7]), np.array([[0.5], [0.5]]), p2)
    check_source_bias_classes(np.array([1e-5, 1e5, 2e7]), np.array([[0.5], [0.5]]),
                              np.array([[5e-4], [1 - 5e-4]]))   # V1 NeuroMC classes: feasible


# ------------------------------------------------------------------ P1-03 RNG instrumentation
@njit
def _draws(seed, k, size):
    st = np.zeros(size, dtype=np.uint64)
    st[0] = np.uint64(seed)
    x = 0.0
    for _ in range(k):
        x += tr.rand(st)
    return st[0], (st[1] if size > 1 else np.uint64(0)), x


def test_draw_counter_exact_and_sequence_unchanged():
    s1, c1, x1 = _draws(123, 1000, 1)
    s2, c2, x2 = _draws(123, 1000, 2)
    assert s1 == s2 and x1 == x2                       # counter does not alter the sequence
    assert c2 == 1000


def test_kernel_reports_draws_below_stride():
    xs = synthetic_xs(sig_s=1.0, sig_c=0.2, awr=12.0)
    tfs = synthetic_tfs(0.2)
    _, _, _, DGb = tr.run_kernel(5000, 4, np.uint64(1), tr.N_SCALAR + tr.N_MAT + 2 * tr.N_ACT * 10 + 30,
                                 disc_geometry(2.0), xs, tfs, base_opt(), base_iopt(), np.zeros(0),
                                 np.ones(1), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
                                 np.zeros((1, 6)))
    assert 6 <= DGb[:, 10].max() < tr.STRIDE           # >= 6 draws (source) per history
    assert DGb[:, 11].sum() == 0


def test_stream_window_modulo_2_39():
    assert N_SUBSTREAMS == 2 ** 39
    assert stream_window(11 * 10 ** 10, 10 ** 8) == (11 * 10 ** 10, False)
    start, wraps = stream_window(201 * 10 ** 10, 2 * 10 ** 7)       # V1 VR study block
    assert start == (201 * 10 ** 10) % 2 ** 39 and wraps             # global index beyond 2^39
    assert stream_window(2 ** 39 - 5, 10)[1]                         # block crossing 2^39
    assert not stream_window(2 ** 39 - 10, 10)[1]


# ------------------------------------------------------------------ cross-machine reproducibility
need_data = pytest.mark.skipif(not (PROCESSED / "In115.npz").exists()
                               or not (ROOT / "results/task1/pilot_S19.json").exists(),
                               reason="processed data or archived V1 results missing")


@need_data
def test_reproduces_archived_v1_pilot_run():
    """Same configuration and stream block as the archived V1 run (Windows, 2026-11-26): identical
    random walks (integer diagnostics equal) and tallies equal to round-off."""
    from neuromc.simulation import RunConfig, simulate
    ref = json.loads((ROOT / "results/task1/pilot_S19.json").read_text())
    r = simulate(RunConfig(sphere="S19", n_hist=ref["N"], stream_offset=ref["config"]["stream_offset"]))
    assert r["diag"]["collisions"] == ref["diag"]["collisions"]
    assert r["diag"]["segments"] == ref["diag"]["segments"]
    for key, d in ref["scalars"].items():
        assert r["scalars"][key]["mean"] == pytest.approx(d["mean"], rel=1e-9, abs=1e-30), key
        assert r["scalars"][key]["sem"] == pytest.approx(d["sem"], rel=1e-9, abs=1e-30), key
    assert np.allclose(r["act_TL"]["mean"], ref["act_TL"]["mean"], rtol=1e-9, atol=0)
