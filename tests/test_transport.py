"""Level 1-2 tests of the transport kernel on problems with independent analytic answers."""

import numpy as np
import pytest
from numba import njit
from scipy import integrate, stats

from neuromc import transport as tr
from helpers import synthetic_xs, synthetic_tfs, disc_geometry, base_opt, base_iopt, run


def p_escape_line_source(sig, R):
    """Uncollided escape probability from a line source on the axis of an
    infinite absorbing cylinder (radius R): w = cos(theta) uniform in [-1, 1],
    in-plane path R corresponds to 3D path R/sqrt(1-w^2)."""
    return integrate.quad(lambda w: np.exp(-sig * R / np.sqrt(1 - w * w)), 0, 1, limit=200)[0]


@pytest.mark.parametrize("sigR", [0.3, 1.0, 3.0])
def test_absorber_cylinder_escape_and_estimators(sigR):
    sig, R = 2.0, sigR / 2.0
    xs = synthetic_xs(sig_s=0.0, sig_c=sig)
    tfs = synthetic_tfs(sig)
    geo = disc_geometry(R)
    n = 200_000
    S1, S2, DG = run(geo, xs, tfs, base_opt(), base_iopt(), n=n, seed=11)
    pe = p_escape_line_source(sig, R)
    leak = S1[tr.LEAK] / n
    assert abs(leak - pe) < 4 * np.sqrt(pe * (1 - pe) / n)
    # absorption: analog count (absorbed weight), track-length and collision estimators
    pa = 1 - pe
    for idx in (tr.ABSW, tr.T_TL, tr.T_COL):
        m = S1[idx] / n
        sem = np.sqrt((S2[idx] / n - m * m) / n)
        assert abs(m - pa) < 4 * max(sem, 1e-12), (idx, m, pa, sem)
    assert DG[1] == 0                       # no lost particle


def test_void_material_streams_and_leaks():
    xs = synthetic_xs(sig_s=0.0, sig_c=0.0)
    tfs = synthetic_tfs(0.0)
    n = 20_000
    S1, S2, DG = run(disc_geometry(5.0), xs, tfs, base_opt(), base_iopt(), n=n)
    assert S1[tr.LEAK] == pytest.approx(n)
    assert DG[0] == 0                       # no collision


def test_pure_scatterer_conserves_weight_and_flux_estimators_agree():
    # heavy scatterer: no energy loss, no absorption -> every neutron leaks
    xs = synthetic_xs(sig_s=1.5, sig_c=0.0, awr=1e6)
    tfs = synthetic_tfs(1.0)               # "reaction" = flux x 1 /cm
    n = 100_000
    S1, S2, DG = run(disc_geometry(2.0), xs, tfs, base_opt(), base_iopt(), n=n, seed=5)
    assert S1[tr.LEAK] == pytest.approx(n)
    m_tl, m_col = S1[tr.T_TL] / n, S1[tr.T_COL] / n
    se_tl = np.sqrt((S2[tr.T_TL] / n - m_tl ** 2) / n)
    se_col = np.sqrt((S2[tr.T_COL] / n - m_col ** 2) / n)
    assert abs(m_tl - m_col) < 4 * np.hypot(se_tl, se_col)


def test_implicit_capture_unbiased_and_weight_balance():
    sig_s, sig_c, R = 1.0, 0.5, 1.5
    xs = synthetic_xs(sig_s=sig_s, sig_c=sig_c, awr=1e6)
    tfs = synthetic_tfs(sig_c)
    n = 200_000
    a1, a2, _ = run(disc_geometry(R), xs, tfs, base_opt(), base_iopt(False), n=n, seed=3)
    b1, b2, _ = run(disc_geometry(R), xs, tfs, base_opt(), base_iopt(True), n=n, seed=4)
    # analog: leak + absorbed = 1 exactly per history
    assert (a1[tr.LEAK] + a1[tr.ABSW]) == pytest.approx(n)
    for idx in (tr.LEAK, tr.T_TL):
        ma, mb = a1[idx] / n, b1[idx] / n
        sa = np.sqrt((a2[idx] / n - ma ** 2) / n)
        sb = np.sqrt((b2[idx] / n - mb ** 2) / n)
        assert abs(ma - mb) < 4 * np.hypot(sa, sb), (idx, ma, mb)
    # implicit capture: balance holds in expectation
    mb = (b1[tr.LEAK] + b1[tr.ABSW]) / n
    assert mb == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------- kinematics
@njit
def _elastic_ratio(seed, n, A, E0):
    st = np.zeros(1, dtype=np.uint64)
    st[0] = np.uint64(seed)
    out = np.empty((n, 2))
    for i in range(n):
        E, u, v, w = tr.cm_emission(st, E0, 0.0, 0.0, 1.0, A, 0.0, 0.0, 0.0, 0, 0.0)
        out[i, 0] = E / E0
        out[i, 1] = w           # cosine of the lab scattering angle
    return out


@pytest.mark.parametrize("A", [1.0, 12.0, 55.0])
def test_elastic_cm_isotropic_kinematics(A):
    r = _elastic_ratio(9, 200_000, A, 1e6)
    alpha = ((A - 1) / (A + 1)) ** 2
    # E'/E uniform on [alpha, 1]
    ks = stats.kstest((r[:, 0] - alpha) / (1 - alpha), "uniform")
    assert ks.pvalue > 1e-3
    # mean lab cosine = 2/(3A)
    assert abs(r[:, 1].mean() - 2 / (3 * A)) < 5 * r[:, 1].std() / np.sqrt(len(r))


@njit
def _level(seed, n, A, E0, Q):
    st = np.zeros(1, dtype=np.uint64)
    st[0] = np.uint64(seed)
    out = np.empty(n)
    for i in range(n):
        E, u, v, w = tr.cm_emission(st, E0, 0.0, 0.0, 1.0, A, 0.0, 0.0, 0.0, 1, Q)
        # CM speed after collision
        sn = np.sqrt(E)
        vc = np.sqrt(E0) / (A + 1.0)
        dx, dy, dz = sn * u, sn * v, sn * w - vc
        out[i] = dx * dx + dy * dy + dz * dz
    return out


def test_inelastic_level_energy_conservation():
    A, E0, Q = 55.45, 2.0e6, -846.8e3
    sc2 = _level(3, 1000, A, E0, Q)
    expected = (A / (A + 1)) ** 2 * E0 + Q * A / (A + 1)
    assert np.allclose(sc2, expected, rtol=1e-9)


@njit
def _free_gas_chain(seed, n, burn, A, kT):
    st = np.zeros(1, dtype=np.uint64)
    st[0] = np.uint64(seed)
    E = 1.0
    u, v, w = 0.0, 0.0, 1.0
    out = np.empty(n)
    for i in range(n + burn):
        Vx, Vy, Vz = tr.sample_target_velocity(st, E, u, v, w, A, kT)
        E, u, v, w = tr.cm_emission(st, E, u, v, w, A, Vx, Vy, Vz, 0, 0.0)
        if i >= burn:
            out[i - burn] = E
    return out


@pytest.mark.parametrize("A", [0.9991673, 11.89365])
def test_free_gas_detailed_balance(A):
    """Stationary post-collision energy density in an infinite free-gas scatterer
    (constant sigma) is proportional to F(y) E exp(-E/kT) (collision density)."""
    from neuromc.doppler import constant_xs_factor
    kT = 8.617333262e-5 * 293.6
    E = _free_gas_chain(21, 400_000, 2000, A, kT)

    def dens(e):
        return constant_xs_factor(np.sqrt(A * e / kT)) * e * np.exp(-e / kT)
    norm = integrate.quad(dens, 1e-9, 40 * kT, limit=200)[0]
    mean = integrate.quad(lambda e: e * dens(e), 1e-9, 40 * kT, limit=200)[0] / norm
    assert E.mean() == pytest.approx(mean, rel=0.02)
    # shape: compare CDF at a few quantiles
    grid = np.linspace(1e-6, 15 * kT, 600)
    cdf = np.cumsum(dens(grid)) * (grid[1] - grid[0]) / norm
    for q in (0.25, 0.5, 0.75):
        eq = np.interp(q, cdf, grid)
        assert np.mean(E < eq) == pytest.approx(q, abs=0.01)


def test_reproducibility_independent_of_batching():
    xs = synthetic_xs(sig_s=1.0, sig_c=0.3, awr=12.0)
    tfs = synthetic_tfs(0.3)
    a = run(disc_geometry(1.0), xs, tfs, base_opt(), base_iopt(), n=30_000, seed=99, n_batch=3)
    b = run(disc_geometry(1.0), xs, tfs, base_opt(), base_iopt(), n=30_000, seed=99, n_batch=7)
    assert np.allclose(a[0], b[0], rtol=1e-10, atol=1e-14)
    c = run(disc_geometry(1.0), xs, tfs, base_opt(), base_iopt(), n=30_000, seed=100, n_batch=3)
    assert not np.allclose(a[0][tr.T_TL], c[0][tr.T_TL])
