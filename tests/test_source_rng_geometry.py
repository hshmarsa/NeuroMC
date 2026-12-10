"""Level 1 tests: RNG, Am-Be source sampling, isotropy, geometry."""

import numpy as np
import pytest
from numba import njit
from scipy import integrate, stats

from neuromc import transport as tr
from neuromc.geometry import build_geometry
from neuromc.materials import build_materials, N_AVOGADRO

A, B = 0.7, 26.01


def chi(E):
    return 0.00398 * np.sinh(5.1 * np.sqrt(E)) * np.exp(-E / 0.7)


@njit
def _rand_seq(seed, n):
    st = np.zeros(1, dtype=np.uint64)
    st[0] = np.uint64(seed)
    out = np.empty(n)
    for i in range(n):
        out[i] = tr.rand(st)
    return out, st[0]


@njit
def _watt_samples(seed, n):
    st = np.zeros(1, dtype=np.uint64)
    st[0] = tr.skip_ahead(np.uint64(seed), 7)
    out = np.empty(n)
    for i in range(n):
        out[i] = tr.sample_watt(st, 0.7, 26.01, 2e7)
    return out


@njit
def _iso_samples(seed, n):
    st = np.zeros(1, dtype=np.uint64)
    st[0] = np.uint64(seed)
    out = np.empty((n, 3))
    for i in range(n):
        out[i, 0], out[i, 1], out[i, 2] = tr.iso_dir(st)
    return out


def test_skip_ahead_matches_sequential():
    seed = 12345
    for n in (1, 2, 1000, 12345):
        _, s_seq = _rand_seq(seed, n)
        assert tr.skip_ahead(np.uint64(seed), n) == s_seq


def test_uniformity_chi2():
    u, _ = _rand_seq(987654321, 1_000_000)
    assert 0.0 < u.min() and u.max() < 1.0
    counts, _ = np.histogram(u, bins=50, range=(0, 1))
    p = stats.chisquare(counts).pvalue
    assert p > 1e-4
    assert abs(u.mean() - 0.5) < 5 * np.sqrt(1 / 12 / u.size)


def test_amb_spectrum_normalisation_and_moments():
    norm, _ = integrate.quad(chi, 0, 60, limit=200)
    assert norm == pytest.approx(1.0, abs=2e-3)       # 0.00398 is a rounded constant
    m1 = integrate.quad(lambda e: e * chi(e), 0, 60, limit=200)[0] / norm
    m2 = integrate.quad(lambda e: e * e * chi(e), 0, 60, limit=200)[0] / norm
    c = A * A * B / 4
    assert m1 == pytest.approx(1.5 * A + c, rel=1e-6)                     # 4.2362 MeV
    assert m2 == pytest.approx(15 * A * A / 4 + 5 * A * c + c * c, rel=1e-6)
    tail = integrate.quad(chi, 20, 60)[0] / norm
    assert tail < 1e-5                                                     # truncation at 20 MeV


def test_watt_sampling_distribution():
    n = 400_000
    E = _watt_samples(2024, n) * 1e-6           # MeV
    norm = integrate.quad(chi, 0, 60, limit=200)[0]
    c = A * A * B / 4
    mean, var = 1.5 * A + c, 15 * A * A / 4 + 5 * A * c + c * c - (1.5 * A + c) ** 2
    assert abs(E.mean() - mean) < 4 * np.sqrt(var / n)
    grid = np.linspace(0, 25, 2501)
    cdf_tab = np.concatenate([[0], np.cumsum(0.5 * (chi(grid[1:]) + chi(grid[:-1])) * np.diff(grid))]) / norm
    ks = stats.kstest(E, lambda x: np.interp(x, grid, cdf_tab))
    assert ks.pvalue > 1e-3


def test_isotropy_3d():
    d = _iso_samples(77, 400_000)
    n = d.shape[0]
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    for k in range(3):
        assert abs(d[:, k].mean()) < 5 / np.sqrt(3 * n)
    assert abs((d[:, 2] ** 2).mean() - 1 / 3) < 5 * np.sqrt(4 / 45 / n)
    phi = np.arctan2(d[:, 1], d[:, 0])
    counts, _ = np.histogram(phi, bins=36, range=(-np.pi, np.pi))
    assert stats.chisquare(counts).pvalue > 1e-4


def test_geometry_locate_known_points():
    g = build_geometry("S10")
    pts = {(0.0, 0.0): "target_In115", (0.0, 0.5): "cavity", (0.0, 3.0): "bonner_PE",
           (0.0, 6.0): "cavity", (60.0, 0.0): "detector_D", (50.0, 0.0): "hatch_Fe",
           (42.0, 0.0): "hatch_BPE", (39.95, 0.0): "Cd_lining", (39.95, 30.0): "Cd_lining",
           (45.0, 30.0): "wall_BPE", (0.0, 45.0): "recess", (0.0, 49.95): "Cd_recess_top",
           (4.95, 45.0): "Cd_recess_right", (70.0, 0.0): "external_zone",
           (0.0, 39.95): "recess", (10.0, 39.95): "Cd_lining"}
    for (x, y), name in pts.items():
        i = tr.locate(x, y, g.cell_type, g.cell_p)
        assert g.names[i] == name, ((x, y), g.names[i], name)
    for (x, y) in [(0.0, 50.5), (70.0, 25.0), (52.0, 25.0), (-55.0, 0.0), (85.0, 0.0)]:
        assert tr.locate(x, y, g.cell_type, g.cell_p) == -1


def test_distances_analytic():
    g = build_geometry("none")
    xl, yl, circ = g.xlines, g.ylines, g.circles
    # from the origin along +x: target radius 0.05
    assert tr.dist_surface(0.0, 0.0, 1.0, 0.0, xl, yl, circ) == pytest.approx(0.05)
    # moving along z only: never crosses anything
    assert tr.dist_surface(10.0, 10.0, 0.0, 0.0, xl, yl, circ) >= 1e299
    # 3D direction: in-plane component 0.5 -> path length doubled
    d = tr.dist_surface(10.0, 10.0, 0.5, 0.0, xl, yl, circ)
    assert d == pytest.approx((39.9 - 10.0) / 0.5)
    # circle of radius 1.25 (spectrum region) hit from (-4, 0) along +x
    assert tr.dist_surface(-4.0, 0.0, 1.0, 0.0, xl, yl, circ) == pytest.approx(2.75)
    # tangent trajectory (y = 1.25) does not register a crossing of that circle:
    # next surface is the recess plane x = 4.9
    d = tr.dist_surface(-3.0, 1.25, 1.0, 0.0, xl, yl, circ)
    assert d == pytest.approx(7.9)


def test_material_atom_densities():
    m = build_materials()
    fe = sum(m["Fe"].atom_density.values())
    assert fe == pytest.approx(7.874 * N_AVOGADRO / 55.845 * 1e-24, rel=1e-4)
    pe = m["PE"].atom_density
    assert pe["H1"] / (pe["C12"] + pe["C13"]) == pytest.approx(2.0, rel=2e-3)   # C2H4
    bpe = m["BPE"].atom_density
    mB = 10.0129 * bpe["B10"] + 11.0093 * bpe["B11"]
    mtot = mB + 1.00783 * bpe["H1"] + 12.0 * bpe["C12"] + 13.00335 * bpe["C13"]
    assert mB / mtot == pytest.approx(0.05, rel=2e-3)
    assert bpe["B10"] / (bpe["B10"] + bpe["B11"]) == pytest.approx(0.199, abs=1e-3)
