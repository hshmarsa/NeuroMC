"""Level 0 tests: ENDF parsing, resonance formulas, Doppler broadening, processed data."""

import json

import numpy as np
import pytest
from scipy.special import erf

from conftest import PROCESSED
from neuromc.endf import ffloat, Tab1
from neuromc.nuclear_data import tab_points, NuclideData, thin_grid
from neuromc.resonance import hard_sphere
from neuromc.doppler import broaden, constant_xs_factor, K_BOLTZMANN_EV

need_data = pytest.mark.skipif(not (PROCESSED / "In115.npz").exists(),
                               reason="processed nuclear data not generated")


def test_ffloat_forms():
    assert ffloat(" 1.234567+5") == pytest.approx(1.234567e5)
    assert ffloat("-1.2-12") == pytest.approx(-1.2e-12)
    assert ffloat(" 1.0E+05") == pytest.approx(1e5)
    assert ffloat("           ") == 0.0


def test_tab1_interpolation_laws():
    x = np.array([1.0, 10.0])
    y = np.array([2.0, 20.0])
    lin = Tab1(x, y, np.array([2]), np.array([2]))
    loglog = Tab1(x, y, np.array([2]), np.array([5]))
    assert lin(5.5)[0] == pytest.approx(11.0)
    assert loglog(3.0)[0] == pytest.approx(6.0)          # y = 2x is a power law
    assert lin(20.0)[0] == 0.0                           # outside range -> 0


def test_tab_points_preserves_discontinuity():
    # step at x=2: left value 0, right value 5 (ENDF duplicate abscissa)
    tab = Tab1(np.array([1.0, 2.0, 2.0, 3.0]), np.array([0.0, 0.0, 5.0, 5.0]),
               np.array([4]), np.array([2]))
    x, y = tab_points(tab)
    assert np.all(np.diff(x) > 0)
    assert np.interp(1.9999, x, y) == pytest.approx(0.0, abs=1e-3)
    assert np.interp(2.0, x, y) == pytest.approx(5.0)


def test_hard_sphere_closed_forms():
    rho = np.linspace(0.01, 3.0, 50)
    P0, S0, p0 = hard_sphere(0, rho)
    P1, S1, p1 = hard_sphere(1, rho)
    P2, S2, p2 = hard_sphere(2, rho)
    assert np.allclose(P0, rho) and np.allclose(S0, 0) and np.allclose(p0, rho)
    assert np.allclose(P1, rho ** 3 / (1 + rho ** 2))
    assert np.allclose(S1, -1 / (1 + rho ** 2))
    assert np.allclose(p1, rho - np.arctan(rho))
    assert np.allclose(P2, rho ** 5 / (9 + 3 * rho ** 2 + rho ** 4))
    assert np.allclose(S2, -(18 + 3 * rho ** 2) / (9 + 3 * rho ** 2 + rho ** 4))
    # phi_2 = rho - atan(3 rho/(3 - rho^2)) with the continuous branch
    ref = rho - np.unwrap(np.arctan2(3 * rho, 3 - rho ** 2))
    assert np.allclose(p2, ref)


def test_doppler_one_over_v_invariant():
    E = np.logspace(-5, 3, 3000)
    sig = 1.0 / np.sqrt(E)
    Eo = np.logspace(-3, 2, 40)
    b = broaden(E, sig, awr=10.0, T=293.6, E_out=Eo)
    assert np.allclose(b, 1.0 / np.sqrt(Eo), rtol=2e-3)


def test_doppler_constant_xs_analytic():
    E = np.logspace(-5, 3, 3000)
    sig = np.full_like(E, 20.0)
    awr = 0.9991673
    Eo = np.logspace(-3, 1, 40)
    b = broaden(E, sig, awr=awr, T=293.6, E_out=Eo)
    y = np.sqrt(awr * Eo / (K_BOLTZMANN_EV * 293.6))
    assert np.allclose(b, 20.0 * constant_xs_factor(y), rtol=2e-3)


def test_thinning_keeps_all_original_points_within_tolerance():
    E = np.linspace(0, 10, 2001)
    Y = np.vstack([np.sin(E) + 2, np.exp(-E)])
    keep = thin_grid(E, Y, tol=1e-3, abs_floor=1e-9)
    assert keep.sum() < len(E)
    for row in Y:
        approx = np.interp(E, E[keep], row[keep])
        assert np.all(np.abs(approx - row) <= 1e-3 * np.abs(row) + 1e-9 + 1e-12)


@need_data
def test_thermal_values_against_evaluator_quotes():
    s = json.loads((PROCESSED / "SUMMARY.json").read_text())
    checks = {  # nuclide: (quantity, reference, relative tolerance)
        "In115": [("102", 201.0, 0.01), ("2", 2.526, 0.01)],
        "Fe54": [("102", 2.25, 0.005), ("2", 2.162, 0.005)],
        "Fe56": [("102", 2.61, 0.005), ("2", 12.08, 0.005)],
        "Fe57": [("102", 2.484, 0.005), ("2", 0.604, 0.005)],
        # Cd-113: the evaluation text states that the parameters reproduce 19860 b
        "Cd113": [("102", 19860.0, 0.005)],
    }
    for nuc, lst in checks.items():
        th = s[nuc]["meta"]["thermal_0K"]
        for key, ref, tol in lst:
            assert th[key] == pytest.approx(ref, rel=tol), (nuc, key, th[key], ref)
    assert s["In115"]["meta"]["RI_capture_0K_0.5eV_20MeV"] == pytest.approx(3210.0, rel=0.01)


@need_data
def test_first_in115_resonance_kept():
    d = NuclideData.load(PROCESSED / "In115.npz")
    m = (d.E > 1.2) & (d.E < 1.8)
    cap = d.special[102][m]
    Epk = d.E[m][np.argmax(cap)]
    assert 1.44 < Epk < 1.47
    assert cap.max() > 2.0e4            # broadened peak (0 K peak ~3.8e4 b)
    assert d.meta["doppler"]["T_K"] == pytest.approx(293.6)


@need_data
def test_processed_tables_consistent():
    s = json.loads((PROCESSED / "SUMMARY.json").read_text())
    for name in s:
        d = NuclideData.load(PROCESSED / f"{name}.npz")
        assert np.all(np.diff(d.E) > 0), name
        assert np.all(d.xs >= 0), name
        assert np.allclose(d.total, d.xs.sum(0)), name
        assert d.E[0] <= 1e-5 * 1.0001 and d.E[-1] >= 2e7 * 0.9999, name
        # B-10 (ENDF/B-VIII.0): MT1 != MT2 + MT3 by up to ~8 % between 2 and 5 MeV in the
        # evaluated file itself (MT3 = MT4+102+103+104+107+700 exactly).  The kernel uses the
        # sum of partials; the B-10 share of Sigma_t(BPE) at MeV energies is < 1 %.
        tol = 0.10 if name == "B10" else 0.01
        assert d.meta["sum_rule_max_rel_dev_above_Eb"] < tol, (name, d.meta["sum_rule_worst"])
