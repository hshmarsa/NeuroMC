"""Doppler broadening of pointwise cross sections (exact free-gas kernel).

For a target of mass ratio A in thermal equilibrium (Maxwellian) at temperature T,
the effective cross section seen by a neutron of energy E is (Solbrig kernel,
as used in SIGMA1 / NJOY-BROADR):

    sigma_bar(y) = 1/(y^2 sqrt(pi)) * int_0^inf x^2 sigma(x^2/alpha)
                   [exp(-(x-y)^2) - exp(-(x+y)^2)] dx,

with alpha = A/(k T), y = sqrt(alpha E), x = sqrt(alpha E_rel).
Checks (tests/test_nuclear_data.py): a 1/v cross section is invariant and a
constant cross section becomes sigma0 [(1 + 1/(2y^2)) erf(y) + exp(-y^2)/(y sqrt(pi))].
"""

from __future__ import annotations

import numpy as np

K_BOLTZMANN_EV = 8.617333262e-5   # eV/K (CODATA 2018, exact SI-derived)


def broaden(E, sig, awr, T, E_out=None, h=0.04, half_window=5.0):
    """Broaden piecewise-linear sigma(E) (0 K) to temperature T (K).

    E, sig : data grid (increasing) and values; linear-linear between points.
    E_out  : energies where the broadened value is wanted (default: E).
    Returns sigma_bar(E_out).
    """
    E = np.asarray(E, dtype=float)
    sig = np.asarray(sig, dtype=float)
    if E_out is None:
        E_out = E
    E_out = np.asarray(E_out, dtype=float)
    alpha = awr / (K_BOLTZMANN_EV * T)
    xd = np.sqrt(alpha * E)
    yout = np.sqrt(alpha * E_out)
    out = np.empty_like(E_out)
    sqrt_pi = np.sqrt(np.pi)
    for i, y in enumerate(yout):
        lo = max(0.0, y - half_window)
        hi = y + half_window
        nu = int(np.ceil((hi - lo) / h)) + 1
        xu = np.linspace(lo, hi, nu)
        j0, j1 = np.searchsorted(xd, [lo, hi])
        x = np.union1d(xu, xd[j0:j1])
        s = np.interp(x * x / alpha, E, sig)
        f = x * x * s * (np.exp(-(x - y) ** 2) - np.exp(-(x + y) ** 2))
        out[i] = np.trapezoid(f, x) / (y * y * sqrt_pi)
    return out


def constant_xs_factor(y):
    """Analytic free-gas factor for a constant cross section."""
    from scipy.special import erf
    y = np.asarray(y, dtype=float)
    return (1.0 + 0.5 / y ** 2) * erf(y) + np.exp(-y ** 2) / (y * np.sqrt(np.pi))
