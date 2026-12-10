"""Classical variance-reduction set-ups (parameters for the kernel), DECISION_LOG D-005.

1. Implicit capture + Russian roulette (kernel option `implicit_capture`):
   at each collision the weight is multiplied by the non-absorption probability
   1 - sigma_a/sigma_t of the struck nuclide and only scattering is sampled;
   roulette below w_rr (survival weight w_surv).  Unbiased: E[weight lost] equals
   the analog absorption probability at every collision.
2. Geometric splitting / Russian roulette with an importance map I(x) in the
   hatch band |y| < 20 cm (planes every 1 cm from x = 40 to 54 cm): when a particle
   crosses from I to I' > I it is split into n copies, n = floor(r) or floor(r)+1
   with probabilities making E[n] = r = I'/I, each of weight w/r; if I' < I it
   survives with probability I'/I with weight w I/I'.  Unbiased: E[sum of weights]
   is conserved at every crossing.
3. Source biasing in (E, phi): the source cell (E-bin i, azimuth-bin j) is drawn
   from q_ij instead of p_ij = P_chi(E in bin i) * dphi_j / 2pi; within the cell
   E and phi follow the physical conditional laws; weight p_ij / q_ij.  Requires
   q_ij > 0 wherever p_ij > 0 (checked in simulation.kernel_inputs).
"""

from __future__ import annotations

import numpy as np
from scipy import integrate


def chi(E_mev):
    return 0.00398 * np.sinh(5.1 * np.sqrt(E_mev)) * np.exp(-E_mev / 0.7)


def watt_bin_probabilities(e_edges_ev, emax_ev=2e7):
    """P(E in bin) for the normalised (truncated at emax) Am-Be spectrum."""
    tot = integrate.quad(chi, 0.0, emax_ev * 1e-6, limit=400)[0]
    p = []
    for lo, hi in zip(e_edges_ev[:-1], e_edges_ev[1:]):
        p.append(integrate.quad(chi, lo * 1e-6, min(hi, emax_ev) * 1e-6, limit=400)[0] / tot)
    return np.array(p)


def hatch_importance(ratio_per_cm=1.5, x0=40.0, x1=55.0, step=1.0):
    """Planes x0, x0+step, ..., x1-step; importance ratio_per_cm**(step*k) beyond plane k."""
    planes = np.arange(x0, x1 - 1e-9, step)
    vals = np.concatenate([[1.0], ratio_per_cm ** (step * np.arange(1, len(planes) + 1))])
    return tuple(planes.tolist()), tuple(vals.tolist())


def sector_source_bias(phi_lo_deg=-75.0, phi_hi_deg=-15.0, beta=0.6, n_phi=72,
                       e_edges=(1e-5, 2e7)):
    """Hand-made azimuthal bias: probability beta in the sector [phi_lo, phi_hi]
    (degrees, measured from +x), 1-beta elsewhere; uniform inside each part."""
    phi_edges = np.linspace(0.0, 2 * np.pi, n_phi + 1)
    centres = 0.5 * (phi_edges[1:] + phi_edges[:-1])
    lo, hi = np.deg2rad(phi_lo_deg) % (2 * np.pi), np.deg2rad(phi_hi_deg) % (2 * np.pi)
    inside = (centres >= lo) & (centres < hi) if lo < hi else (centres >= lo) | (centres < hi)
    dphi = np.diff(phi_edges)
    q_phi = np.where(inside, beta * dphi / dphi[inside].sum(), (1 - beta) * dphi / dphi[~inside].sum())
    p_phi = dphi / (2 * np.pi)
    e_edges = np.asarray(e_edges, dtype=float)
    pE = watt_bin_probabilities(e_edges)
    q = np.outer(pE, q_phi)
    p = np.outer(pE, p_phi)
    return {"e_edges": e_edges, "phi_edges": phi_edges, "q": q, "p": p,
            "description": f"sector [{phi_lo_deg},{phi_hi_deg}] deg, beta={beta}"}


def table_source_bias(e_edges, phi_edges, q):
    """Generic (E, phi) table (used by the learned proposal, see neuromc_ml.py)."""
    e_edges = np.asarray(e_edges, dtype=float)
    phi_edges = np.asarray(phi_edges, dtype=float)
    pE = watt_bin_probabilities(e_edges)
    p = np.outer(pE, np.diff(phi_edges) / (2 * np.pi))
    q = np.asarray(q, dtype=float)
    q = q / q.sum()
    return {"e_edges": e_edges, "phi_edges": phi_edges, "q": q, "p": p}
