"""NeuroMC (optional extension, D-006): learned source importance sampling.

Despite its name, NeuroMC contains NO neural network: it is a kernel (Nadaraya-Watson)
regression on a cell grid.  Exploratory study only, not used for official results.

Problem.  An observable mu = E_p[Y] where Y is the score of a history whose source
variables x = (E0, phi0) follow the physical law p.  Sampling x from q instead and
weighting by p/q keeps the estimator unbiased (if q > 0 wherever p Y != 0); its
second moment is  M(q) = int p^2/q m2 dx,  m2(x) = E[Y^2 | x].  The minimiser of M
under int q = 1 is  q* = p sqrt(m2) / int p sqrt(m2)  (one-stage optimum).  This
minimises the variance AT FIXED NUMBER OF HISTORIES, not the cost-normalised FOM.

Learning.  m2 is unknown; it is estimated from analog training histories on the
grid of 13 (non-uniform) energy classes x 36 azimuth bins (10 deg): per cell sums of
y^2 and counts are smoothed with a separable Gaussian kernel -- over the energy-CLASS
INDEX (bandwidth hE in class units, not in E or log E; truncated at the first/last
class with row renormalisation) and periodically over the azimuth index (bandwidth
hP in 10-deg bins) -- and m2 = smoothed sum / smoothed count (Nadaraya-Watson).  The
proposal is piecewise constant on the grid (within a cell E and phi follow p, so the
weight is the cell ratio p_c/q_c), and made defensive:
  q = lam p + (1 - lam) q_hat,     =>  p/q <= 1/lam  (bounded weights, full support).
Model selection (hE, hP, lam on a 4x4x4 grid) minimises the hold-out estimate of the
second moment  M_val(q) = (1/n) sum_i (p_c(i)/q_c(i)) y_i^2  on a validation half
disjoint from the fitting half (the minimum over 64 candidates is optimistically
biased); the selected model is then refitted on all training histories.  The final
evaluation uses new, independent histories (disjoint random-number streams) and the
training cost (training histories + fit time) is added to the run time in the FOM.
"""

from __future__ import annotations

import time

import numpy as np

from .variance_reduction import watt_bin_probabilities

E_EDGES = np.array([1e-5, 1e5, 3e5, 6e5, 1e6, 1.5e6, 2e6, 3e6, 4e6, 5e6, 6e6, 8e6, 1e7, 2e7])
N_PHI = 36


def cell_index(E, phi, e_edges, n_phi):
    ie = np.clip(np.searchsorted(e_edges, E, side="right") - 1, 0, len(e_edges) - 2)
    ip = np.clip((phi / (2 * np.pi) * n_phi).astype(int), 0, n_phi - 1)
    return ie * n_phi + ip


def p_cells(e_edges=E_EDGES, n_phi=N_PHI):
    pE = watt_bin_probabilities(e_edges)
    return np.outer(pE, np.full(n_phi, 1.0 / n_phi))


def _smooth(grid, hE, hP):
    """Separable Gaussian smoothing over cell INDICES: periodic in phi (axis 1, bandwidth hP
    bins); over the energy-class index (axis 0, bandwidth hE classes), truncated at the
    edges with row-normalised weights (no reflection)."""
    out = grid.astype(float)
    if hP > 0:
        n = out.shape[1]
        k = np.arange(n)
        d = np.minimum(k, n - k)
        w = np.exp(-0.5 * (d / hP) ** 2)
        w /= w.sum()
        out = np.real(np.fft.ifft(np.fft.fft(out, axis=1) * np.fft.fft(w)[None, :], axis=1))
    if hE > 0:
        n = out.shape[0]
        W = np.exp(-0.5 * ((np.arange(n)[:, None] - np.arange(n)[None, :]) / hE) ** 2)
        W /= W.sum(axis=1, keepdims=True)
        out = W @ out
    return out


def fit_q(cells, y, hE, hP, lam, e_edges=E_EDGES, n_phi=N_PHI):
    """Return the defensive proposal q (n_E x n_phi) learned from (cells, y)."""
    p = p_cells(e_edges, n_phi)
    nE = len(e_edges) - 1
    s = np.bincount(cells, weights=y * y, minlength=nE * n_phi).reshape(nE, n_phi)
    c = np.bincount(cells, minlength=nE * n_phi).reshape(nE, n_phi).astype(float)
    ss, cs = _smooth(s, hE, hP), _smooth(c, hE, hP)
    m2 = np.where(cs > 0, ss / np.maximum(cs, 1e-300), 0.0)
    g = p * np.sqrt(np.maximum(m2, 0.0))
    qhat = g / g.sum() if g.sum() > 0 else p
    q = lam * p + (1 - lam) * qhat
    return q / q.sum(), m2


def second_moment(q, cells, y, e_edges=E_EDGES, n_phi=N_PHI):
    """Unbiased estimate of E_q[(p/q)^2 Y^2] from samples drawn from p: mean(p/q * y^2)."""
    p = p_cells(e_edges, n_phi).ravel()
    r = p / q.ravel()
    return float(np.mean(r[cells] * y * y))


def select_and_fit(E0, phi0, y, seed=0, grid_hE=(0.0, 0.5, 1.0, 2.0), grid_hP=(0.0, 1.0, 2.0, 4.0),
                   grid_lam=(0.05, 0.1, 0.2, 0.4)):
    """Two-fold split: fit on train, select by validation second moment; refit on all."""
    t0 = time.perf_counter()
    cells = cell_index(E0, phi0, E_EDGES, N_PHI)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    tr, va = perm[: len(y) // 2], perm[len(y) // 2:]
    m_analog = float(np.mean(y[va] ** 2))
    best, scores = None, []
    for hE in grid_hE:
        for hP in grid_hP:
            for lam in grid_lam:
                q, _ = fit_q(cells[tr], y[tr], hE, hP, lam)
                m = second_moment(q, cells[va], y[va])
                scores.append({"hE": hE, "hP": hP, "lam": lam, "M_val": m})
                if best is None or m < best["M_val"]:
                    best = scores[-1]
    q, m2 = fit_q(cells, y, best["hE"], best["hP"], best["lam"])
    mu = float(np.mean(y))
    info = {"best": best, "M_val_analog": m_analog, "mu_train": mu,
            "predicted_variance_ratio": (best["M_val"] - mu ** 2) / (m_analog - mu ** 2)
            if m_analog > mu ** 2 else float("nan"),
            "fit_time_s": time.perf_counter() - t0, "n_train": int(len(y)),
            "n_nonzero": int((y != 0).sum()), "grid": scores}
    return q, m2, info
