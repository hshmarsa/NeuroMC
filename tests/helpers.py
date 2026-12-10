"""Synthetic data sets for kernel tests (independent of the evaluated data)."""

import numpy as np

from neuromc import transport as tr
from neuromc.geometry import RECT, ANNULUS


def synthetic_xs(sig_s=0.0, sig_c=0.0, awr=1e6, n_mat=5):
    """One nuclide with constant elastic sig_s and capture sig_c (barns) on
    [1e-5, 2e7] eV; every material index points to it with N = 1 atom/(b cm)
    so that Sigma = sigma (1/cm)."""
    E = np.array([1e-5, 2e7])
    xs = np.array([[sig_s, sig_s], [sig_c, sig_c]], dtype=float)
    tot = xs.sum(0)
    i64 = lambda a: np.asarray(a, dtype=np.int64)
    f64 = lambda a: np.asarray(a, dtype=np.float64)
    mat_E = np.tile(E, n_mat)
    mat_St = np.tile(tot, n_mat)
    return (f64(E), i64([0]), i64([2]), f64(tot), f64(xs.ravel()), i64([0]), i64([0]), i64([2]),
            f64([awr]), i64([tr.RT_ELASTIC, tr.RT_CAPTURE]), f64([0.0, 0.0]), f64([1.0, 0.0]),
            i64(np.arange(n_mat)), i64(np.ones(n_mat)), i64(np.zeros(n_mat)), f64(np.ones(n_mat)),
            f64(mat_E), i64(np.arange(n_mat) * 2), i64(np.full(n_mat, 2)), f64(mat_St))


def synthetic_tfs(sig_c):
    """Tally function 0 = capture Sigma_c, 1..6 = 0."""
    E = np.array([1e-5, 2e7])
    ys = [np.full(2, float(sig_c))] + [np.zeros(2)] * tr.N_ACT
    return (np.tile(E, len(ys)), np.concatenate(ys), np.arange(len(ys), dtype=np.int64) * 2,
            np.full(len(ys), 2, dtype=np.int64))


def disc_geometry(R, flag=tr.FLAG_TARGET, mat=0):
    ctype = np.array([ANNULUS], dtype=np.int64)
    cp = np.array([[0.0, 0.0, 0.0, R]])
    return (ctype, cp, np.array([mat], dtype=np.int64), np.array([flag], dtype=np.int64),
            np.zeros(0), np.zeros(0), np.array([[0.0, 0.0, R]]))


def base_opt(src=(0.0, 0.0), emax=2e7):
    opt = np.zeros(20)
    opt[0] = 8.617333262e-5 * 293.6
    opt[1] = 0.0            # no free gas in synthetic tests unless set
    opt[2], opt[3] = 0.25, 0.5
    opt[4], opt[5] = 45.0, 55.0
    opt[6] = 1.25
    opt[7], opt[8] = 1e-5, 2e7
    opt[9], opt[10] = src
    opt[11], opt[12], opt[13] = 0.7, 26.01, emax
    opt[14] = 20.0
    return opt


def base_iopt(implicit=False, nfe=10, neb=10):
    iopt = np.zeros(10, dtype=np.int64)
    iopt[0] = int(implicit)
    iopt[4] = nfe
    iopt[5] = neb
    iopt[7] = 100
    return iopt


def run(geo, xs, tfs, opt, iopt, n=100000, seed=1, n_batch=8, imp_x=None, imp_val=None, sb=None):
    nt = tr.N_SCALAR + tr.N_MAT + 2 * tr.N_ACT * iopt[4] + 3 * iopt[5]
    imp_x = np.zeros(0) if imp_x is None else np.asarray(imp_x, float)
    imp_val = np.ones(1) if imp_val is None else np.asarray(imp_val, float)
    if sb is None:
        sb = (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    S1, S2, S34, DG = tr.run_kernel(n, n_batch, np.uint64(seed), nt, geo, xs, tfs, opt, iopt,
                                    imp_x, imp_val, *sb, np.zeros((1, 6)))
    return S1.sum(0), S2.sum(0), DG.sum(0)
