"""Statistical estimators from per-history sums.

For a tally with per-history scores x_1..x_N (independent histories):
  mean  m = S1/N
  s^2   = (S2 - N m^2)/(N-1)                (sample variance of x)
  sem   = s / sqrt(N)                       (standard error of the mean)
  R     = sem / m                           (relative error)
  VOV   = sum (x-m)^4 / [sum (x-m)^2]^2 - 1/N   (MCNP variance of the variance)
  FOM   = 1 / (R^2 T)                       (T = wall-clock time of the run)
Batch means (independent batches of equal size) give a second, cruder estimate
of sem used as a cross-check (tests/test_statistics.py).
"""

from __future__ import annotations

import numpy as np


def mean_sem(S1, S2, N):
    S1 = np.asarray(S1, dtype=float)
    S2 = np.asarray(S2, dtype=float)
    m = S1 / N
    var = (S2 - N * m * m) / max(N - 1, 1)
    var = np.maximum(var, 0.0)
    sem = np.sqrt(var / N)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(m != 0, sem / np.abs(m), np.inf)
    return m, sem, rel


def vov(S1, S2, S3, S4, N):
    m = S1 / N
    num = S4 - 4 * m * S3 + 6 * m * m * S2 - 3 * N * m ** 4
    den = (S2 - N * m * m) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den - 1.0 / N, np.inf)


def fom(rel, T):
    with np.errstate(divide="ignore"):
        return 1.0 / (np.asarray(rel) ** 2 * T)


def batch_sem(batch_S1, batch_N):
    """Standard error from batch means (batches weighted equally; sizes ~equal)."""
    bm = np.asarray(batch_S1) / np.asarray(batch_N)[:, None] if np.ndim(batch_S1) == 2 else \
        np.asarray(batch_S1) / np.asarray(batch_N)
    nb = bm.shape[0]
    return bm.mean(axis=0), bm.std(axis=0, ddof=1) / np.sqrt(nb)


def histories_needed(rel_obtained, n_obtained, rel_target=0.15):
    """N required for a target relative error assuming R ~ 1/sqrt(N)."""
    return int(np.ceil(n_obtained * (rel_obtained / rel_target) ** 2))
