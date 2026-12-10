"""Tests of the statistical estimators (independent histories)."""

import numpy as np
import pytest

from neuromc import transport as tr
from neuromc.statistics import mean_sem, vov, histories_needed
from helpers import synthetic_xs, synthetic_tfs, disc_geometry, base_opt, base_iopt, run


def test_mean_sem_and_vov_match_direct_formulas():
    rng = np.random.default_rng(0)
    x = rng.exponential(2.0, size=50_000) * (rng.random(50_000) < 0.1)   # sparse heavy-ish scores
    N = x.size
    m, sem, rel = mean_sem(x.sum(), (x * x).sum(), N)
    assert m == pytest.approx(x.mean())
    assert sem == pytest.approx(x.std(ddof=1) / np.sqrt(N))
    d = x - x.mean()
    direct = (d ** 4).sum() / ((d ** 2).sum()) ** 2 - 1 / N
    v = vov(x.sum(), (x ** 2).sum(), (x ** 3).sum(), (x ** 4).sum(), N)
    assert v == pytest.approx(direct, rel=1e-6)


def test_relative_error_scales_as_one_over_sqrt_n():
    xs = synthetic_xs(sig_s=1.0, sig_c=0.2, awr=12.0)
    tfs = synthetic_tfs(0.2)
    rels = []
    for n in (20_000, 80_000, 320_000):
        S1, S2, _ = run(disc_geometry(1.0), xs, tfs, base_opt(), base_iopt(), n=n, seed=n)
        _, _, rel = mean_sem(S1[tr.T_TL], S2[tr.T_TL], n)
        rels.append(rel)
    r = np.array(rels)
    assert r[0] / r[1] == pytest.approx(2.0, rel=0.1)
    assert r[1] / r[2] == pytest.approx(2.0, rel=0.1)


def test_seed_to_seed_spread_consistent_with_sem():
    xs = synthetic_xs(sig_s=1.0, sig_c=0.2, awr=12.0)
    tfs = synthetic_tfs(0.2)
    n = 20_000
    means, sems = [], []
    for seed in range(1, 31):
        S1, S2, _ = run(disc_geometry(1.0), xs, tfs, base_opt(), base_iopt(), n=n, seed=1000 + seed)
        m, s, _ = mean_sem(S1[tr.T_TL], S2[tr.T_TL], n)
        means.append(m)
        sems.append(s)
    spread = np.std(means, ddof=1)
    # 30 replicas: the empirical spread of the means agrees with the mean sem within ~30 %
    assert spread / np.mean(sems) == pytest.approx(1.0, abs=0.35)


def test_histories_needed():
    assert histories_needed(0.30, 1000, 0.15) == 4000
