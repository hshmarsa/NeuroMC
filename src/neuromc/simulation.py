"""High-level driver: configuration -> kernel call -> statistics.

Statistics are computed from per-HISTORY scores (one source neutron and all its
progeny), never from individual collisions (statistics.py).  Normalisation: every
tally is per source neutron (2D model: per neutron of the equivalent line source,
D-007).  Audit additions (2026-12-10): explicit error on source-sampling failures
(P1-01), feasibility check of source-biasing energy classes, record of the RNG
sub-stream window modulo 2^39 and of the random numbers drawn per history (P1-03).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass, field, asdict

import numpy as np

from . import transport as tr
from .cross_sections import build_xsdata, ACTIVATION_REACTIONS, XSData
from .doppler import K_BOLTZMANN_EV
from .geometry import build_geometry
from .statistics import mean_sem, vov, fom

SCALAR_NAMES = ["T_capture_TL", "T_capture_COL", "T_capture_AN", "D_counts_EV", "D_counts_AN",
                "D_current", "leakage_weight", "absorbed_weight"]
MAT_NAMES = ["PE", "BPE", "Cd", "Fe", "In115"]
# names of transport.py diag[k]; all are summed over batches except the max of k = 10
DIAG_NAMES = ["collisions", "lost", "z_escape_weight", "multi_D_entries", "splits", "roulette_kills",
              "bank_overflow", "segments", "multiplicity_weight_created", "source_sampling_failures",
              "max_draws_per_history", "histories_over_stride"]
N_SUBSTREAMS = 2 ** 63 // tr.STRIDE        # = 2^39 distinct per-history sub-streams (D-014)


def stream_window(stream_offset: int, n_hist: int):
    """First global history index modulo 2^39 and whether the block wraps around.
    Two runs share random numbers iff their [start, start + N) windows overlap modulo 2^39."""
    start = int(stream_offset) % N_SUBSTREAMS
    return start, (int(stream_offset) + int(n_hist)) > N_SUBSTREAMS


def check_source_bias_classes(sb_e, q2, p2, max_tries=None, tol=1e-12):
    """Feasibility of the energy-class rejection in transport.sample_source: for every class
    with q > 0, the probability that MAX_SOURCE_REJECT consecutive Watt samples all miss the
    class must be < tol (otherwise a source-sampling failure could occur)."""
    max_tries = max_tries or tr.MAX_SOURCE_REJECT
    pE = p2.sum(axis=1)
    pE = pE / pE.sum()
    qE = q2.sum(axis=1)
    for i in range(len(pE)):
        if qE[i] <= 0:
            continue
        P = float(pE[i])
        logfail = 0.0 if P <= 0 else (max_tries * math.log1p(-P) if P < 1 else -math.inf)
        if logfail > math.log(tol):
            raise ValueError(f"source bias: energy class [{sb_e[i]:.3g}, {sb_e[i + 1]:.3g}) eV has "
                             f"physical probability {P:.3g}; rejection sampling may fail")

WATT_A, WATT_B = 0.7, 5.1 ** 2     # MeV, 1/MeV  (chi(E) = 0.00398 sinh(5.1 sqrt E) exp(-E/0.7))


@dataclass
class RunConfig:
    sphere: str = "none"
    target_radius: float = 0.05
    cd_on_hatch: bool = True
    n_hist: int = 100_000
    n_batch: int = 48
    seed: int = 20261210
    implicit_capture: bool = False
    splitting: bool = False
    imp_x: tuple = ()
    imp_val: tuple = ()
    imp_ymax: float = 20.0
    source_bias: dict | None = None
    lab_isotropic: bool = False
    n_fe_bins: int = 10
    n_ebins: int = 120
    e_min_bins: float = 1e-5
    e_max_bins: float = 2e7
    r_spec: float = 1.25
    record: bool = False
    w_rr: float = 0.25
    w_surv: float = 0.5
    maxbank: int = 20000
    T: float = 293.6
    e_freegas_kT: float = 400.0
    source_emax: float = 2.0e7
    bpe_density: float | None = None
    stream_offset: int = 0          # first global history index (disjoint blocks => independent runs)
    label: str = ""


_XS_CACHE: dict = {}


def get_xsdata(bpe_density=None) -> XSData:
    key = bpe_density
    if key not in _XS_CACHE:
        _XS_CACHE[key] = build_xsdata(bpe_density=bpe_density)
    return _XS_CACHE[key]


def kernel_inputs(cfg: RunConfig, xd: XSData):
    geo = build_geometry(cfg.sphere, target_radius=cfg.target_radius, cd_on_hatch=cfg.cd_on_hatch,
                         extra_xlines=tuple(cfg.imp_x))
    xs = (xd.nuc_E, xd.nuc_Eoff, xd.nuc_En, xd.nuc_tot, xd.nuc_xs, xd.nuc_xsoff, xd.nuc_roff,
          xd.nuc_nr, xd.nuc_awr, xd.r_type, xd.r_q, xd.r_mult, xd.mat_noff, xd.mat_nn, xd.mat_nuc,
          xd.mat_dens, xd.mat_E, xd.mat_Eoff, xd.mat_En, xd.mat_St)
    tfs = (xd.tf_E, xd.tf_y, xd.tf_off, xd.tf_n)
    kT = K_BOLTZMANN_EV * cfg.T
    opt = np.zeros(20)
    opt[0] = kT
    opt[1] = cfg.e_freegas_kT * kT
    opt[2] = cfg.w_rr
    opt[3] = cfg.w_surv
    opt[4], opt[5] = 45.0, 55.0
    opt[6] = cfg.r_spec
    opt[7], opt[8] = cfg.e_min_bins, cfg.e_max_bins
    opt[9], opt[10] = 0.0, 45.0
    opt[11], opt[12], opt[13] = WATT_A, WATT_B, cfg.source_emax
    opt[14] = cfg.imp_ymax
    iopt = np.zeros(10, dtype=np.int64)
    iopt[0] = int(cfg.implicit_capture)
    iopt[1] = int(cfg.splitting)
    iopt[2] = int(cfg.source_bias is not None)
    iopt[3] = int(cfg.lab_isotropic)
    iopt[4] = cfg.n_fe_bins
    iopt[5] = cfg.n_ebins
    iopt[6] = int(cfg.record)
    iopt[7] = cfg.maxbank
    iopt[8] = cfg.stream_offset
    imp_x = np.array(cfg.imp_x, dtype=np.float64)
    imp_val = np.array(cfg.imp_val if len(cfg.imp_val) else [1.0], dtype=np.float64)
    if cfg.source_bias is not None:
        sb = cfg.source_bias
        sb_e = np.asarray(sb["e_edges"], dtype=np.float64)
        sb_phi = np.asarray(sb["phi_edges"], dtype=np.float64)
        q = np.asarray(sb["q"], dtype=np.float64).ravel()
        p = np.asarray(sb["p"], dtype=np.float64).ravel()
        q = q / q.sum()
        if np.any((p > 0) & (q <= 0)):
            raise ValueError("source bias: q must be > 0 wherever p > 0 (support condition)")
        check_source_bias_classes(sb_e, q.reshape(sb_e.size - 1, sb_phi.size - 1),
                                  p.reshape(sb_e.size - 1, sb_phi.size - 1))
        sb_cdf = np.cumsum(q)
        sb_cdf[-1] = 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            sb_ratio = np.where(q > 0, p / q, 0.0)
    else:
        sb_e = np.zeros(0)
        sb_phi = np.zeros(0)
        sb_cdf = np.zeros(0)
        sb_ratio = np.zeros(0)
    return geo, xs, tfs, opt, iopt, imp_x, imp_val, sb_e, sb_phi, sb_cdf, sb_ratio


def n_tallies(cfg):
    return tr.N_SCALAR + tr.N_MAT + 2 * tr.N_ACT * cfg.n_fe_bins + 3 * cfg.n_ebins


def simulate(cfg: RunConfig, xd: XSData | None = None, warmup: bool = True) -> dict:
    xd = xd or get_xsdata(cfg.bpe_density)
    geo, xs, tfs, opt, iopt, imp_x, imp_val, sb_e, sb_phi, sb_cdf, sb_ratio = kernel_inputs(cfg, xd)
    nt = n_tallies(cfg)
    rec = np.zeros((cfg.n_hist if cfg.record else 1, 6))
    if warmup:  # compile outside the timed region (different seed, discarded)
        tr.run_kernel(8, 2, np.uint64(1), nt, geo.arrays(), xs, tfs, opt, iopt, imp_x, imp_val,
                      sb_e, sb_phi, sb_cdf, sb_ratio, np.zeros((8 if cfg.record else 1, 6)))
    t0 = time.perf_counter()
    S1, S2, S34, DG = tr.run_kernel(cfg.n_hist, cfg.n_batch, np.uint64(cfg.seed), nt, geo.arrays(), xs,
                                    tfs, opt, iopt, imp_x, imp_val, sb_e, sb_phi, sb_cdf, sb_ratio, rec)
    T = time.perf_counter() - t0
    N = cfg.n_hist
    dsum = DG.sum(0)
    diag = {name: float(dsum[k]) for k, name in enumerate(DIAG_NAMES)}
    diag["max_draws_per_history"] = float(DG[:, 10].max())
    if diag["source_sampling_failures"] > 0:
        raise RuntimeError(f"{diag['source_sampling_failures']:.0f} source-sampling failures "
                           "(rejection exhausted): results would be biased, run discarded")
    if diag["histories_over_stride"] > 0:
        warnings.warn(f"{diag['histories_over_stride']:.0f} histories drew more than STRIDE = "
                      f"{tr.STRIDE} random numbers (overlap with the next sub-stream)", RuntimeWarning)
    s_start, s_wrap = stream_window(cfg.stream_offset, N)
    per = (N + cfg.n_batch - 1) // cfg.n_batch
    batch_n = np.array([max(0, min(N, (b + 1) * per) - b * per) for b in range(cfg.n_batch)])
    s1, s2 = S1.sum(0), S2.sum(0)
    m, sem, rel = mean_sem(s1, s2, N)
    ns, nm, nf, ne = tr.N_SCALAR, tr.N_MAT, cfg.n_fe_bins, cfg.n_ebins
    sl = {}
    o = 0
    for name, size in [("scalar", ns), ("absorbed_by_material", nm), ("act_TL", tr.N_ACT * nf),
                       ("act_COL", tr.N_ACT * nf), ("flux_spec_r<rspec", ne), ("D_entry_spec", ne),
                       ("flux_spec_target", ne)]:
        sl[name] = slice(o, o + size)
        o += size
    S3, S4 = S34[:, 0, :].sum(0), S34[:, 1, :].sum(0)
    res = {
        "config": asdict(cfg), "N": N, "time_s": T, "hist_per_s": N / T,
        "scalars": {}, "diag": diag,
        "rng": {"stride": tr.STRIDE, "n_substreams": N_SUBSTREAMS, "window_start_mod_2^39": s_start,
                "window_wraps_past_2^39": bool(s_wrap or cfg.stream_offset >= N_SUBSTREAMS)},
        "geometry": {"names": geo.names, **{k: (v if not isinstance(v, tuple) else list(v))
                                             for k, v in geo.description.items()}},
        "act_labels": [a[0] for a in ACTIVATION_REACTIONS],
    }
    vv = vov(s1[:ns], s2[:ns], S3, S4, N)
    for i, name in enumerate(SCALAR_NAMES):
        res["scalars"][name] = {"mean": float(m[i]), "sem": float(sem[i]), "rel": float(rel[i]),
                                "vov": float(vv[i]), "fom": float(fom(rel[i], T)) if np.isfinite(rel[i]) else 0.0,
                                "nonzero_batches": int((S1[:, i] != 0).sum())}
        bm = S1[:, i] / np.maximum(batch_n, 1)
        res["scalars"][name]["batch_sem"] = float(bm.std(ddof=1) / np.sqrt(len(bm)))
    res["absorbed_by_material"] = {MAT_NAMES[k]: float(m[sl["absorbed_by_material"]][k]) for k in range(nm)}
    for key in ("act_TL", "act_COL"):
        res[key] = {"mean": m[sl[key]].reshape(tr.N_ACT, nf).tolist(),
                    "sem": sem[sl[key]].reshape(tr.N_ACT, nf).tolist()}
    edges = np.logspace(np.log10(cfg.e_min_bins), np.log10(cfg.e_max_bins), ne + 1)
    res["e_edges"] = edges.tolist()
    for key in ("flux_spec_r<rspec", "D_entry_spec", "flux_spec_target"):
        res[key] = {"mean": m[sl[key]].tolist(), "sem": sem[sl[key]].tolist()}
    res["fe_edges"] = np.linspace(45.0, 55.0, nf + 1).tolist()
    res["batch"] = {"n": batch_n.tolist(), "S1": S1[:, :ns].tolist(), "S2": S2[:, :ns].tolist()}
    if cfg.record:
        res["_rec"] = rec
    return res


def save_result(res: dict, path):
    out = {k: v for k, v in res.items() if not k.startswith("_")}
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
