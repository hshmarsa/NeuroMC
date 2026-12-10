"""Build pointwise, Doppler-broadened reaction tables from ENDF/B-VIII.0 files.

Pipeline for one nuclide (see build_nuclide):
  1. read every MF3 section and linearise non lin-lin interpolation ranges;
  2. reconstruct the resolved resonance range (MLBW / Reich-Moore / RML-KRM3)
     on an adaptively refined grid (relative linearisation tolerance `tol`)
     and add it to the MF3 backgrounds (MT1, MT2, MT102, MT51 if RML);
  3. add infinitely-dilute unresolved averages where LSSF = 0;
  4. Doppler broaden (exact free-gas kernel) every exothermic channel below
     E_b (20 keV or the top of the resolved range for resonant nuclides,
     1 keV for smooth light nuclides);
  5. group reactions into transport channels and recompute the total as the
     sum of partials (exactly consistent reaction probabilities); the
     difference with the evaluated MT1 is kept as a data diagnostic.

Transport channel types (RT_*) and the physics approximations attached to them
are documented in DECISION_LOG.md (D-002 data processing, D-003 kinematics,
D-008 thermal treatment, D-015 evaluated-file conventions).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .endf import ENDFFile, Tab1
from . import resonance as rs
from .doppler import broaden

RT_ELASTIC, RT_LEVEL, RT_CONTINUUM, RT_CAPTURE, RT_ABSORB = 0, 1, 2, 3, 4
RT_NAMES = {0: "elastic", 1: "discrete inelastic", 2: "continuum n-emission",
            3: "capture (n,g)", 4: "other absorption"}

# number of outgoing neutrons for neutron-emitting non-elastic reactions (ENDF MT list)
MULTIPLICITY = {5: 1, 11: 2, 16: 2, 17: 3, 22: 1, 23: 1, 24: 2, 25: 3, 28: 1, 29: 1,
                30: 2, 32: 1, 33: 1, 34: 1, 35: 1, 36: 1, 37: 4, 41: 2, 42: 3, 44: 1,
                45: 1, 91: 1}
ABS_FAMILIES = {103: range(600, 650), 104: range(650, 700), 105: range(700, 750),
                106: range(750, 800), 107: range(800, 850)}
ABS_SINGLE = list(range(108, 118))

E_MIN, E_MAX = 1.0e-5, 2.0e7
T_ROOM = 293.6  # K


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def tab_points(tab: Tab1, eps: float = 1e-9):
    """Tabulated points with discontinuities preserved.

    ENDF TAB1 encodes a step at x_d by two consecutive points with the same
    abscissa (left value then right value).  Merging them (np.unique) would turn
    the step into a spurious linear ramp over the whole preceding interval.
    The left point is moved to x_d (1 - eps) and keeps the left-side value."""
    x = tab.x.astype(float).copy()
    y = tab.y.astype(float).copy()
    dup = np.flatnonzero(np.diff(x) == 0.0)
    for i in dup:
        x[i] = x[i] * (1.0 - eps)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    keep = np.concatenate([[True], np.diff(x) > 0])
    return x[keep], y[keep]


def linearize_tab(tab: Tab1, tol: float = 1e-3, max_iter: int = 30):
    """Points (x, y) such that lin-lin interpolation reproduces the TAB1 law
    (discontinuities preserved, see tab_points)."""
    x, y = tab_points(tab)
    if tab.is_linlin() or len(x) < 2:
        return x, y
    for _ in range(max_iter):
        xm = 0.5 * (x[:-1] + x[1:])
        ym = tab(xm)
        ylin = 0.5 * (y[:-1] + y[1:])
        bad = np.abs(ym - ylin) > tol * np.maximum(np.abs(ym), 1e-30)
        bad &= (x[1:] - x[:-1]) > 1e-9 * x[1:]
        if not bad.any():
            break
        x = np.concatenate([x, xm[bad]])
        y = np.concatenate([y, ym[bad]])
        o = np.argsort(x)
        x, y = x[o], y[o]
    return x, y


def adaptive_refine(x0, func, tol=1e-3, max_iter=40):
    """Refine grid until midpoint linear-interpolation error < tol (relative)
    for every channel returned by func (array shape (n_ch, n))."""
    x = np.unique(x0)
    F = func(x)
    active = np.arange(len(x) - 1)
    for _ in range(max_iter):
        if active.size == 0:
            break
        xa, xb = x[active], x[active + 1]
        keep = (xb - xa) > 1e-10 * xb
        active = active[keep]
        if active.size == 0:
            break
        xm = 0.5 * (x[active] + x[active + 1])
        Fm = func(xm)
        Flin = 0.5 * (F[:, active] + F[:, active + 1])
        err = np.abs(Fm - Flin) > tol * np.maximum(np.abs(Fm), 1e-12)
        bad = err.any(axis=0)
        # insert all midpoints (they are exact values), keep refining bad ones
        xn = np.concatenate([x, xm])
        Fn = np.concatenate([F, Fm], axis=1)
        o = np.argsort(xn, kind="stable")
        x, F = xn[o], Fn[:, o]
        pos = np.searchsorted(x, xm[bad])
        active = np.unique(np.concatenate([pos - 1, pos]))
        active = active[(active >= 0) & (active < len(x) - 1)]
    return x, F


def thin_grid(E, Y, tol=1e-3, abs_floor=1e-7, max_pass=200):
    """Remove grid points while lin-lin interpolation between kept points
    reproduces every ORIGINAL point of every row of Y within
    tol*|y| + abs_floor.  Returns boolean mask of kept points."""
    n = len(E)
    keep = np.ones(n, dtype=bool)
    Y = np.atleast_2d(Y)
    thr = tol * np.abs(Y) + abs_floor
    allidx = np.arange(n)
    for _ in range(max_pass):
        changed = False
        for parity in (1, 2):
            idx = np.flatnonzero(keep)
            if len(idx) < 3:
                break
            cpos = np.arange(parity, len(idx) - 1, 2)
            if cpos.size == 0:
                continue
            cand = idx[cpos]
            left, right = idx[cpos - 1], idx[cpos + 1]
            # every original point strictly between left and right
            seg = np.searchsorted(left, allidx, side="right") - 1
            valid = (seg >= 0)
            seg_c = np.clip(seg, 0, len(left) - 1)
            valid &= (allidx > left[seg_c]) & (allidx < right[seg_c])
            pts = allidx[valid]
            s = seg_c[valid]
            l, r = left[s], right[s]
            t = (E[pts] - E[l]) / (E[r] - E[l])
            interp = Y[:, l] + t[None, :] * (Y[:, r] - Y[:, l])
            bad_pt = (np.abs(interp - Y[:, pts]) > thr[:, pts]).any(axis=0)
            bad_seg = np.zeros(len(left), dtype=bool)
            np.logical_or.at(bad_seg, s, bad_pt)
            ok = ~bad_seg
            if ok.any():
                keep[cand[ok]] = False
                changed = True
        if not changed:
            break
    return keep


def resonance_points(er, gtot, el, eh):
    offs = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 50])
    offs = np.concatenate([-offs[1:][::-1], offs])
    pts = (er[:, None] + 0.5 * gtot[:, None] * offs[None, :]).ravel()
    return pts[(pts > el) & (pts < eh)]


# ----------------------------------------------------------------------------
@dataclass
class NuclideData:
    name: str
    za: int
    awr: float
    E: np.ndarray                 # energy grid (eV)
    xs: np.ndarray                # (n_react, n_E) barns at T
    rtype: np.ndarray             # transport channel type
    q: np.ndarray                 # Q value (eV), level/threshold reactions
    mult: np.ndarray              # neutron multiplicity
    mts: list                     # list of tuple(MT,...) grouped in each channel
    total: np.ndarray             # sum of partial channels
    special: dict                 # MT -> xs on E (tally reactions, e.g. 102, 103, 107, 16)
    meta: dict

    def save(self, path):
        path = Path(path)
        sp_keys = sorted(self.special)
        np.savez_compressed(
            path, E=self.E, xs=self.xs, rtype=self.rtype, q=self.q, mult=self.mult,
            total=self.total, special=np.array([self.special[k] for k in sp_keys]) if sp_keys else np.zeros((0, len(self.E))),
            special_mt=np.array(sp_keys, dtype=int),
            meta=json.dumps({**self.meta, "name": self.name, "za": self.za, "awr": self.awr,
                             "mts": [list(m) for m in self.mts]}))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        special = {int(k): d["special"][i] for i, k in enumerate(d["special_mt"])}
        return cls(name=meta["name"], za=meta["za"], awr=meta["awr"], E=d["E"], xs=d["xs"],
                   rtype=d["rtype"], q=d["q"], mult=d["mult"],
                   mts=[tuple(m) for m in meta["mts"]], total=d["total"],
                   special=special, meta=meta)


def _resolved_funcs(f: ENDFFile):
    """List of (el, eh, func(E)->dict MT->xs, er, gtot, label)."""
    out = []
    try:
        res, unres, info = f.resonances()
        for rr in res:
            func = (lambda E, rr=rr: dict(zip((2, 102), rs.mlbw(rr, E)))) if rr.lrf == 2 else \
                   (lambda E, rr=rr: dict(zip((2, 102), rs.reich_moore(rr, E))))
            er = np.concatenate([lv["er"] for lv in rr.lvalues])
            if rr.lrf == 2:
                gt = np.concatenate([lv["gn"] + lv["gg"] + lv["gf"] for lv in rr.lvalues])
            else:
                gt = np.concatenate([lv["gn"] + lv["gg"] for lv in rr.lvalues])
            out.append((rr.el, rr.eh, func, er, gt, {2: "MLBW", 3: "Reich-Moore"}[rr.lrf]))
        return out, unres, info
    except NotImplementedError:
        info7 = rs.parse_rml(f)
        if info7 is None:
            raise
        er = np.concatenate([g["er"] for g in info7["groups"]])
        gt = np.concatenate([np.abs(g["gam"]).sum(axis=1) for g in info7["groups"]])
        func = lambda E, info7=info7: rs.rml(info7, E)
        return [(info7["el"], info7["eh"], func, er, gt, "RML (KRM=3)")], [], {"lrf7": True}


def build_nuclide(path, name=None, T=T_ROOM, tol=1e-3, log=print) -> NuclideData:
    path = Path(path)
    f = ENDFFile.read(path)
    name = name or path.stem
    awr = f.awr
    meta = {"file": path.name, "library": "ENDF/B-VIII.0", "mat": f.mat, "T_K": T,
            "tol": tol, "notes": []}
    # ---------------- 1. MF3
    mf3 = {}
    grid_parts = []
    for mt in f.mts(3):
        qm, qi, lr, tab = f.mf3(mt)
        xl, yl = linearize_tab(tab, tol)
        mf3[mt] = dict(qm=qm, qi=qi, lr=lr, tab=tab, x=xl, y=yl)
        grid_parts.append(xl)
    # ---------------- 2. resonances
    rfuncs, unres, rinfo = _resolved_funcs(f)
    for (el, eh, func, er, gt, label) in rfuncs:
        lo, hi = max(el, E_MIN), min(eh, E_MAX)
        ndec = np.log10(hi / lo)
        x0 = np.unique(np.concatenate([
            np.logspace(np.log10(lo), np.log10(hi), int(100 * ndec) + 2),
            resonance_points(er, np.abs(gt), lo, hi)]))
        x0 = x0[(x0 >= lo) & (x0 < hi)]

        def fvec(E, func=func):
            d = func(E)
            return np.array([d[k] for k in sorted(d)])
        xr, _ = adaptive_refine(x0, fvec, tol=tol)
        grid_parts.append(xr)
        meta["notes"].append(f"resolved {label} [{el:g},{eh:g}] eV: {len(er)} resonances, "
                             f"{len(xr)} reconstruction points")
    for ur in unres:
        if ur.lssf == 1:
            meta["notes"].append(f"unresolved [{ur.el:g},{ur.eh:g}] LSSF=1: MF3 used as is")
            continue
        lo, hi = ur.el, ur.eh
        es = [s["es"] for s in ur.jsequences if s["es"] is not None]
        xu = np.unique(np.concatenate([np.logspace(np.log10(lo), np.log10(hi), 60)] + es))
        xu = xu[(xu >= lo) & (xu <= hi)]
        grid_parts.append(xu)
    E = np.unique(np.concatenate(grid_parts))
    E = E[(E >= E_MIN) & (E <= E_MAX)]
    # ---------------- evaluate MF3 on the union grid
    sig = {mt: np.interp(E, d["x"], d["y"], left=0.0, right=0.0) for mt, d in mf3.items()}
    for mt in sig:  # exact zero outside the tabulated range (thresholds)
        d = mf3[mt]
        sig[mt][(E < d["x"][0]) | (E > d["x"][-1])] = 0.0
    # ---------------- add resolved contributions
    for (el, eh, func, er, gt, label) in rfuncs:
        m = (E >= el) & (E < eh)
        d = func(E[m])
        for mt, v in d.items():
            sig.setdefault(mt, np.zeros_like(E))
            sig[mt][m] += v
            sig.setdefault(1, np.zeros_like(E))
            sig[1][m] += v
    # ---------------- unresolved (LSSF=0) averages
    for ur in unres:
        if ur.lssf == 1:
            continue
        m = (E >= ur.el) & (E < ur.eh)
        el_avg, cap_avg = rs.urr_average(ur, E[m])
        for mt, v in ((2, el_avg), (102, cap_avg)):
            sig.setdefault(mt, np.zeros_like(E))
            sig[mt][m] += v
            sig[1][m] += v
        meta["notes"].append(f"unresolved [{ur.el:g},{ur.eh:g}] LSSF=0: averages added")
    sig0 = {k: v.copy() for k, v in sig.items()}  # 0 K values (diagnostics)
    # ---------------- Doppler broadening
    Eb = min(2.0e4, max(eh for (_, eh, *_r) in rfuncs)) if rfuncs else 1.0e3
    mb = E < Eb
    broadened = []
    for mt, v in sig.items():
        if mt == 1:
            continue
        if v[0] > 0.0:
            v[mb] = broaden(E, v, awr, T, E_out=E[mb])
            broadened.append(mt)
    meta["doppler"] = {"T_K": T, "E_b_eV": Eb, "mts": sorted(broadened),
                       "kernel": "exact free-gas (SIGMA1-type), numerical quadrature"}
    # ---------------- assemble transport channels
    rows, rtype, q, mult, mts = [], [], [], [], []

    def add(v, t, qq, mm, mtl):
        rows.append(v)
        rtype.append(t)
        q.append(qq)
        mult.append(mm)
        mts.append(tuple(mtl))

    add(sig[2], RT_ELASTIC, 0.0, 1, [2])
    levels = [mt for mt in range(51, 91) if mt in sig]
    for mt in levels:
        add(sig[mt], RT_LEVEL, mf3[mt]["qi"], 1, [mt])
    if 91 in sig:
        add(sig[91], RT_CONTINUUM, mf3[91]["qi"], 1, [91])
    if not levels and 91 not in sig and 4 in sig:
        add(sig[4], RT_CONTINUUM, mf3[4]["qi"], 1, [4])
        meta["notes"].append("MT4 used as continuum (no discrete levels given)")
    for mt, m in sorted(MULTIPLICITY.items()):
        if mt == 91 or mt not in sig:
            continue
        add(sig[mt], RT_CONTINUUM, mf3[mt]["qi"], m, [mt])
    if 102 in sig:
        add(sig[102], RT_CAPTURE, mf3.get(102, {"qi": 0.0})["qi"], 0, [102])
    absorb = np.zeros_like(E)
    abs_mts = []
    special = {}
    for parent, fam in ABS_FAMILIES.items():
        if parent in sig:
            absorb += sig[parent]
            abs_mts.append(parent)
            special[parent] = sig[parent].copy()
        else:
            kids = [mt for mt in fam if mt in sig]
            if kids:
                v = np.sum([sig[mt] for mt in kids], axis=0)
                absorb += v
                abs_mts.extend(kids)
                special[parent] = v
    for mt in ABS_SINGLE:
        if mt in sig:
            if mt == 113 and 700 in sig:
                # B-10 (ENDF/B-VIII.0) MF1 history: "Change MT=113 (10B+n->t2a) to MT=700";
                # the legacy MT113 copy is redundant with MT700 and breaks MT3/MT1.
                meta["notes"].append("MT113 ignored (redundant with MT700, see MF1 history)")
                continue
            absorb += sig[mt]
            abs_mts.append(mt)
    if abs_mts:
        add(absorb, RT_ABSORB, 0.0, 0, abs_mts)
    if 102 in sig:
        special[102] = sig[102].copy()
    if 16 in sig:
        special[16] = sig[16].copy()
    xs = np.array(rows)
    neg = xs < 0
    if neg.any():
        meta["notes"].append(f"{int(neg.sum())} negative partial values set to 0 "
                             f"(min {float(xs[neg].min()):.3g} b)")
    xs[neg] = 0.0
    # ---------------- 0 K diagnostics on the full (unthinned) grid
    e0 = 0.0253
    meta["thermal_0K"] = {str(k): float(np.interp(e0, E, sig0[k])) for k in (1, 2, 102) if k in sig0}
    if 102 in sig0:
        m = E >= 0.5
        meta["RI_capture_0K_0.5eV_20MeV"] = float(np.trapezoid(sig0[102][m], np.log(E[m])))
    # ---------------- thinning (controls interpolation error on all original points)
    sp_keys = sorted(special)
    stack = np.vstack([xs] + [np.maximum(special[k], 0.0)[None, :] for k in sp_keys])
    keep = thin_grid(E, stack, tol=tol)
    meta["n_points_before_thinning"] = int(len(E))
    E = E[keep]
    xs = xs[:, keep]
    for k in sp_keys:
        special[k] = np.maximum(special[k][keep], 0.0)
    sig = {k: v[keep] for k, v in sig.items()}
    sig0 = {k: v[keep] for k, v in sig0.items()}
    total = xs.sum(axis=0)
    # ---------------- diagnostics
    mt1 = sig.get(1)
    if mt1 is not None:
        # MT1 is not broadened: compare above E_b only
        mm = (E >= Eb) & (mt1 > 0)
        rel = np.abs(total[mm] - mt1[mm]) / mt1[mm]
        meta["sum_rule_max_rel_dev_above_Eb"] = float(rel.max()) if rel.size else 0.0
        if rel.size:
            j = int(np.argmax(rel))
            meta["sum_rule_worst"] = {"E": float(E[mm][j]), "MT1": float(mt1[mm][j]),
                                      "sum": float(total[mm][j]),
                                      "abs_dev_b": float(total[mm][j] - mt1[mm][j])}
            meta["sum_rule_max_abs_dev_b"] = float(np.max(np.abs(total[mm] - mt1[mm])))
        meta["sum_rule_p99_rel_dev_above_Eb"] = float(np.percentile(rel, 99)) if rel.size else 0.0
    meta["thermal_T"] = {"elastic": float(np.interp(e0, E, sig[2])),
                         "capture": float(np.interp(e0, E, sig.get(102, np.zeros_like(E)))),
                         "total": float(np.interp(e0, E, total))}
    meta["n_points"] = int(len(E))
    meta["n_channels"] = int(len(rows))
    log(f"  {name}: {len(E)} points, {len(rows)} channels, thermal(0K) {meta['thermal_0K']}")
    za = int(round(f.za))
    return NuclideData(name=name, za=za, awr=awr, E=E, xs=xs, rtype=np.array(rtype, dtype=np.int64),
                       q=np.array(q, dtype=float), mult=np.array(mult, dtype=np.int64), mts=mts,
                       total=total, special=special, meta=meta)
