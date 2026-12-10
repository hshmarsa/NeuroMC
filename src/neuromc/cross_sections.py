"""Macroscopic cross sections and flat data layout for the Numba transport kernel.

Sigma_t(material, E) = sum_i N_i sigma_t,i(E), tabulated on the union grid of
the material's nuclides (lin-lin interpolation, exact at every nuclide point).
Reaction selection at a collision uses the nuclide grids directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .materials import build_materials, MATERIAL_ORDER
from .nuclear_data import NuclideData, RT_CAPTURE

ROOT = Path(__file__).resolve().parents[2]
NUC_DIR = ROOT / "data" / "processed" / "nuclides"

# Activation reactions scored in the iron of the hatch (DECISION_LOG D-004)
ACTIVATION_REACTIONS = [
    # label, nuclide, MT key in NuclideData.special, product, half-life text
    ("54Fe(n,g)55Fe", "Fe54", 102, "Fe-55"),
    ("58Fe(n,g)59Fe", "Fe58", 102, "Fe-59"),
    ("54Fe(n,p)54Mn", "Fe54", 103, "Mn-54"),
    ("56Fe(n,p)56Mn", "Fe56", 103, "Mn-56"),
    ("54Fe(n,a)51Cr", "Fe54", 107, "Cr-51"),
    ("56Fe(n,2n)55Fe", "Fe56", 16, "Fe-55"),
]


def interp(E, x, y):
    return np.interp(E, x, y)


@dataclass
class XSData:
    """Flat arrays consumed by the numba kernel (see transport.py)."""
    nuc_names: list
    mat_names: list
    nuc_E: np.ndarray
    nuc_Eoff: np.ndarray
    nuc_En: np.ndarray
    nuc_tot: np.ndarray
    nuc_xs: np.ndarray
    nuc_xsoff: np.ndarray
    nuc_roff: np.ndarray
    nuc_nr: np.ndarray
    nuc_awr: np.ndarray
    r_type: np.ndarray
    r_q: np.ndarray
    r_mult: np.ndarray
    mat_noff: np.ndarray
    mat_nn: np.ndarray
    mat_nuc: np.ndarray
    mat_dens: np.ndarray
    mat_E: np.ndarray
    mat_Eoff: np.ndarray
    mat_En: np.ndarray
    mat_St: np.ndarray
    mat_Sa: np.ndarray          # macroscopic absorption (capture + other absorption)
    tf_E: np.ndarray            # tally functions (macroscopic, 1/cm)
    tf_y: np.ndarray
    tf_off: np.ndarray
    tf_n: np.ndarray
    tf_labels: list
    materials: dict
    nuclides: dict


def load_nuclides(names):
    return {n: NuclideData.load(NUC_DIR / f"{n}.npz") for n in names}


def build_xsdata(bpe_density=None, materials=None) -> XSData:
    mats = materials or build_materials(bpe_density=bpe_density)
    mat_names = list(MATERIAL_ORDER)
    nuc_names = sorted({n for m in mat_names for n in mats[m].atom_density})
    nucs = load_nuclides(nuc_names)
    # ---- nuclide blocks
    E_l, tot_l, xs_l, rt, rq, rm = [], [], [], [], [], []
    Eoff, En, xsoff, roff, nr, awr = [], [], [], [], [], []
    e0 = x0 = r0 = 0
    for n in nuc_names:
        d = nucs[n]
        Eoff.append(e0); En.append(len(d.E)); e0 += len(d.E)
        E_l.append(d.E); tot_l.append(d.total)
        xsoff.append(x0); x0 += d.xs.size
        xs_l.append(d.xs.ravel())
        roff.append(r0); nr.append(d.xs.shape[0]); r0 += d.xs.shape[0]
        rt.extend(d.rtype.tolist()); rq.extend(d.q.tolist()); rm.extend(d.mult.tolist())
        awr.append(d.awr)
    # ---- materials
    noff, nn, mnuc, mdens = [], [], [], []
    mE_l, mSt_l, mSa_l, mEoff, mEn = [], [], [], [], []
    k0 = m0 = 0
    for m in mat_names:
        comp = mats[m].atom_density
        noff.append(k0); nn.append(len(comp)); k0 += len(comp)
        grid = np.unique(np.concatenate([nucs[n].E for n in comp]))
        St = np.zeros_like(grid)
        Sa = np.zeros_like(grid)
        for n, N in comp.items():
            mnuc.append(nuc_names.index(n)); mdens.append(N)
            d = nucs[n]
            St += N * interp(grid, d.E, d.total)
            absorb = np.zeros_like(d.E)
            for r in range(d.xs.shape[0]):
                if d.rtype[r] in (RT_CAPTURE, 4):
                    absorb += d.xs[r]
            Sa += N * interp(grid, d.E, absorb)
        mEoff.append(m0); mEn.append(len(grid)); m0 += len(grid)
        mE_l.append(grid); mSt_l.append(St); mSa_l.append(Sa)
    # ---- tally functions: 0 = In-115 (n,g) in target; 1.. = activation in Fe
    tfE, tfy, tfoff, tfn, labels = [], [], [], [], []
    t0 = 0

    def add_tf(E, y, label):
        nonlocal t0
        tfE.append(E); tfy.append(y); tfoff.append(t0); tfn.append(len(E)); t0 += len(E)
        labels.append(label)

    inn = nucs["In115"]
    add_tf(inn.E, mats["In115"].atom_density["In115"] * inn.special[102], "115In(n,g)116In")
    for label, nuc, mt, prod in ACTIVATION_REACTIONS:
        d = nucs[nuc]
        add_tf(d.E, mats["Fe"].atom_density[nuc] * d.special[mt], label)

    i64 = lambda a: np.asarray(a, dtype=np.int64)
    f64 = lambda a: np.asarray(a, dtype=np.float64)
    return XSData(
        nuc_names=nuc_names, mat_names=mat_names,
        nuc_E=f64(np.concatenate(E_l)), nuc_Eoff=i64(Eoff), nuc_En=i64(En),
        nuc_tot=f64(np.concatenate(tot_l)), nuc_xs=f64(np.concatenate(xs_l)), nuc_xsoff=i64(xsoff),
        nuc_roff=i64(roff), nuc_nr=i64(nr), nuc_awr=f64(awr),
        r_type=i64(rt), r_q=f64(rq), r_mult=f64(rm),
        mat_noff=i64(noff), mat_nn=i64(nn), mat_nuc=i64(mnuc), mat_dens=f64(mdens),
        mat_E=f64(np.concatenate(mE_l)), mat_Eoff=i64(mEoff), mat_En=i64(mEn),
        mat_St=f64(np.concatenate(mSt_l)), mat_Sa=f64(np.concatenate(mSa_l)),
        tf_E=f64(np.concatenate(tfE)), tf_y=f64(np.concatenate(tfy)), tf_off=i64(tfoff), tf_n=i64(tfn),
        tf_labels=labels, materials=mats, nuclides=nucs)


def macro_total(xd: XSData, mat_name: str, E):
    m = xd.mat_names.index(mat_name)
    s, n = xd.mat_Eoff[m], xd.mat_En[m]
    return np.interp(E, xd.mat_E[s:s + n], xd.mat_St[s:s + n])
