"""Resonance cross-section reconstruction at 0 K from ENDF-6 MF2/MT151 parameters.

Implemented formalisms (ENDF-102, appendix D):
  * LRF=2  Multi-Level Breit-Wigner (MLBW)               -> In-115, Cd-113
  * LRF=3  Reich-Moore, one neutron channel per (l,J)    -> Cd-106..116, Fe-56, Fe-58
  * LRF=7  R-Matrix Limited with KRM=3 (Reich-Moore,     -> Fe-54, Fe-57
           eliminated capture), neutron/inelastic channels only, SHF=0
  * LRU=2  unresolved range, infinitely-dilute averages (LSSF=0 only)

Conventions: energies in eV (laboratory), cross sections in barns, radii in
1e-12 cm, wave numbers in 1e12 cm^-1 so that pi/k^2 is in barns.
These routines are numerical re-implementations written for this project;
they are validated in tests/test_nuclear_data.py against the thermal values
quoted by the evaluators in MF1/MT451 (see SOURCE_REGISTER.md).
"""

from __future__ import annotations

import numpy as np
from scipy.special import roots_genlaguerre, gamma as gamma_fn

from .endf import ENDFFile, ResolvedRange, UnresolvedRange

# sqrt(2 m_n)/hbar in units sqrt(eV)^-1 * 1e12 cm^-1 (ENDF-102 value)
C_K = 2.196807122623e-3


def wavenumber(E, awri):
    return C_K * awri / (awri + 1.0) * np.sqrt(np.abs(E))


def channel_radius(awri):
    """ENDF-102 default channel radius a = 0.123 AWRI^(1/3) + 0.08 (1e-12 cm)."""
    return 0.123 * awri ** (1.0 / 3.0) + 0.08


def hard_sphere(l, rho):
    """Penetrability P_l, shift S_l and hard-sphere phase phi_l (Lane-Thomas recursion)."""
    rho = np.asarray(rho, dtype=float)
    P = rho.copy()
    S = np.zeros_like(rho)
    phi = rho.copy()
    for ll in range(1, l + 1):
        a = ll - S
        den = a * a + P * P
        phi = phi - np.arctan2(P, a)
        P, S = rho * rho * P / den, rho * rho * a / den - ll
    return P, S, phi


def penetrability(l, rho):
    return hard_sphere(l, rho)[0]


def allowed_g_total(l):
    """Sum over all (channel spin, J) combinations of g_J equals 2l+1."""
    return 2 * l + 1


def gfactor(J, spi):
    return (2.0 * abs(J) + 1.0) / (2.0 * (2.0 * spi + 1.0))


def allowed_J(l, spi):
    """Distinct J values reachable with orbital momentum l and target spin I."""
    svals = {abs(spi - 0.5), spi + 0.5}
    js = set()
    for s in svals:
        j = abs(l - s)
        while j <= l + s + 1e-9:
            js.add(round(j * 2) / 2)
            j += 1.0
    return sorted(js)


# ----------------------------------------------------------------------------
# MLBW (LRF=2) and SLBW-like capture
# ----------------------------------------------------------------------------

def mlbw(rr: ResolvedRange, E):
    E = np.asarray(E, dtype=float)
    awri = rr.awri
    k = wavenumber(E, awri)
    pik2 = np.pi / k ** 2
    a_ch = rr.ap if rr.naps == 1 else channel_radius(awri)
    sig_el = np.zeros_like(E)
    sig_cap = np.zeros_like(E)
    for lv in rr.lvalues:
        l = lv["l"]
        rho = k * a_ch
        rhohat = k * rr.ap
        P, S, _ = hard_sphere(l, rho)
        _, _, phi = hard_sphere(l, rhohat)
        er, aj, gn, gg = lv["er"], lv["aj"], lv["gn"], lv["gg"]
        gf = lv["gf"]
        gsum = 0.0
        for J in np.unique(aj):
            sel = aj == J
            g = gfactor(J, rr.spi)
            gsum += g
            sumterm = np.zeros(E.shape, dtype=complex)
            for Er, Gn, Gg, Gf in zip(er[sel], gn[sel], gg[sel], gf[sel]):
                Pr, Sr, _ = hard_sphere(l, np.array(wavenumber(Er, awri) * a_ch))
                Gn_E = Gn * P / Pr
                Erp = Er + Gn * (Sr - S) / (2.0 * Pr)
                Gtot = Gn_E + Gg + Gf
                den = (E - Erp) ** 2 + 0.25 * Gtot ** 2
                sig_cap += pik2 * g * Gn_E * Gg / den
                sumterm += Gn_E / (Erp - E - 0.5j * Gtot)
            U = np.exp(-2j * phi) * (1.0 + 1j * sumterm)
            sig_el += pik2 * g * np.abs(1.0 - U) ** 2
        rest = allowed_g_total(l) - gsum
        if rest > 1e-9:
            sig_el += pik2 * rest * 4.0 * np.sin(phi) ** 2
    return sig_el, sig_cap


# ----------------------------------------------------------------------------
# Reich-Moore (LRF=3), one neutron channel per (l, signed J)
# ----------------------------------------------------------------------------

def reich_moore(rr: ResolvedRange, E):
    E = np.asarray(E, dtype=float)
    awri = rr.awri
    k = wavenumber(E, awri)
    pik2 = np.pi / k ** 2
    sig_el = np.zeros_like(E)
    sig_cap = np.zeros_like(E)
    for lv in rr.lvalues:
        l = lv["l"]
        ap_l = lv["apl"] if lv["apl"] > 0 else rr.ap
        a_ch = ap_l if rr.naps == 1 else channel_radius(awri)
        rho = k * a_ch
        P = penetrability(l, rho)
        _, _, phi = hard_sphere(l, k * ap_l)
        er, aj, gn, gg = lv["er"], lv["aj"], lv["gn"], lv["gg"]
        if np.any(lv["gfa"] != 0) or np.any(lv["gfb"] != 0):
            raise NotImplementedError("fission widths not supported")
        gsum = 0.0
        for J in np.unique(aj):
            sel = aj == J
            g = gfactor(J, rr.spi)
            gsum += g
            K = np.zeros(E.shape, dtype=complex)
            for Er, Gn, Gg in zip(er[sel], gn[sel], gg[sel]):
                Pr = penetrability(l, np.array(wavenumber(Er, awri) * a_ch))
                Gn_E = Gn * P / Pr
                K += 0.5j * Gn_E / (Er - E - 0.5j * Gg)
            U = np.exp(-2j * phi) * (2.0 / (1.0 - K) - 1.0)
            st = 2.0 * pik2 * g * (1.0 - U.real)
            se = pik2 * g * np.abs(1.0 - U) ** 2
            sig_el += se
            sig_cap += st - se
        rest = allowed_g_total(l) - gsum
        if rest > 1e-9:
            sig_el += pik2 * rest * 4.0 * np.sin(phi) ** 2
    return sig_el, sig_cap


# ----------------------------------------------------------------------------
# R-Matrix Limited (LRF=7), KRM=3 only
# ----------------------------------------------------------------------------

def parse_rml(f: ENDFFile):
    """Parse an LRF=7 resolved range. Returns dict or None if absent."""
    sec = f.section(2, 151)
    za, awr, _, _, nis, _ = sec.cont()
    zai, abn, _, lfw, ner, _ = sec.cont()
    for _r in range(ner):
        el, eh, lru, lrf, nro, naps = sec.cont()
        if not (lru == 1 and lrf == 7):
            return None
        _, _, ifg, krm, njs, krl = sec.cont()
        if krm != 3 or krl != 0:
            raise NotImplementedError(f"RML KRM={krm} KRL={krl}")
        (_, _, npp, _, _, _), pp = sec.list()
        pairs = []
        for p in pp.reshape(npp, 12):
            ma, mb, zza, zzb, ia, ib, q, pnt, shf, mt, pa, pb = p
            pairs.append(dict(ma=ma, mb=mb, ia=ia, ib=ib, q=q, pnt=int(pnt), shf=int(shf), mt=int(mt)))
        groups = []
        for _j in range(njs):
            (aj, pj, kbk, kps, _, nch), ch = sec.list()
            ch = ch.reshape(nch, 6)
            (_, _, _, nrs, _, nx), rv = sec.list()
            if kbk or kps:
                raise NotImplementedError("RML background R-matrix / phase shifts")
            per = len(rv) // max(nrs, 1) if nrs else 0
            res = rv.reshape(nrs, per)[:, :nch + 1] if nrs else np.zeros((0, nch + 1))
            chans = [dict(ppi=int(c[0]), l=int(c[1]), sch=c[2], bnd=c[3], ape=c[4], apt=c[5]) for c in ch]
            groups.append(dict(aj=aj, pj=pj, chans=chans, er=res[:, 0], gam=res[:, 1:]))
        return dict(el=el, eh=eh, ifg=ifg, pairs=pairs, groups=groups, awr=awr)
    return None


def _rml_channel_k(E, awr, pair):
    """Wave number (1e12 cm^-1) and centre-of-mass channel energy for pair."""
    mu = pair["ma"] * pair["mb"] / (pair["ma"] + pair["mb"])
    Ec = E * awr / (awr + 1.0) + pair["q"]
    return C_K * np.sqrt(mu * np.abs(Ec)), Ec


def rml(info, E):
    """Reich-Moore (KRM=3) R-matrix limited reconstruction.

    Returns dict with elastic (MT2), capture (MT102) and any inelastic MTs."""
    E = np.asarray(E, dtype=float)
    awr = info["awr"]
    pairs = info["pairs"]
    k_in = wavenumber(E, awr)
    out = {2: np.zeros_like(E), 102: np.zeros_like(E)}
    for p in pairs:
        if p["ma"] > 0 and p["mt"] != 2:
            out.setdefault(p["mt"], np.zeros_like(E))
    for grp in info["groups"]:
        chans = grp["chans"]
        gam = grp["gam"]
        Er = grp["er"]
        # capture (photon) channel index: pair with MA == 0
        cap_idx = [i for i, c in enumerate(chans) if pairs[c["ppi"] - 1]["ma"] == 0]
        part_idx = [i for i, c in enumerate(chans) if pairs[c["ppi"] - 1]["ma"] > 0]
        Gg = np.zeros(len(Er))
        for i in cap_idx:
            Gg += np.abs(gam[:, i])
        nc = len(part_idx)
        # reduced width amplitudes gamma_{lambda c} from widths (IFG=0)
        gamma = np.zeros((len(Er), nc))
        Pc, phic, kc, openc = [], [], [], []
        for jj, i in enumerate(part_idx):
            c = chans[i]
            pair = pairs[c["ppi"] - 1]
            if info["ifg"] == 0:
                kr, Ecr = _rml_channel_k(Er, awr, pair)
                Pr = penetrability(c["l"], kr * c["ape"])
                with np.errstate(divide="ignore", invalid="ignore"):
                    amp = np.where(Pr > 0, np.sqrt(np.abs(gam[:, i]) / (2.0 * Pr)), 0.0)
                gamma[:, jj] = np.sign(gam[:, i]) * amp
            else:
                gamma[:, jj] = gam[:, i]
            kE, EcE = _rml_channel_k(E, awr, pair)
            is_open = EcE > 0
            P = np.where(is_open, penetrability(c["l"], kE * c["ape"]), 0.0)
            _, _, phi = hard_sphere(c["l"], kE * c["apt"])
            Pc.append(P)
            phic.append(np.where(is_open, phi, 0.0))
            kc.append(kE)
            openc.append(is_open)
        Pc = np.array(Pc).T            # (nE, nc)
        phic = np.array(phic).T
        # R matrix (nE, nc, nc)
        den = (Er[None, :] - E[:, None] - 0.5j * Gg[None, :])          # (nE, nres)
        R = np.einsum("ra,rb,er->eab", gamma, gamma, 1.0 / den)
        L = 1j * Pc                                                     # SHF=0: S-B = 0
        I = np.eye(nc)[None, :, :]
        A = I - R * L[:, None, :]
        X = np.linalg.solve(A, R)                                       # (I - R L)^-1 R
        sqP = np.sqrt(Pc)
        X = sqP[:, :, None] * X * sqP[:, None, :]
        W = I + 2j * X
        Om = np.exp(-1j * phic)
        U = Om[:, :, None] * W * Om[:, None, :]
        ent = [jj for jj, i in enumerate(part_idx) if pairs[chans[i]["ppi"] - 1]["mt"] == 2]
        spin_t = abs(pairs[chans[part_idx[0]]["ppi"] - 1]["ib"])
        g = (2.0 * abs(grp["aj"]) + 1.0) / (2.0 * (2.0 * spin_t + 1.0))
        pik2 = np.pi / k_in ** 2
        tot = np.zeros_like(E)
        for c in ent:
            tot += 2.0 * pik2 * g * (1.0 - U[:, c, c].real)
            for c2 in range(nc):
                mt2 = pairs[chans[part_idx[c2]]["ppi"] - 1]["mt"]
                val = pik2 * g * np.abs((1.0 if c2 == c else 0.0) - U[:, c, c2]) ** 2
                out[mt2] += val
                tot -= val
        out[102] += tot
    return out


# ----------------------------------------------------------------------------
# Unresolved resonance range, infinitely dilute averages (LSSF = 0)
# ----------------------------------------------------------------------------

def _chi2_expect(func, mu, n=40):
    """E[func(x)] for x ~ chi^2_mu / mu (mean 1); mu=0 means x == 1."""
    if mu <= 0:
        return func(np.array([1.0]))[0]
    a = 0.5 * mu
    t, w = roots_genlaguerre(n, a - 1.0)
    x = t / a
    return np.sum(w * func(x)) / gamma_fn(a)


def _interp_param(es, vals, e, law):
    if len(es) == 1:
        return vals[0]
    if law == 5 and np.all(vals > 0):
        return float(np.exp(np.interp(np.log(e), np.log(es), np.log(vals))))
    return float(np.interp(e, es, vals))


def urr_average(ur: UnresolvedRange, E):
    """Average elastic and capture (no fission) in the unresolved range.

    sigma_x = (2 pi^2/k^2) sum_{l,J} g_J/D <Gn Gx/G>
    sigma_n = sigma_pot + (2 pi^2/k^2) sum g_J/D [<Gn^2/G> - 2 Gn sin^2 phi_l]
    with Gn = AMUN * GNO * V_l(E) * sqrt(E)  (ENDF-102 D.3).
    """
    E = np.atleast_1d(np.asarray(E, dtype=float))
    sig_el = np.zeros_like(E)
    sig_cap = np.zeros_like(E)
    awri = ur.awri
    a_ch = ur.ap if ur.naps == 1 else channel_radius(awri)
    lvals = sorted({s["l"] for s in ur.jsequences})
    for ie, e in enumerate(E):
        k = wavenumber(e, awri)
        pik2 = np.pi / k ** 2
        spot = 0.0
        for l in lvals:
            _, _, phi = hard_sphere(l, np.array(k * ur.ap))
            spot += 4.0 * pik2 * (2 * l + 1) * np.sin(phi) ** 2
        el = spot
        cap = 0.0
        for s in ur.jsequences:
            l = s["l"]
            rho = k * a_ch
            P, _, _ = hard_sphere(l, np.array(rho))
            _, _, phi = hard_sphere(l, np.array(k * ur.ap))
            vl = P / rho
            if s["es"] is None:
                D, gno, gg, gx = s["d"][0], s["gno"][0], s["gg"][0], 0.0
            else:
                law = s.get("int", 2)
                D = _interp_param(s["es"], s["d"], e, law)
                gno = _interp_param(s["es"], s["gno"], e, law)
                gg = _interp_param(s["es"], s["gg"], e, law)
                gx = _interp_param(s["es"], s["gx"], e, law)
            amun = s["amun"] if s["amun"] > 0 else 1.0
            gn = amun * gno * vl * np.sqrt(e)
            g = gfactor(s["aj"], ur.spi)
            mux = s.get("amux", 0.0)
            if gx > 0 and mux > 0:
                def capf(x):
                    return np.array([_chi2_expect(lambda y: (xi * gn) * gg / (xi * gn + gg + y * gx), mux)
                                     for xi in x])

                def elf(x):
                    return np.array([_chi2_expect(lambda y: (xi * gn) ** 2 / (xi * gn + gg + y * gx), mux)
                                     for xi in x])
            else:
                def capf(x):
                    return (x * gn) * gg / (x * gn + gg + gx)

                def elf(x):
                    return (x * gn) ** 2 / (x * gn + gg + gx)
            mun = s["amun"]
            cap += 2.0 * np.pi * pik2 * g / D * _chi2_expect(capf, mun)
            el += 2.0 * np.pi * pik2 * g / D * (_chi2_expect(elf, mun) - 2.0 * gn * np.sin(phi) ** 2)
        sig_el[ie] = el
        sig_cap[ie] = cap
    return sig_el, sig_cap
