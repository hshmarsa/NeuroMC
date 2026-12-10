"""Tables and numbers of the report, generated from the archived JSON results only.

Every simulation result printed in the report comes from the files written by this script
(traceability JSON -> LaTeX; no hand-typed result).
Usage: python scripts/make_report_tables.py [--out DIR]      (default DIR: results/report_tables)
Inputs : results/task1/{prod,best}_*.json, results/vr/*.json, results/sensitivity/sensitivity.json,
         results/neuromc/*.json, results/convergence/convergence_S19.json, results/audit/*.json
Outputs: DIR/numbers.tex (LaTeX macros) and DIR/tab_*.tex (LaTeX tables)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "results" / "report_tables"
CONFIGS = ["none", "S5", "S10", "S19", "S31"]
TAG = {"none": "none", "S5": "Sfive", "S10": "Sten", "S19": "Snineteen", "S31": "Sthirtyone"}  # LaTeX names: letters only
CL = {"none": "no sphere", "S5": "\\O\\,5 cm", "S10": "\\O\\,10 cm", "S19": "\\O\\,19 cm", "S31": "\\O\\,31 cm"}
NUM = []


def load(p):
    return json.loads((RES / p).read_text())


def pm(m, s, d=2, e=None):
    """$(m \\pm s)\\times10^{e}$ with d decimals on the mantissa of m."""
    if e is None:
        e = int(math.floor(math.log10(abs(m))))
    return f"$({m / 10 ** e:.{d}f}\\pm{s / 10 ** e:.{d}f})\\times10^{{{e}}}$"


def num(name, value):
    NUM.append(f"\\newcommand{{\\{name}}}{{{textminus(str(value))}}}")


def sci(x, d=2):
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10 ** e:.{d}f}\\times10^{{{e}}}"


def msci(x, d=2):
    """Same as sci() but in math mode, for use in running text and table cells."""
    return f"${sci(x, d)}$"


def nfmt(n):
    """History counts: 3e7 -> $3\\times10^{7}$, 1e7 -> $10^{7}$."""
    e = int(math.floor(math.log10(n)))
    m = n / 10 ** e
    if abs(m - 1) < 1e-9:
        return f"$10^{{{e}}}$"
    return f"${m:g}\\times10^{{{e}}}$"


def vovfmt(v):
    return f"{v:.3f}" if v >= 1e-3 else msci(v, 1)


# A leading "-" before a digit in text mode prints as a hyphen; emit a true
# minus sign instead (typography only, values unchanged). Exponents such as
# 10^{-6} and ranges such as 2--3.8 are not touched (preceded by "{" or "-").
_MINUS = re.compile(r"(?<![^\s,(&])-(?=\d)")


def textminus(s):
    return _MINUS.sub(r"\\ensuremath{-}", s)


def write(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [lines[0]] + [textminus(l) for l in lines[1:]]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", name)


# ------------------------------------------------------------------ Task 1a
def tab_captures():
    rows = {c: load(f"task1/prod_{c}.json") for c in CONFIGS}
    ref = rows["none"]["scalars"]["T_capture_TL"]
    L = [r"\begin{tabular}{lrlrr}", r"\toprule",
         r"configuration & $N$ & captures per source neutron & $R$ & relative to no sphere \\ \midrule"]
    vmax = 0.0
    for c in CONFIGS:
        r = rows[c]
        s = r["scalars"]
        tl, co, an = s["T_capture_TL"], s["T_capture_COL"], s["T_capture_AN"]
        vmax = max(vmax, tl["vov"])
        ratio = tl["mean"] / ref["mean"]
        rr = ratio * math.hypot(tl["rel"], ref["rel"])
        rat = "1" if c == "none" else f"{ratio:.1f} $\\pm$ {rr:.1f}"
        L.append(f"{CL[c]} & {nfmt(r['N'])} & {pm(tl['mean'], tl['sem'])} & {100 * tl['rel']:.1f}\\,\\% & {rat} \\\\")
        num(f"Tcap{TAG[c]}", pm(tl["mean"], tl["sem"]))
        num(f"TcapR{TAG[c]}", f"{100 * tl['rel']:.1f}\\,\\%")
        num(f"Tratio{TAG[c]}", rat)
    L += [r"\bottomrule", r"\end{tabular}"]
    num("TcapVOVmax", f"{vmax:.3f}")
    write("tab_captures.tex", L)
    s = {c: rows[c]["scalars"]["T_capture_TL"] for c in CONFIGS}
    for a, b in (("S19", "S10"), ("S19", "S31")):
        num(f"Tz{TAG[a]}{TAG[b]}", f"{(s[a]['mean'] - s[b]['mean']) / math.hypot(s[a]['sem'], s[b]['sem']):.0f}")
    num("TRmax", f"{100 * max(s[c]['rel'] for c in CONFIGS):.1f}\\,\\%")


# ------------------------------------------------------------------ estimator comparison (same histories)
def tab_estimators():
    """Relative error R of the estimators scored on the same analog histories (production runs):
    same histories and same time, so FOM ratios are (R_main / R)^2."""
    rows = {c: load(f"task1/prod_{c}.json")["scalars"] for c in ("none", "S19", "S31")}
    spec = [("captures in T", "track length (main)", "T_capture_TL"), ("", "collision", "T_capture_COL"),
            ("", "analog", "T_capture_AN"), ("counts in D", "expected value (main)", "D_counts_EV"),
            ("", "Bernoulli (analog)", "D_counts_AN")]
    L = [r"\begin{tabular}{llrrr}", r"\toprule",
         r"observable & estimator & no sphere & \O\,19 cm & \O\,31 cm \\ \midrule"]
    for obs, lab, key in spec:
        if obs and key != "T_capture_TL":
            L.append(r"\addlinespace")
        cells = [f"{100 * rows[c][key]['rel']:.1f}" for c in ("none", "S19", "S31")]
        L.append(f"{obs} & {lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_estimators.tex", L)
    for c in ("none", "S19", "S31"):
        r = rows[c]
        num(f"estFOMcolTL{TAG[c]}", f"{(r['T_capture_TL']['rel'] / r['T_capture_COL']['rel']) ** 2:.2f}")
        num(f"estFOMbernEV{TAG[c]}", f"{(r['D_counts_EV']['rel'] / r['D_counts_AN']['rel']) ** 2:.2f}")
    g = [(rows[c]["D_counts_EV"]["rel"] / rows[c]["D_counts_AN"]["rel"]) ** 2 for c in ("none", "S19", "S31")]
    num("estDbernGainMin", f"{1 / max(g):.0f}")
    num("estDbernGainMax", f"{1 / min(g):.0f}")


# ------------------------------------------------------------------ Task 1b
def tab_detector():
    pa = {c: load(f"task1/prod_{c}.json") for c in ("none", "S31")}
    vb = {c: load(f"task1/best_{c}.json") for c in ("none", "S31")}
    L = [r"\begin{tabular}{llrlrl}", r"\toprule",
         r"configuration & method & $N$ & counts per source neutron & $R$ & neutrons entering D \\ \midrule"]
    for c in ("none", "S31"):
        for meth, r in (("analog (reference)", pa[c]), ("splitting + IC", vb[c])):
            d, cur = r["scalars"]["D_counts_EV"], r["scalars"]["D_current"]
            L.append(f"{CL[c]} & {meth} & {nfmt(r['N'])} & {pm(d['mean'], d['sem'], 3)} & {100 * d['rel']:.1f}\\,\\% & "
                     f"{pm(cur['mean'], cur['sem'], 3)} \\\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write("tab_detector.tex", L)
    for c in ("none", "S31"):
        d = vb[c]["scalars"]["D_counts_EV"]
        num(f"DVR{TAG[c]}", pm(d["mean"], d["sem"], 3))
        num(f"DVRR{TAG[c]}", f"{100 * d['rel']:.1f}\\,\\%")
        num(f"DVRN{TAG[c]}", nfmt(vb[c]["N"]))
        num(f"DVRvov{TAG[c]}", vovfmt(d["vov"]))
        a = pa[c]["scalars"]["D_counts_EV"]
        num(f"DAN{TAG[c]}", pm(a["mean"], a["sem"], 3))
        num(f"DANR{TAG[c]}", f"{100 * a['rel']:.1f}\\,\\%")
        num(f"DANN{TAG[c]}", nfmt(pa[c]["N"]))
        num(f"DzVRvsAN{TAG[c]}", f"{(d['mean'] - a['mean']) / math.hypot(d['sem'], a['sem']):+.2f}")
    a, b = vb["none"]["scalars"], vb["S31"]["scalars"]
    for key, tag in (("D_counts_EV", "Dcnt"), ("D_current", "Dcur")):
        m0, s0, m1, s1 = a[key]["mean"], a[key]["sem"], b[key]["mean"], b[key]["sem"]
        num(f"{tag}diff", f"{100 * (m1 / m0 - 1):+.2f}\\,\\%")
        num(f"{tag}diffsig", f"{100 * (m1 / m0) * math.hypot(s0 / m0, s1 / m1):.2f}\\,\\%")
        num(f"{tag}z", f"{(m1 - m0) / math.hypot(s0, s1):+.2f}")
    # Bernoulli (analog detection) estimator in the same VR runs, and the analog runs' own comparison
    m0, s0, m1, s1 = a["D_counts_AN"]["mean"], a["D_counts_AN"]["sem"], b["D_counts_AN"]["mean"], b["D_counts_AN"]["sem"]
    num("Dberndiff", f"{100 * (m1 / m0 - 1):+.2f}\\,\\%")
    num("Dbernz", f"{(m1 - m0) / math.hypot(s0, s1):+.2f}")
    p0, p1 = pa["none"]["scalars"]["D_counts_EV"], pa["S31"]["scalars"]["D_counts_EV"]
    num("DANdiff", f"{100 * (p1['mean'] / p0['mean'] - 1):+.1f}\\,\\%")
    num("DANz", f"{(p1['mean'] - p0['mean']) / math.hypot(p0['sem'], p1['sem']):+.2f}")
    num("DmultiNone", f"{vb['none']['diag']['multi_D_entries']:,.0f}".replace(",", "\\,"))
    num("DmultiAN", f"{max(pa[c]['diag']['multi_D_entries'] for c in pa):.0f}")
    z = (b["D_counts_EV"]["mean"] - a["D_counts_EV"]["mean"]) / math.hypot(a["D_counts_EV"]["sem"],
                                                                          b["D_counts_EV"]["sem"])
    num("Dpvalue", f"{math.erfc(abs(z) / math.sqrt(2)):.3f}")
    # approximate composition of the counts (log bins straddle 0.125 and 10 eV)
    r = vb["none"]
    e = np.array(r["e_edges"])
    cur = np.array(r["D_entry_spec"]["mean"])
    ec = np.sqrt(e[1:] * e[:-1])
    eff = np.where(ec < 0.125, 0.9, np.where(ec <= 10, 0.1, 0.001))
    cnt = cur * eff
    sh = [cnt[ec < 0.125].sum(), cnt[(ec >= 0.125) & (ec <= 10)].sum(), cnt[ec > 10].sum()]
    sh = np.array(sh) / cnt.sum()
    num("DshareTh", f"{100 * sh[0]:.0f}\\,\\%")
    num("DshareEpi", f"{100 * sh[1]:.0f}\\,\\%")
    num("DshareFast", f"{100 * sh[2]:.0f}\\,\\%")
    num("DcurFastShare", f"{100 * cur[ec > 10].sum() / cur.sum():.0f}\\,\\%")


# ------------------------------------------------------------------ Task 1c
def tab_iron(c):
    r = load(f"task1/prod_{c}.json")
    m, s = np.array(r["act_TL"]["mean"]), np.array(r["act_TL"]["sem"])
    labs = r["act_labels"]
    i_ng, i_2n = labs.index("54Fe(n,g)55Fe"), labs.index("56Fe(n,2n)55Fe")
    edges = np.array(r["fe_edges"]) - 45.0
    tex = {"54Fe(n,g)55Fe": r"$^{54}$Fe(n,$\gamma$)$^{55}$Fe", "58Fe(n,g)59Fe": r"$^{58}$Fe(n,$\gamma$)$^{59}$Fe",
           "54Fe(n,p)54Mn": r"$^{54}$Fe(n,p)$^{54}$Mn", "56Fe(n,p)56Mn": r"$^{56}$Fe(n,p)$^{56}$Mn",
           "54Fe(n,a)51Cr": r"$^{54}$Fe(n,$\alpha$)$^{51}$Cr", "56Fe(n,2n)55Fe": r"$^{56}$Fe(n,2n)$^{55}$Fe"}
    L = [r"\begin{tabular}{l" + "r" * (len(labs) + 1) + "}", r"\toprule",
         "depth (cm) & " + " & ".join(tex[x] for x in labs) + r" & $^{55}$Fe total$^b$ \\ \midrule"]
    for j in range(m.shape[1]):
        # values in units of 1e-6 per source neutron, relative 1-sigma uncertainty (%) in parentheses
        cells = [f"{1e6 * m[k, j]:.3g} ({100 * s[k, j] / m[k, j]:.1f})" for k in range(len(labs))]
        tot = m[i_ng, j] + m[i_2n, j]
        stot = s[i_ng, j] + s[i_2n, j]            # Cauchy-Schwarz upper bound (covariance not recorded)
        cells.append(f"{1e6 * tot:.3g} ($\\le${100 * stot / tot:.1f})")
        L.append(f"{edges[j]:.0f}--{edges[j + 1]:.0f} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(f"tab_iron_{c}.tex", L)
    if c == "none":
        k = labs.index("56Fe(n,p)56Mn")
        num("FeNPfirst", msci(m[k, 0]))
        num("FeNPlast", msci(m[k, -1]))
        num("FeNPatt", f"{m[k, 0] / m[k, -1]:.0f}")
        num("FeNGfirst", msci(m[i_ng, 0]))
        num("FeNGlast", msci(m[i_ng, -1]))
        num("FeNGatt", f"{m[i_ng, 0] / m[i_ng, -1]:.0f}")
        num("FeRmax", f"{100 * np.max(s / m):.1f}\\,\\%")
        num("FeTwoNshare", f"{100 * m[i_2n, 0] / (m[i_ng, 0] + m[i_2n, 0]):.0f}\\,\\%")
        att = m[:, 0] / m[:, -1]
        num("FeAttMin", f"{att.min():.0f}")
        num("FeAttMax", f"{att.max():.0f}")
    else:
        r0 = load("task1/prod_none.json")
        m0 = np.array(r0["act_TL"]["mean"])
        num("FeSthirtyOneMaxDev", f"{100 * np.max(np.abs(m / m0 - 1)):.0f}\\,\\%")
        s0 = np.array(r0["act_TL"]["sem"])
        zz = np.abs(m - m0) / np.hypot(s, s0)
        num("FeSthirtyOneMaxZ", f"{np.max(zz):.1f}")
        num("FeSthirtyOneFracTwo", f"{np.mean(zz > 2) * 100:.0f}\\,\\%")
        num("FeSthirtyOneNz", f"{zz.size}")
        num("FeRmaxSthirtyone", f"{100 * np.max(s / m):.1f}\\,\\%")


# ------------------------------------------------------------------ Task 2
def heat(g):
    """Cell shading of a FOM ratio (colours defined in the report preamble)."""
    if g >= 10:
        return r"\cellcolor{gainhi}"
    if g >= 2:
        return r"\cellcolor{gainlo}"
    if g > 0.5:
        return ""
    return r"\cellcolor{loss}"


def rfmt(g):
    return f"{g:.0f}" if g >= 10 else f"{g:.2g}"


def tab_vr():
    """FOM of each method relative to the analog run of the same configuration, decomposed as
    FOM ratio = 1 / (variance-per-history ratio x cost-per-history ratio). Variance per history: N R^2;
    cost per history: t / N. All runs of vr_study.json: one machine, one session, own random-number block."""
    t = load("vr/vr_study.json")
    meth = ["implicit", "split_r1.3", "split_r1.5", "split_r1.8", "split_r1.5+implicit",
            "srcbias_sector", "srcbias_sector+split_r1.5"]
    mlab = {"implicit": "implicit capture (IC)", "split_r1.3": "splitting $r=1.3$/cm",
            "split_r1.5": "splitting $r=1.5$/cm", "split_r1.8": "splitting $r=1.8$/cm",
            "split_r1.5+implicit": "splitting $r=1.5$/cm + IC", "srcbias_sector": "source biasing (sector)",
            "srcbias_sector+split_r1.5": "source biasing + splitting 1.5"}
    cfgs = ("none", "S19", "S31")
    row = {(c, m): next(r for r in t if r["config"] == c and r["method"] == m) for c in cfgs for m in ["analog"] + meth}
    ana = {c: row[(c, "analog")] for c in cfgs}
    a = ana["none"]
    L = [r"\begin{tabular}{@{}lrr rr rr r@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{target T} & \multicolumn{2}{c}{detector D} & deep iron \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-8}",
         r"method & $N$ & cost & variance & FOM & variance & FOM & FOM \\ \midrule",
         f"analog (reference) & {nfmt(a['N'])} & 1 & 1 & 1 & 1 & 1 & 1 \\\\ \\addlinespace"]
    for m in meth:
        r = row[("none", m)]
        cost = (r["time_s"] / r["N"]) / (a["time_s"] / a["N"])
        cells = [nfmt(r["N"]), rfmt(cost)]
        for q in ("T_TL", "D_EV"):
            var = (r["N"] * r["obs"][q]["rel"] ** 2) / (a["N"] * a["obs"][q]["rel"] ** 2)
            g = r["obs"][q]["fom"] / a["obs"][q]["fom"]
            cells += [rfmt(var), heat(g) + rfmt(g)]
        g = r["obs"]["Fe58ng_bin9"]["fom"] / a["obs"]["Fe58ng_bin9"]["fom"]
        cells.append(heat(g) + rfmt(g))
        L.append(f"{mlab[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_vr.tex", L)
    num("vrFOMaTnone", f"{a['obs']['T_TL']['fom']:.3g}")
    num("vrFOMaDnone", f"{a['obs']['D_EV']['fom']:.3g}")
    num("vrRaTnone", f"{100 * a['obs']['T_TL']['rel']:.1f}\\,\\%")
    num("vrRaDnone", f"{100 * a['obs']['D_EV']['rel']:.1f}\\,\\%")
    num("vrTaNone", f"{a['time_s']:.0f}")
    def rng(m, q):
        g = [row[(c, m)]["obs"][q]["fom"] / ana[c]["obs"][q]["fom"] for c in cfgs]
        return f"{rfmt(min(g))}--{rfmt(max(g))}"
    num("vrTsic", rng("split_r1.5+implicit", "T_TL"))
    num("vrTic", rng("implicit", "T_TL"))
    num("vrFeNgSplit", rng("split_r1.5", "Fe58ng_bin9"))
    num("vrFeNpSplit", rng("split_r1.3", "Fe56np_bin9"))
    r, b0 = row[("none", "split_r1.5+implicit")], a
    num("vrDvarSic", f"{round((b0['N'] * b0['obs']['D_EV']['rel'] ** 2) / (r['N'] * r['obs']['D_EV']['rel'] ** 2), -1):.0f}")
    num("vrCostSic", f"{(r['time_s'] / r['N']) / (b0['time_s'] / b0['N']):.1f}")
    best = {c: row[(c, "split_r1.5+implicit")] for c in cfgs}
    for c, tag in (("none", "none"), ("S19", "Snineteen"), ("S31", "Sthirtyone")):
        num(f"gainD{tag}", f"{best[c]['obs']['D_EV']['fom'] / ana[c]['obs']['D_EV']['fom']:.0f}")
    # indicative re-estimate of the analog D variance from the longer production runs (same N, same T)
    for c, tag in (("none", "none"), ("S19", "Snineteen"), ("S31", "Sthirtyone")):
        p = load(f"task1/prod_{c}.json")["scalars"]["D_counts_EV"]
        r_scaled = p["rel"] * math.sqrt(load(f"task1/prod_{c}.json")["N"] / ana[c]["N"])
        r_obs = ana[c]["obs"]["D_EV"]["rel"]
        g = best[c]["obs"]["D_EV"]["fom"] / ana[c]["obs"]["D_EV"]["fom"] * (r_scaled / r_obs) ** 2
        num(f"gainDalt{tag}", f"{g:.0f}")
    z = load("vr/z_vs_production.json")["all"]
    num("zN", f"{z['n']}")
    num("zMean", f"{z['mean']:.2f}")
    num("zSD", f"{z['sd']:.2f}")
    num("zFracTwo", f"{100 * z['frac_abs_gt_2']:.0f}\\,\\%")
    zz = load("vr/z_vs_production.json")
    num("zMaxAbs", f"{max(zz[c]['max_abs'] for c in ('none', 'S19', 'S31')):.1f}")


# ------------------------------------------------------------------ sensitivity
def tab_sens():
    """Ratio to the reference model when one assumption is changed; only significant changes
    (|ratio - 1| > 2 sigma) are shown, as the range over the three configurations."""
    t = load("sensitivity/sensitivity.json")
    var = ["rT_0.025", "rT_0.10", "lab_iso", "no_freegas", "bpe_0.95", "bpe_1.05", "no_cd_hatch"]
    vlab = {"rT_0.025": "target radius halved (0.025 cm)", "rT_0.10": "target radius doubled (0.10 cm)",
            "lab_iso": "scattering isotropic in the laboratory$^a$", "no_freegas": "no thermal motion of the nuclei",
            "bpe_0.95": r"BPE density $-5$\,\%", "bpe_1.05": r"BPE density $+5$\,\%",
            "no_cd_hatch": "no Cd on the hatch face"}
    L = [r"\begin{tabular}{lccc}", r"\toprule",
         r"changed assumption & T capture & D counts & $^{55}$Fe (first slice) \\ \midrule"]
    for v in var:
        cells = []
        for q in ("T", "D", "Fe55_bin0"):
            sig = []
            for c in ("none", "S19", "S31"):
                m, e = next(r for r in t if r["config"] == c and r["variant"] == v)[q + "_ratio"]
                if abs(m - 1) > 2 * e:
                    sig.append(m)
            cells.append("--" if not sig else (f"{sig[0]:.2f}" if len(sig) == 1 else f"{min(sig):.2f}--{max(sig):.2f}"))
        L.append(f"{vlab[v]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_sens.tex", L)
    refN = {c: next(r for r in t if r["config"] == c and r["variant"] == "ref")["N"] for c in ("none", "S19", "S31")}
    num("sensNnone", nfmt(refN['none']))
    num("sensNsph", nfmt(refN['S19']))


# ------------------------------------------------------------------ NeuroMC
def tab_neuromc():
    """Biased source proposals against the analog run (no sphere, independent test histories):
    variance per history (N R^2), cost per history (t/N), FOM on the test histories and FOM including
    the training histories and the fit."""
    t = load("neuromc/neuromc.json")
    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"observable & proposal & variance & cost & FOM (test) & FOM (with training) & $z$ vs analog \\ \midrule"]
    for obs, lab in (("D_counts", "D counts"), ("T_capture", "T capture")):
        d = t[obs]
        an = d["analog"]
        for meth, key, z in (("hand-made sector", "sector_bias", d["z_sector_vs_analog"]),
                             ("learned (NeuroMC)", "learned", d["z_learned_vs_analog"])):
            x = d[key]
            var = (x["N"] * x["rel"] ** 2) / (an["N"] * an["rel"] ** 2)
            cost = (x["time_s"] / x["N"]) / (an["time_s"] / an["N"])
            ftot = x.get("fom_total_incl_training", x["fom"])
            L.append(f"{lab if key == 'sector_bias' else ''} & {meth} & {var:.2f} & {cost:.2f} & {x['fom'] / an['fom']:.2f} & "
                     f"{ftot / an['fom']:.2f} & {z:+.1f} \\\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write("tab_neuromc.tex", L)
    num("nmTrainN", nfmt(t['D_counts']['training']['N']))
    num("nmTrainNZ", f"{t['D_counts']['training']['n_nonzero']}")
    num("nmPredRatio", f"{t['D_counts']['training']['predicted_variance_ratio']:.2f}")
    num("nmDgainTest", f"{t['D_counts']['gain_FOM_test_vs_analog']:.2f}")
    num("nmDgainTot", f"{t['D_counts']['gain_FOM_total_vs_analog']:.2f}")
    num("nmTgainTest", f"{t['T_capture']['gain_FOM_test_vs_analog']:.2f}")
    num("nmTgainTot", f"{t['T_capture']['gain_FOM_total_vs_analog']:.2f}")
    num("nmTz", f"{t['T_capture']['z_learned_vs_analog']:.1f}")
    num("nmDz", f"{t['D_counts']['z_learned_vs_analog']:.2f}")
    num("nmMaxW", f"{max(t[o]['max_weight'] for o in ('D_counts', 'T_capture')):.0f}")
    for o, tag in (("D_counts", "D"), ("T_capture", "T")):
        d = t[o]
        la, an = d["learned"], d["analog"]
        # variance per history at fixed N (absolute, same observable) and CPU time per history, learned / analog
        num(f"nm{tag}varRatio", f"{(la['sem'] ** 2 * la['N']) / (an['sem'] ** 2 * an['N']):.2f}")
        num(f"nm{tag}timeRatio", f"{(la['time_s'] / la['N']) / (an['time_s'] / an['N']):.2f}")
        num(f"nm{tag}TestN", nfmt(la["N"]))
        b_ = d["training"]["best"]
        num(f"nm{tag}hE", f"{b_['hE']:g}")
        num(f"nm{tag}hP", f"{b_['hP']:g}")
        num(f"nm{tag}lam", f"{b_['lam']:g}")
    num("nmTPredRatio", f"{t['T_capture']['training']['predicted_variance_ratio']:.2f}")
    rep = load("neuromc/check_T_replicas.json")
    zs = [r["z_vs_prod"] for r in rep if r["run"].startswith("learned")]
    num("nmRepZ", ", ".join(f"{z:+.2f}" for z in zs))
    num("nmRepN", nfmt(rep[0]['N']))


# ------------------------------------------------------------------ source spectrum (D-011)
def source_numbers():
    """Given spectral intensity chi(E) [1/s/MeV] vs the normalised, truncated sampling pdf."""
    from scipy import integrate
    chi = lambda e: 0.00398 * math.sinh(5.1 * math.sqrt(e)) * math.exp(-e / 0.7)
    tot = integrate.quad(chi, 0, 60, limit=400)[0] + integrate.quad(chi, 60, math.inf, limit=400)[0]
    in20 = integrate.quad(chi, 1e-11, 20, limit=400)[0]
    mean = integrate.quad(lambda e: e * chi(e), 1e-11, 20, limit=400)[0] / in20
    num("chiInt", f"{tot:.5f}")
    num("chiTail", msci(1 - in20 / tot, 1))
    num("chiMean", f"{mean:.2f}")


# ------------------------------------------------------------------ paired estimator tests (P1-05)
def paired(res, k1, k2):
    """Same-history comparison of two estimators of one observable: z from the batch means of the
    per-batch difference (accounts for the covariance between the two estimators)."""
    names = list(res["scalars"].keys())
    S1 = np.array(res["batch"]["S1"])
    n = np.array(res["batch"]["n"], dtype=float)
    i, j = names.index(k1), names.index(k2)
    for k in (i, j):   # consistency of the stored batch sums with the stored means
        assert abs(S1[:, k].sum() / n.sum() / res["scalars"][names[k]]["mean"] - 1) < 1e-9
    d = (S1[:, i] - S1[:, j]) / n
    m1, m2 = S1[:, i].sum() / n.sum(), S1[:, j].sum() / n.sum()
    se = d.std(ddof=1) / math.sqrt(len(d))
    rho = np.corrcoef(S1[:, i] / n, S1[:, j] / n)[0, 1]
    return m1 / m2 - 1, (m1 - m2) / se, rho, len(d)


def paired_checks():
    rows = (("convergence/convergence_S19.json", "convSnineteen", "\\O\\,19 cm, analog"),
            ("task1/best_S31.json", "bestSthirtyone", "\\O\\,31 cm, split 1.5 + IC"),
            ("task1/best_none.json", "bestnone", "no sphere, split 1.5 + IC"))
    for f, tag, lab in rows:
        r = load(f)
        rel, z, rho, nb = paired(r, "T_capture_TL", "T_capture_COL")
        num(f"pair{tag}diff", f"{100 * rel:+.1f}\\,\\%")
        num(f"pair{tag}z", f"{z:+.2f}")
        num(f"pair{tag}B", f"{nb}")
        num(f"pair{tag}N", nfmt(r["N"]))
    r = load("convergence/convergence_S19.json")
    rel, z, rho, nb = paired(r, "T_capture_COL", "T_capture_AN")
    num("pairconvSnineteenCOLANdiff", f"{100 * rel:+.2f}\\,\\%")
    num("pairconvSnineteenCOLANz", f"{z:+.2f}")
    num("pairconvSnineteenCOLANrho", f"{rho:.2f}")
    b = load("task1/best_none.json")["scalars"]
    num("bestnoneTL", pm(b["T_capture_TL"]["mean"], b["T_capture_TL"]["sem"]))
    num("bestnoneCOL", pm(b["T_capture_COL"]["mean"], b["T_capture_COL"]["sem"]))
    num("bestnoneTLvov", f"{b['T_capture_TL']['vov']:.3f}")


# ------------------------------------------------------------------ validation / audit numbers
def audit_numbers():
    conv = load("convergence/convergence_S19.json")
    num("convN", nfmt(conv['N']))
    num("convB", f"{conv['config']['n_batch']}")
    p = RES / "audit" / "instrumented_reruns.json"
    if p.exists():
        a = json.loads(p.read_text())["runs"]
        num("rngMaxDraws", f"{max(r['max_draws_per_history'] for r in a):,.0f}".replace(",", "\\,"))
        num("rngMaxDrawsProd", f"{max(r['max_draws_per_history'] for r in a if r['run'].startswith('prod')):,.0f}"
            .replace(",", "\\,"))
        num("rngNreruns", f"{len(a)}")
        num("rerunMaxDiff", msci(max(r["max_rel_diff_vs_archive"] for r in a), 0))
        num("rerunAllIdentical", "yes" if all(r["int_diag_identical"] for r in a) else "NO")
    p = RES / "audit" / "stream_overlaps.json"
    if p.exists():
        s = json.loads(p.read_text())
        num("streamNruns", f"{s['n_runs']}")
        num("streamNwrapped", f"{s['n_wrapped_offsets']}")
        ov = s["overlapping_pairs"]
        num("streamNoverlap", f"{ov if isinstance(ov, int) else len(ov)}")
    p = RES / "audit" / "estimator_check.json"
    if p.exists():
        e = json.loads(p.read_text())
        for name, tag in (("implicit_none", "IC"), ("split1.5_implicit_none", "SIC")):
            r = e[name]
            num(f"est{tag}N", nfmt(r['N']))
            num(f"est{tag}diff", f"{100 * (r['TL'][0] / r['COL'][0] - 1):+.1f}\\,\\%")   # TL/COL - 1
            num(f"est{tag}TL", pm(r["TL"][0], r["TL"][1]))
            num(f"est{tag}COL", pm(r["COL"][0], r["COL"][1]))
            num(f"est{tag}z", f"{r['z_paired_TL_COL']:+.2f}")
            # 2-sigma resolution of the paired TL-COL check, relative to TL (definition of the check script)
            num(f"est{tag}twosig", f"{200 * abs(r['TL_minus_COL_rel'] / r['z_paired_TL_COL']):.0f}\\,\\%")
            num(f"est{tag}zTL", f"{r['z_TL_vs_prod_analog_same_estimator']:+.2f}")
            num(f"est{tag}zCOL", f"{r['z_COL_vs_prod_analog_same_estimator']:+.2f}")
    # total histories of the archived campaign (all runs listed by check_stream_overlaps)
    if (RES / "audit" / "stream_overlaps.json").exists():
        s = json.loads((RES / "audit" / "stream_overlaps.json").read_text())
        tot = sum(r["N"] for r in s["runs"] if not r["run"].startswith("audit_"))
        num("totalHistories", msci(tot, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, help="output directory (default: results/report_tables)")
    OUT = ap.parse_args().out.resolve()
    tab_captures()
    tab_estimators()
    tab_detector()
    tab_iron("none")
    tab_iron("S31")
    tab_vr()
    tab_sens()
    tab_neuromc()
    paired_checks()
    source_numbers()
    audit_numbers()
    write("numbers.tex", ["% generated by scripts/make_report_tables.py -- do not edit by hand"] + NUM)
