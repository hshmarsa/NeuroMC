"""Generate every figure of the report from saved results (reproducible).

Usage: python scripts/make_figures.py
Inputs : results/task1/prod_*.json, results/task1/nosample_*.json, results/vr/vr_study.json,
         results/convergence/*.json, results/neuromc/*.json, data/processed/nuclides/*.npz
Outputs: figures/F*.png (each figure states units, normalisation and N in its caption/title)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuromc.nuclear_data import NuclideData  # noqa: E402
from neuromc.geometry import build_geometry, RECT  # noqa: E402

FIG = ROOT / "figures"
RES = ROOT / "results"
CONFIGS = ["none", "S5", "S10", "S19", "S31"]
CLABEL = {"none": "no sphere", "S5": "Ø5 cm", "S10": "Ø10 cm", "S19": "Ø19 cm", "S31": "Ø31 cm"}
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 9})
TITLES = False   # titles inside the images (the report captions carry this information); panel labels are kept


def _title(ax, *a, **k):
    if TITLES:
        ax.set_title(*a, **k)


def iso_label(lab):
    """'54Fe(n,g)55Fe' -> mathtext with superscript mass numbers and Greek particle symbols."""
    m = re.fullmatch(r"(\d+)([A-Z][a-z]?)\(n,(\w+)\)(\d+)([A-Z][a-z]?)", lab)
    if not m:
        return lab
    a, x, r, b, y = m.groups()
    r = {"g": r"$\gamma$", "a": r"$\alpha$"}.get(r, r)
    return rf"$^{{{a}}}${x}(n,{r})$^{{{b}}}${y}"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- F1 source
def fig_source():
    from numba import njit
    from neuromc import transport as tr

    @njit
    def samples(n):
        st = np.zeros(1, dtype=np.uint64)
        st[0] = tr.skip_ahead(np.uint64(424242), 1)
        out = np.empty(n)
        for i in range(n):
            out[i] = tr.sample_watt(st, 0.7, 26.01, 2e7)
        return out
    n = 2_000_000
    E = samples(n) * 1e-6
    edges = np.linspace(0, 14, 141)
    h, _ = np.histogram(E, bins=edges)
    c = 0.5 * (edges[1:] + edges[:-1])
    dens = h / (n * np.diff(edges))
    err = np.sqrt(h) / (n * np.diff(edges))
    chi = 0.00398 * np.sinh(5.1 * np.sqrt(c)) * np.exp(-c / 0.7)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.errorbar(c, dens, err, fmt=".", ms=3, label=f"sampled (N={n:.0e}, seed fixed)")
    a1.plot(c, chi, "r-", lw=1, label=r"$\chi(E)=0.00398\,\sinh(5.1\sqrt{E})\,e^{-E/0.7}$")
    a1.set_ylabel(r"pdf (MeV$^{-1}$)")
    a1.legend(fontsize=8)
    _title(a1, "Am-Be source spectrum (source2): analytic vs sampled")
    a2.errorbar(c, (dens - chi) / np.where(err > 0, err, 1), fmt=".", ms=2)
    a2.axhline(0, color="k", lw=0.5)
    a2.set_ylabel("pull")
    a2.set_xlabel("E (MeV)")
    save(fig, "F01_source_spectrum.png")


# ---------------------------------------------------------------- F2 geometry
def fig_geometry():
    """Dimensioned drawing of the geometry actually simulated (cells of geometry.py, D-010)."""
    from matplotlib.patches import Rectangle, Circle
    g = build_geometry("S31")
    colors = {-1: "white", 0: "#f2c6e6", 1: "#6aa84f", 2: "#3d6fd1", 3: "#2aa3d8", 4: "#e07b1f"}

    def draw(ax):
        ax.add_patch(Rectangle((-60, -60), 150, 120, color="#bbbbbb", zorder=0))
        for i in reversed(range(len(g.names))):
            t, p, m = g.cell_type[i], g.cell_p[i], g.cell_mat[i]
            col = colors[int(m)]
            if t == RECT:
                ax.add_patch(Rectangle((p[0], p[2]), p[1] - p[0], p[3] - p[2], color=col, lw=0, zorder=1))
            else:
                ax.add_patch(Circle((p[0], p[1]), p[3], color=col, lw=0, zorder=2))
                if p[2] > 0:
                    ax.add_patch(Circle((p[0], p[1]), p[2], color="white", lw=0, zorder=2))
        for D in (5, 10, 19):
            ax.add_patch(Circle((0, 0), D / 2, fill=False, ls="--", lw=0.6, color="purple", zorder=3))
        ax.add_patch(Circle((60, 0), 1.0, fill=False, lw=0.8, color="purple", zorder=3))

    def dim(ax, p0, p1, text, off=(0, 0), fs=7, color="k"):
        ax.annotate("", p0, p1, arrowprops=dict(arrowstyle="<->", lw=0.6, color=color, shrinkA=0, shrinkB=0),
                    zorder=6)
        ax.text(0.5 * (p0[0] + p1[0]) + off[0], 0.5 * (p0[1] + p1[1]) + off[1], text, fontsize=fs,
                ha="center", va="center", color=color, zorder=7,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))

    fig, (ax, ins) = plt.subplots(1, 2, figsize=(9.2, 5.6), gridspec_kw={"width_ratios": [3.1, 1.25]})
    draw(ax)
    ax.plot([-50, 50, 50, -50, -50], [-50, -50, 50, 50, -50], "r--", lw=1.2, zorder=4)
    ax.plot([50, 80, 80, 50], [20, 20, -20, -20], "r--", lw=1.2, zorder=4)
    ax.plot(0, 45, "o", color="teal", ms=4, zorder=5)
    ax.text(1.2, 45.8, "S (0, 45)", fontsize=7, zorder=7)
    ax.plot(0, 0, "o", color="#e07b1f", ms=3, zorder=5)
    ax.text(60.0, 3.6, "D (r = 1)", fontsize=7, zorder=7, ha="center")
    ax.text(48.2, -16, "Fe", fontsize=8, zorder=7)
    ax.text(40.3, -16, "BPE", fontsize=6, zorder=7, rotation=90)
    ax.text(-47.5, 0, "BPE (5 wt% B)", fontsize=7, rotation=90, va="center", zorder=7)
    ax.text(-36, -37.5, "Cd 0.1 cm (cavity side, recess, hatch face)", fontsize=6.5, color="#3d6fd1", zorder=7)
    # dimensions (cm)
    dim(ax, (-40, -44), (40, -44), "80 (cavity)")
    dim(ax, (-50, -53.5), (-40, -53.5), "10")
    dim(ax, (40, 24), (45, 24), "5", off=(0, 2.2))
    dim(ax, (45, 24), (55, 24), "10", off=(0, 2.2))
    dim(ax, (55, 24), (60, 24), "5", off=(0, 2.2))
    ax.text(61.0, 24.0, "(to D centre)", fontsize=5.5, ha="left", va="center", zorder=7)
    dim(ax, (66, -20), (66, 20), "40 (hatch)", off=(4.5, 0))
    dim(ax, (-5, 52), (5, 52), "10", off=(0, 2.0))
    dim(ax, (-9, 40), (-9, 50), "10", off=(-2.5, 0))
    dim(ax, (60, -4), (80, -4), "loss at x = 80", off=(0, -2.2), fs=6)
    ax.set_xlim(-58, 84)
    ax.set_ylim(-58, 58)
    ax.set_aspect("equal")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title("(a) full model (z-invariant; red dashed = leakage boundary)", fontsize=8)
    # zoom on the centre: target and spheres (separate panel: does not hide any part of panel a)
    draw(ins)
    ins.add_patch(Circle((0, 0), 0.05, color="#e07b1f", zorder=5))
    ins.set_xlim(-16.5, 16.5)
    ins.set_ylim(-16.5, 16.5)
    ins.set_aspect("equal")
    ins.tick_params(labelsize=6)
    ins.set_xlabel("x (cm)")
    ins.set_title("(b) centre: PE annulus\ninner Ø 2.5, outer Ø 5 / 10 / 19 / 31", fontsize=8)
    ins.text(0, -15.3, "T: In-115 cylinder, Ø 0.1 (marker not to scale)", fontsize=5.5, ha="center")
    ins.plot(0, 0, "o", color="#e07b1f", ms=2.5, zorder=6)
    save(fig, "F02_geometry.png")


# ---------------------------------------------------------------- F3 cross sections
def fig_xs():
    from neuromc.endf import ENDFFile
    from neuromc import resonance as rs
    d = NuclideData.load(ROOT / "data/processed/nuclides/In115.npz")
    f = ENDFFile.read(ROOT / "data/raw/endf-b-viii.0/neutrons/n-049_In_115.endf")
    res, _, _ = f.resonances()
    E0 = np.logspace(-2, 2, 20000)
    _, cap0 = rs.mlbw(res[0], E0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    a1.loglog(d.E, d.special[102], lw=0.8, label="(n,γ) 293.6 K (Doppler)")
    a1.loglog(d.E, d.total, lw=0.5, alpha=0.6, label="total 293.6 K")
    a1.set_xlim(1e-5, 2e7)
    a1.set_xlabel("E (eV)")
    a1.set_ylabel("σ (b)")
    _title(a1, "In-115, ENDF/B-VIII.0 (MLBW reconstruction)")
    a1.legend(fontsize=7)
    m = (E0 > 1.2) & (E0 < 1.75)
    a2.plot(E0[m], cap0[m], "k--", lw=0.8, label="0 K")
    mm = (d.E > 1.2) & (d.E < 1.75)
    a2.plot(d.E[mm], d.special[102][mm], "C0-", lw=1, label="293.6 K")
    a2.set_xlabel("E (eV)")
    a2.set_ylabel("σ(n,γ) (b)")
    _title(a2, "first resonance E_r = 1.457 eV kept")
    a2.legend(fontsize=7)
    save(fig, "F03_In115_capture.png")

    from neuromc.cross_sections import build_xsdata
    xd = build_xsdata()
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for k, m in enumerate(xd.mat_names):
        s, n = xd.mat_Eoff[k], xd.mat_En[k]
        ax.loglog(xd.mat_E[s:s + n], xd.mat_St[s:s + n], lw=0.7, label=m)
    ax.set_xlabel("E (eV)")
    ax.set_ylabel(r"$\Sigma_t$ (cm$^{-1}$)")
    ax.set_xlim(1e-5, 2e7)
    _title(ax, "Macroscopic total cross sections at 293.6 K (sum of partials)")
    ax.legend(fontsize=7)
    save(fig, "F04_macroscopic_xs.png")


# ---------------------------------------------------------------- F5 spectra
def fig_spectra():
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ok = False
    for c in CONFIGS:
        r = load(RES / "task1" / f"nosample_{c}.json")
        if r is None:
            continue
        ok = True
        e = np.array(r["e_edges"])
        m = np.array(r["flux_spec_r<rspec"]["mean"])
        s = np.array(r["flux_spec_r<rspec"]["sem"])
        area = np.pi * r["config"]["r_spec"] ** 2
        du = np.log(e[1:] / e[:-1])
        y = m / area / du
        ax.step(e[:-1], y, where="post", lw=0.9, label=f"{CLABEL[c]} (N={r['N']:.0g})")
        ax.fill_between(e[:-1], (m - s) / area / du, (m + s) / area / du, step="post", alpha=0.2)
    if not ok:
        plt.close(fig)
        return
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("E (eV)")
    ax.set_ylabel(r"$E\,\phi(E)$ per source neutron (cm$^{-1}$, 2D)")
    _title(ax, "Diagnostic: lethargy flux at the target position (r < 1.25 cm), without sample", fontsize=8)
    ax.axvline(1.457, color="grey", lw=0.5, ls=":")
    ax.legend(fontsize=7)
    save(fig, "F05_spectra_target_position.png")


# ---------------------------------------------------------------- F6 captures
def fig_captures():
    rows = [(c, load(RES / "task1" / f"prod_{c}.json")) for c in CONFIGS]
    rows = [(c, r) for c, r in rows if r is not None]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    x = np.arange(len(rows))
    for k, (key, lab, mk) in enumerate([("T_capture_TL", "track-length", "o"), ("T_capture_COL", "collision", "s"),
                                        ("T_capture_AN", "analog", "^")]):
        m = [r["scalars"][key]["mean"] for _, r in rows]
        s = [r["scalars"][key]["sem"] for _, r in rows]
        ax.errorbar(x + 0.1 * (k - 1), m, s, fmt=mk, ms=4, capsize=2, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{CLABEL[c]}\nN={r['N']:.0e}" for c, r in rows], fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("(n,γ) captures in In-115 per source neutron")
    _title(ax, "Task 1a: radiative capture in the In-115 target (analog; 1σ error bars)", fontsize=8)
    ax.legend(fontsize=7)
    save(fig, "F06_captures.png")



def fig_captures_summary():
    """F12: track-length captures in T per source neutron on a linear scale (1 sigma error bars),
    with the ratio to the no-sphere configuration; the largest of the five configurations is
    highlighted (largest among those simulated, not an optimum)."""
    rows = [(c, load(RES / "task1" / f"prod_{c}.json")) for c in CONFIGS]
    rows = [(c, r) for c, r in rows if r is not None]
    if not rows:
        return
    m = np.array([r["scalars"]["T_capture_TL"]["mean"] for _, r in rows])
    s = np.array([r["scalars"]["T_capture_TL"]["sem"] for _, r in rows])
    rel = s / m
    x = np.arange(len(rows))
    imax = int(np.argmax(m))
    col = ["#9fb7cf"] * len(rows)
    col[imax] = "#1f4e79"
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.bar(x, 1e4 * m, yerr=1e4 * s, width=0.62, color=col, capsize=3, error_kw={"lw": 0.8})
    for k in range(len(rows)):
        if k == 0:
            lab = rf"${1e6 * m[0]:.2f}\times10^{{-6}}$" + "\n(reference)"
        else:
            r = m[k] / m[0]
            lab = f"×{r:.1f} ± {r * np.hypot(rel[k], rel[0]):.1f}"
        ax.text(x[k], 1e4 * (m[k] + s[k]) + 0.06, lab, ha="center", va="bottom", fontsize=7.5)

    def nlab(n):
        e = int(np.floor(np.log10(n)))
        mm = n / 10 ** e
        return rf"$N=10^{{{e}}}$" if abs(mm - 1) < 1e-9 else rf"$N={mm:g}\times10^{{{e}}}$"
    ax.set_xticks(x)
    ax.set_xticklabels([f"{CLABEL[c]}\n{nlab(r['N'])}" for c, r in rows], fontsize=7.5)
    ax.set_ylabel("(n,γ) captures per source neutron (×10⁻⁴)")
    ax.set_ylim(0, 1e4 * m.max() * 1.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "F12_captures_summary.png")


# ---------------------------------------------------------------- F7 detector
def fig_detector():
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ok = False
    for c in ("none", "S31"):
        r = load(RES / "task1" / f"prod_{c}.json")
        if r is None:
            continue
        ok = True
        e = np.array(r["e_edges"])
        m = np.array(r["D_entry_spec"]["mean"])
        s = np.array(r["D_entry_spec"]["sem"])
        ax.step(e[:-1], m, where="post", lw=0.9,
                label=f"{CLABEL[c]}: counts = {r['scalars']['D_counts_EV']['mean']:.3e} "
                      f"± {r['scalars']['D_counts_EV']['sem']:.1e}")
        ax.fill_between(e[:-1], m - s, m + s, step="post", alpha=0.2)
    if not ok:
        plt.close(fig)
        return
    for b in (0.125, 10.0):
        ax.axvline(b, color="grey", ls=":", lw=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("E (eV)")
    ax.set_ylabel("neutrons entering D per source neutron per bin")
    _title(ax, "Task 1b: neutrons entering D per source neutron and energy bin (analog)", fontsize=8)
    ax.legend(fontsize=7)
    save(fig, "F07_detector.png")


# ---------------------------------------------------------------- F8 iron
def fig_iron():
    r = load(RES / "task1" / "prod_none.json")
    if r is None:
        return
    for cfgname in ("none", "S31"):
        r = load(RES / "task1" / f"prod_{cfgname}.json")
        if r is None:
            continue
        edges = np.array(r["fe_edges"])
        c = 0.5 * (edges[1:] + edges[:-1]) - 45.0
        mt, st = np.array(r["act_TL"]["mean"]), np.array(r["act_TL"]["sem"])
        mc, sc = np.array(r["act_COL"]["mean"]), np.array(r["act_COL"]["sem"])
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        for k, lab in enumerate(r["act_labels"]):
            ok = mt[k] > 0
            if not ok.any():
                continue
            ax.errorbar(c[ok], mt[k][ok], st[k][ok], fmt="o-", ms=3, lw=0.8, capsize=2,
                        label=iso_label(lab), color=f"C{k}")
            okc = mc[k] > 0
            ax.plot(c[okc], mc[k][okc], "x", ms=4, color=f"C{k}")
        ax.set_yscale("log")
        ax.set_xlabel("depth in the iron from the cavity-side face (cm)")
        ax.set_ylabel("nuclei produced per source neutron per 1-cm slice")
        _title(ax, f"Iron activation profile ({CLABEL[cfgname]}, analog, N={r['N']:.0g}); "
                     "lines: track-length, x: collision", fontsize=8)
        ax.legend(fontsize=7.5, ncol=2)
        save(fig, f"F08_iron_activation_{cfgname}.png")


# ---------------------------------------------------------------- F9 convergence
def fig_convergence():
    r = load(RES / "convergence" / "convergence_S19.json")
    if r is None:
        return
    b = r["batch"]
    n = np.cumsum(b["n"])
    S1 = np.cumsum(np.array(b["S1"]), axis=0)
    S2 = np.cumsum(np.array(b["S2"]), axis=0)
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for k, name in ((0, "T capture (TL)"), (3, "D counts (EV)")):
        m = S1[:, k] / n
        var = (S2[:, k] / n - m * m) * n / (n - 1)
        rel = np.sqrt(var / n) / m
        ax.loglog(n, rel, label=name)
        ax.loglog(n, rel[-1] * np.sqrt(n[-1] / n), "k:", lw=0.6)
    ax.axhline(0.15, color="r", lw=0.6, ls="--", label="15 % target")
    ax.set_xlabel("number of histories N")
    ax.set_ylabel("relative standard error R")
    _title(ax, f"Convergence ({CLABEL[r['config']['sphere']]}, analog); dotted: ∝ 1/√N")
    ax.legend(fontsize=7)
    save(fig, "F09_convergence.png")


# ---------------------------------------------------------------- F10 efficiency
def fig_efficiency():
    t = load(RES / "vr" / "vr_study.json")
    if t is None:
        return
    obs = [("T_TL", "T capture"), ("D_EV", "D counts"), ("Fe56np_bin9", "56Fe(n,p) deepest bin"),
           ("Fe58ng_bin9", "58Fe(n,g) deepest bin")]
    for conf in sorted({row["config"] for row in t}):
        rows = [row for row in t if row["config"] == conf]
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        w = 0.8 / len(obs)
        x = np.arange(len(rows))
        for k, (q, lab) in enumerate(obs):
            ref = next(r for r in rows if r["method"] == "analog")["obs"][q]["fom"]
            vals = [r["obs"][q]["fom"] / ref if ref > 0 else 0 for r in rows]
            ax.bar(x + (k - 1.5) * w, vals, w, label=lab)
        ax.axhline(1, color="k", lw=0.5)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([r["method"] for r in rows], rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("FOM / FOM(analog)")
        _title(ax, f"Efficiency of variance-reduction methods ({CLABEL[conf]})")
        ax.legend(fontsize=7)
        save(fig, f"F10_efficiency_{conf}.png")


# ---------------------------------------------------------------- F11 NeuroMC
def fig_neuromc():
    t = load(RES / "neuromc" / "neuromc.json")
    if t is None:
        return
    from neuromc.neuromc_ml import E_EDGES, N_PHI, p_cells
    p = p_cells()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, obs in zip(axes[:2], ("D_counts", "T_capture")):
        if obs not in t:
            continue
        q = np.array(t[obs]["q_table"])
        im = ax.imshow(np.log10(q / p), aspect="auto", origin="lower", cmap="RdBu_r", vmin=-1.5, vmax=1.5,
                       extent=[0, 360, 0, len(E_EDGES) - 1])
        ax.set_yticks(np.arange(len(E_EDGES) - 1) + 0.5)
        ax.set_yticklabels(["0"] + [f"{e / 1e6:.2g}" for e in E_EDGES[1:-1]], fontsize=6)
        ax.set_xlabel("source azimuth φ0 (deg, from +x)")
        ax.set_ylabel("E0 bin lower edge (MeV)")
        _title(ax, f"learned log10(q/p), {obs}", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[2]
    labels, vals = [], []
    for obs in ("D_counts", "T_capture"):
        if obs not in t:
            continue
        d = t[obs]
        a = d["analog"]["fom"]
        for lab, v in (("sector", d["sector_bias"]["fom"]), ("learned (test)", d["learned"]["fom"]),
                       ("learned (incl. train)", d["learned"]["fom_total_incl_training"])):
            labels.append(f"{obs}\n{lab}")
            vals.append(v / a)
    ax.bar(range(len(vals)), vals, color=["C1", "C2", "C3"] * 2)
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("FOM / FOM(analog)")
    _title(ax, "NeuroMC: independent test histories", fontsize=8)
    save(fig, "F11_neuromc.png")


if __name__ == "__main__":
    for f in (fig_source, fig_geometry, fig_xs, fig_spectra, fig_captures, fig_captures_summary, fig_detector, fig_iron,
              fig_convergence, fig_efficiency, fig_neuromc):
        try:
            f()
        except Exception as e:  # keep going, report
            print("FAILED", f.__name__, repr(e))
