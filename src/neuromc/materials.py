"""Material compositions and atom densities.

Sources (archived under data/raw/, see SOURCE_REGISTER.md):
  * isotopic compositions and relative atomic masses: NIST "Atomic Weights and
    Isotopic Compositions" (data/raw/nist_isotopic_compositions/nist_<El>.txt);
  * densities: NIST X-Ray Mass Attenuation Coefficients, Tables 1 and 2
    (data/raw/nist_densities/): Fe 7.874, Cd 8.650, In 7.310 g/cm3,
    polyethylene 0.930 g/cm3 with mass fractions H 0.143716, C 0.856284.
Assumptions (DECISION_LOG.md D-009, human-approved 2026-12-10): borated polyethylene =
5 wt% natural boron + 95 wt% polyethylene, nominal density 1.00 g/cm3 (assumed, NOT
sourced; sensitivity +-5 % studied);
hydrogen treated as pure H-1 (H-2 abundance 1.15e-4 neglected);
target = pure In-115 (as stated by the assignment) at the density of indium metal.
Units: atom densities in atoms/(barn cm) so that Sigma[1/cm] = N * sigma[b].
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NIST_DIR = ROOT / "data" / "raw" / "nist_isotopic_compositions"
N_AVOGADRO = 6.02214076e23          # 1/mol (exact, SI 2019)

DENSITY = {  # g/cm3
    "Fe": 7.874,      # NIST XRMAC Table 1
    "Cd": 8.650,      # NIST XRMAC Table 1
    "In": 7.310,      # NIST XRMAC Table 1
    "PE": 0.930,      # NIST XRMAC Table 2 (nominal)
    "BPE": 1.00,      # ASSUMPTION (D-009: approved, not sourced; +-5 % sensitivity)
}
PE_MASS_FRACTIONS = {"H": 0.143716, "C": 0.856284}   # NIST XRMAC Table 2
BORON_WT_FRACTION_BPE = 0.05                          # assignment: "Polyethylene with 5% boron"


def read_nist(symbol: str):
    """Return {mass_number: (abundance, relative_atomic_mass)} from archived NIST file."""
    txt = (NIST_DIR / f"nist_{symbol}.txt").read_text(encoding="latin-1")
    out = {}
    for blk in txt.split("Atomic Number = ")[1:]:
        a = int(re.search(r"Mass Number = (\d+)", blk).group(1))
        m = float(re.search(r"Relative Atomic Mass = ([0-9.]+)", blk).group(1))
        ab = re.search(r"Isotopic Composition = ([0-9.]*)", blk).group(1)
        out[a] = (float(ab) if ab else 0.0, m)
    return out


@dataclass
class Material:
    name: str
    density: float                           # g/cm3
    atom_density: dict = field(default_factory=dict)   # nuclide name -> atoms/(b cm)

    def total_atom_density(self):
        return sum(self.atom_density.values())


def _element_nuclides(symbol, keep=None, renormalise=True):
    """Natural element: list of (nuclide_name, atom_fraction, mass)."""
    data = read_nist(symbol)
    items = [(f"{symbol}{a}", ab, m) for a, (ab, m) in sorted(data.items()) if ab > 0]
    if keep is not None:
        items = [it for it in items if it[0] in keep]
    if renormalise:
        s = sum(it[1] for it in items)
        items = [(n, ab / s, m) for n, ab, m in items]
    return items


def _add_element(mat: Material, symbol, mass_fraction, keep=None):
    items = _element_nuclides(symbol, keep=keep)
    molar = sum(ab * m for _, ab, m in items)                   # g/mol of the element
    n_el = mat.density * mass_fraction * N_AVOGADRO / molar * 1e-24
    for name, ab, _ in items:
        mat.atom_density[name] = mat.atom_density.get(name, 0.0) + n_el * ab


def build_materials(bpe_density=None, pe_density=None):
    mats = {}
    pe = Material("PE", pe_density or DENSITY["PE"])
    _add_element(pe, "H", PE_MASS_FRACTIONS["H"], keep=["H1"])
    _add_element(pe, "C", PE_MASS_FRACTIONS["C"])
    mats["PE"] = pe

    bpe = Material("BPE", bpe_density or DENSITY["BPE"])
    wB = BORON_WT_FRACTION_BPE
    _add_element(bpe, "H", (1 - wB) * PE_MASS_FRACTIONS["H"], keep=["H1"])
    _add_element(bpe, "C", (1 - wB) * PE_MASS_FRACTIONS["C"])
    _add_element(bpe, "B", wB)
    mats["BPE"] = bpe

    cd = Material("Cd", DENSITY["Cd"])
    _add_element(cd, "Cd", 1.0)
    mats["Cd"] = cd

    fe = Material("Fe", DENSITY["Fe"])
    _add_element(fe, "Fe", 1.0)
    mats["Fe"] = fe

    ind = Material("In115", DENSITY["In"])
    m115 = read_nist("In")[115][1]
    ind.atom_density["In115"] = DENSITY["In"] * N_AVOGADRO / m115 * 1e-24
    mats["In115"] = ind
    return mats


MATERIAL_ORDER = ["PE", "BPE", "Cd", "Fe", "In115"]
