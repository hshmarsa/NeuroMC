"""Minimal ENDF-6 reader (pure Python, no external nuclear-data package).

Only the record types needed by this project are implemented:
CONT/HEAD, LIST, TAB1, TAB2 and the MF1/MT451 descriptive text, MF2/MT151
resonance parameters (LRU=0, LRU=1 with LRF=1,2,3, LRU=2 with LRF=1,2) and
MF3 tabulated cross sections.

Format reference: ENDF-102 "Data formats and procedures for the evaluated
nuclear data files ENDF/B-VI, ENDF/B-VII and ENDF/B-VIII" (BNL-203218-2018-INRE,
CSEWG), chapters 0-3 and appendix D.  Units in ENDF-6: energies in eV, cross
sections in barns, lengths (scattering radii) in units of 1e-12 cm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# Low-level field parsing
# ----------------------------------------------------------------------------

def ffloat(s: str) -> float:
    """Parse an ENDF 11-character real field ("1.234567+5", "-1.2-12", "1.0E+05")."""
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        pass
    s = s.replace("D", "E").replace("d", "e")
    try:
        return float(s)
    except ValueError:
        pass
    # Fortran-style exponent without 'E': find the last sign not at position 0
    for i in range(len(s) - 1, 0, -1):
        if s[i] in "+-" and s[i - 1] not in "eE":
            return float(s[:i] + "e" + s[i:])
    raise ValueError(f"cannot parse ENDF real field {s!r}")


def fint(s: str) -> int:
    s = s.strip()
    return int(s) if s else 0


class Section:
    """Sequential reader over the 66-character data part of one MF/MT section."""

    def __init__(self, lines: list[str]):
        self.lines = lines
        self.pos = 0

    def _next(self) -> str:
        line = self.lines[self.pos]
        self.pos += 1
        return line

    def cont(self):
        line = self._next()
        return (ffloat(line[0:11]), ffloat(line[11:22]), fint(line[22:33]),
                fint(line[33:44]), fint(line[44:55]), fint(line[55:66]))

    def text(self) -> str:
        return self._next()[0:66]

    def list(self):
        c1, c2, l1, l2, npl, n2 = self.cont()
        vals = []
        while len(vals) < npl:
            line = self._next()
            for k in range(6):
                if len(vals) < npl:
                    vals.append(ffloat(line[11 * k:11 * k + 11]))
        return (c1, c2, l1, l2, npl, n2), np.array(vals, dtype=float)

    def _interp_table(self, nr: int):
        nbt, ints = [], []
        while len(nbt) < nr:
            line = self._next()
            for k in range(3):
                if len(nbt) < nr:
                    nbt.append(fint(line[22 * k:22 * k + 11]))
                    ints.append(fint(line[22 * k + 11:22 * k + 22]))
        return np.array(nbt, dtype=int), np.array(ints, dtype=int)

    def tab1(self):
        c1, c2, l1, l2, nr, np_ = self.cont()
        nbt, ints = self._interp_table(nr)
        x, y = [], []
        while len(x) < np_:
            line = self._next()
            for k in range(3):
                if len(x) < np_:
                    x.append(ffloat(line[22 * k:22 * k + 11]))
                    y.append(ffloat(line[22 * k + 11:22 * k + 22]))
        return (c1, c2, l1, l2, nr, np_), Tab1(np.array(x), np.array(y), nbt, ints)

    def tab2(self):
        c1, c2, l1, l2, nr, nz = self.cont()
        nbt, ints = self._interp_table(nr)
        return (c1, c2, l1, l2, nr, nz), (nbt, ints)


# ----------------------------------------------------------------------------
# TAB1 function with the ENDF interpolation laws
# ----------------------------------------------------------------------------

@dataclass
class Tab1:
    x: np.ndarray
    y: np.ndarray
    nbt: np.ndarray
    ints: np.ndarray

    def __call__(self, xq):
        """Evaluate with ENDF interpolation laws (INT=1 histogram, 2 lin-lin,
        3 lin(x)-log... see ENDF-102 sect. 0.5.2: 3 = y linear in ln x,
        4 = ln y linear in x, 5 = ln y linear in ln x).  Outside the table
        range the function is 0 (ENDF convention for cross sections)."""
        xq = np.atleast_1d(np.asarray(xq, dtype=float))
        out = np.zeros_like(xq)
        x, y = self.x, self.y
        n = len(x)
        if n == 0:
            return out
        inside = (xq >= x[0]) & (xq <= x[-1])
        if n == 1:
            out[xq == x[0]] = y[0]
            return out
        xi = xq[inside]
        # interval index j such that x[j] <= xi <= x[j+1]
        j = np.searchsorted(x, xi, side="right") - 1
        j = np.clip(j, 0, n - 2)
        # interpolation law for interval j (1-based point index j+2 is the right end)
        region = np.searchsorted(self.nbt, j + 2, side="left")
        region = np.clip(region, 0, len(self.ints) - 1)
        law = self.ints[region]
        x0, x1, y0, y1 = x[j], x[j + 1], y[j], y[j + 1]
        res = np.empty_like(xi)
        with np.errstate(divide="ignore", invalid="ignore"):
            dx = x1 - x0
            t = np.where(dx > 0, (xi - x0) / np.where(dx > 0, dx, 1.0), 0.0)
            lin = y0 + t * (y1 - y0)
            res[:] = lin
            m = law == 1
            res[m] = y0[m]
            m = (law == 3) & (x0 > 0) & (x1 > 0)
            res[m] = y0[m] + (y1[m] - y0[m]) * np.log(xi[m] / x0[m]) / np.log(x1[m] / x0[m])
            m = (law == 4) & (y0 > 0) & (y1 > 0)
            res[m] = y0[m] * np.exp(t[m] * np.log(y1[m] / y0[m]))
            m = (law == 5) & (x0 > 0) & (x1 > 0) & (y0 > 0) & (y1 > 0)
            res[m] = y0[m] * np.exp(np.log(y1[m] / y0[m]) * np.log(xi[m] / x0[m]) / np.log(x1[m] / x0[m]))
        # exact right end point
        out[inside] = res
        return out

    def is_linlin(self) -> bool:
        return bool(np.all(self.ints == 2))


# ----------------------------------------------------------------------------
# Resonance parameter containers
# ----------------------------------------------------------------------------

@dataclass
class ResolvedRange:
    """One resolved (LRU=1) energy range of MF2/MT151."""
    el: float
    eh: float
    lrf: int                 # 1 SLBW, 2 MLBW, 3 Reich-Moore
    spi: float               # target spin I
    ap: float                # scattering radius (1e-12 cm)
    naps: int
    nro: int
    awri: float
    # per l-value data: list of dicts {l, apl, er, aj, gn, gg, gf/gfa, gfb, gt}
    lvalues: list = field(default_factory=list)
    ap_tab: Tab1 | None = None


@dataclass
class UnresolvedRange:
    el: float
    eh: float
    lrf: int
    lfw: int
    spi: float
    ap: float
    lssf: int
    naps: int
    awri: float
    # list of dicts {l, j, d, amun, amug, amuf, amux, es, gno, gg, gf, gx, int}
    jsequences: list = field(default_factory=list)


@dataclass
class ENDFFile:
    path: Path
    mat: int
    za: float
    awr: float
    sections: dict  # (mf, mt) -> list of 66-char strings

    @classmethod
    def read(cls, path) -> "ENDFFile":
        path = Path(path)
        sections: dict = {}
        mat = None
        with open(path, "r", encoding="ascii", errors="replace") as f:
            for raw in f:
                line = raw.rstrip("\n\r")
                if len(line) < 75:
                    continue
                try:
                    m = int(line[66:70])
                    mf = int(line[70:72])
                    mt = int(line[72:75])
                except ValueError:
                    continue
                if m <= 0 or mf == 0 or mt == 0:
                    continue  # SEND/FEND/MEND/TEND or tape id
                if mat is None:
                    mat = m
                sections.setdefault((mf, mt), []).append(line[0:66].ljust(66))
        sec = Section(sections[(1, 451)])
        za, awr, *_ = sec.cont()
        return cls(path=path, mat=mat, za=za, awr=awr, sections=sections)

    # ------------------------------------------------------------------
    def section(self, mf: int, mt: int) -> Section:
        return Section(self.sections[(mf, mt)])

    def has(self, mf: int, mt: int) -> bool:
        return (mf, mt) in self.sections

    def mts(self, mf: int) -> list[int]:
        return sorted(mt for (f, mt) in self.sections if f == mf)

    def description(self) -> list[str]:
        """Descriptive text of MF1/MT451 (NWD lines)."""
        sec = self.section(1, 451)
        sec.cont()                      # HEAD
        c = sec.cont()                  # CONT: ELIS, STA, LIS, LISO, 0, NFOR
        c = sec.cont()                  # CONT: AWI, EMAX, LREL, 0, NSUB, NVER
        c = sec.cont()                  # CONT: TEMP, 0, LDRV, 0, NWD, NXC
        nwd = c[4]
        return [sec.text() for _ in range(nwd)]

    def mf3(self, mt: int):
        """Return (QM, QI, LR, Tab1) for MF3/MT."""
        sec = self.section(3, mt)
        sec.cont()
        (qm, qi, _, lr, _, _), tab = sec.tab1()
        return qm, qi, lr, tab

    # ------------------------------------------------------------------
    def resonances(self):
        """Parse MF2/MT151. Returns (resolved_ranges, unresolved_ranges, info)."""
        if not self.has(2, 151):
            return [], [], {}
        sec = self.section(2, 151)
        za, awr, _, _, nis, _ = sec.cont()
        resolved, unresolved = [], []
        info = {"nis": nis, "ranges": []}
        for _iso in range(nis):
            zai, abn, _, lfw, ner, _ = sec.cont()
            for _r in range(ner):
                el, eh, lru, lrf, nro, naps = sec.cont()
                info["ranges"].append({"el": el, "eh": eh, "lru": lru, "lrf": lrf,
                                       "nro": nro, "naps": naps, "lfw": lfw})
                ap_tab = None
                if nro != 0:
                    _, ap_tab = sec.tab1()
                if lru == 0:
                    sec.cont()  # SPI, AP, 0, 0, NLS=0, 0
                    continue
                if lru == 1:
                    if lrf in (1, 2):
                        spi, ap, _, _, nls, _ = sec.cont()
                        rr = ResolvedRange(el, eh, lrf, spi, ap, naps, nro, awr, ap_tab=ap_tab)
                        for _l in range(nls):
                            (awri, qx, l, lrx, _, nrs), v = sec.list()
                            v = v.reshape(nrs, 6) if nrs > 0 else np.zeros((0, 6))
                            rr.awri = awri
                            rr.lvalues.append({"l": l, "apl": 0.0, "qx": qx, "lrx": lrx,
                                               "er": v[:, 0], "aj": v[:, 1], "gt": v[:, 2],
                                               "gn": v[:, 3], "gg": v[:, 4], "gf": v[:, 5]})
                        resolved.append(rr)
                    elif lrf == 3:
                        spi, ap, lad, _, nls, nlsc = sec.cont()
                        rr = ResolvedRange(el, eh, lrf, spi, ap, naps, nro, awr, ap_tab=ap_tab)
                        for _l in range(nls):
                            (awri, apl, l, _, _, nrs), v = sec.list()
                            v = v.reshape(nrs, 6) if nrs > 0 else np.zeros((0, 6))
                            rr.awri = awri
                            rr.lvalues.append({"l": l, "apl": apl,
                                               "er": v[:, 0], "aj": v[:, 1], "gn": v[:, 2],
                                               "gg": v[:, 3], "gfa": v[:, 4], "gfb": v[:, 5]})
                        resolved.append(rr)
                    else:
                        raise NotImplementedError(
                            f"{self.path.name}: resolved LRF={lrf} not implemented")
                elif lru == 2:
                    if lrf == 1 and lfw == 0:
                        spi, ap, lssf, _, nls, _ = sec.cont()
                        ur = UnresolvedRange(el, eh, lrf, lfw, spi, ap, lssf, naps, awr)
                        for _l in range(nls):
                            (awri, _, l, _, _, njs), v = sec.list()
                            v = v.reshape(njs, 6)
                            ur.awri = awri
                            for row in v:
                                ur.jsequences.append({"l": l, "d": np.array([row[0]]), "aj": row[1],
                                                      "amun": row[2], "gno": np.array([row[3]]),
                                                      "gg": np.array([row[4]]), "es": None,
                                                      "amug": 0.0, "amuf": 0.0, "amux": 0.0,
                                                      "gf": np.array([0.0]), "gx": np.array([0.0])})
                        unresolved.append(ur)
                    elif lrf == 2:
                        spi, ap, lssf, _, nls, _ = sec.cont()
                        ur = UnresolvedRange(el, eh, lrf, lfw, spi, ap, lssf, naps, awr)
                        for _l in range(nls):
                            awri, _, l, _, njs, _ = sec.cont()
                            ur.awri = awri
                            for _j in range(njs):
                                (aj, _, intp, _, _, ne), v = sec.list()
                                head = v[:6]
                                tab = v[6:].reshape(ne, 6)
                                ur.jsequences.append({
                                    "l": l, "aj": aj, "int": intp,
                                    "amux": head[2], "amun": head[3], "amug": head[4], "amuf": head[5],
                                    "es": tab[:, 0], "d": tab[:, 1], "gx": tab[:, 2],
                                    "gno": tab[:, 3], "gg": tab[:, 4], "gf": tab[:, 5]})
                        unresolved.append(ur)
                    else:
                        raise NotImplementedError(
                            f"{self.path.name}: unresolved LRF={lrf}, LFW={lfw} not implemented")
                else:
                    raise NotImplementedError(f"LRU={lru}")
        return resolved, unresolved, info
