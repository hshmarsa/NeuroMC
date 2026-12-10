"""2D (z-invariant) constructive geometry of the experimental cavity.

Coordinates in cm, origin at the cavity centre (target T), x to the right
(towards the hatch and detector D), y upwards (towards the source recess).
Interpretation of the (not-to-scale) figure of the assignment -- see
DECISION_LOG.md D-010 for the reading of each dimension:
  * cavity (vacuum)            : [-40, 40]^2, lined with 1 mm Cd on the cavity side
                                 (Cd occupies the outer 1 mm of the 80 cm cavity);
  * borated-PE walls           : out to |x|, |y| = 50 (10 cm); red dashed line = x,y = +-50;
  * source recess              : x in [-5, 5], y in [40, 50], lined with Cd, source S at (0, 45);
  * hatch (|y| < 20)           : borated PE x in [40, 45], iron x in [45, 55]
                                 (iron protrudes 5 cm beyond the wall);
  * external zone (vacuum)     : x in [50, 80], |y| < 20, bounded by the red dashed line;
  * detector D                 : cylinder of radius 1 cm centred at (60, 0) (vacuum, scored);
  * target T                   : In-115 cylinder centred at (0, 0), radius r_T (default 0.05 cm);
  * Bonner "sphere" (2D)       : PE annulus r in [1.25, R_out] centred at (0, 0).
Any point not inside a cell is outside the problem: the neutron is lost.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RECT, ANNULUS = 0, 1
FLAG_TARGET, FLAG_DET, FLAG_FE = 1, 2, 4
VACUUM = -1

SPHERE_OUTER_DIAMETERS_SET1 = {"none": None, "S5": 5.0, "S10": 10.0, "S19": 19.0, "S31": 31.0}
SPHERE_INNER_RADIUS = 1.25
SOURCE_POSITION = (0.0, 45.0)
DETECTOR = (60.0, 0.0, 1.0)            # cx, cy, radius
HATCH_FE = (45.0, 55.0)                 # x-range of iron
HATCH_HALF_HEIGHT = 20.0
CD = 0.1                                # cm


@dataclass
class Geometry:
    names: list
    cell_type: np.ndarray
    cell_p: np.ndarray
    cell_mat: np.ndarray
    cell_flag: np.ndarray
    xlines: np.ndarray
    ylines: np.ndarray
    circles: np.ndarray
    description: dict = field(default_factory=dict)

    def locate(self, x, y):
        for i in range(len(self.names)):
            if _inside(self.cell_type[i], self.cell_p[i], x, y):
                return i
        return -1

    def arrays(self):
        return (self.cell_type, self.cell_p, self.cell_mat, self.cell_flag,
                self.xlines, self.ylines, self.circles)


def _inside(t, p, x, y):
    if t == RECT:
        return p[0] <= x < p[1] and p[2] <= y < p[3]
    r2 = (x - p[0]) ** 2 + (y - p[1]) ** 2
    return p[2] ** 2 <= r2 < p[3] ** 2


def build_geometry(sphere="none", target_radius=0.05, cd_on_hatch=True, mat_index=None,
                   extra_xlines=(), extra_circles=((0.0, 0.0, SPHERE_INNER_RADIUS),),
                   box_x_max=80.0):
    """Build the cell list for one configuration.

    sphere        : key of SPHERE_OUTER_DIAMETERS_SET1 or an outer diameter in cm.
    target_radius : radius of the In-115 cylinder (cm); 0 removes the target ("no sample").
    mat_index     : mapping material name -> kernel material index.
    """
    mi = mat_index or {"PE": 0, "BPE": 1, "Cd": 2, "Fe": 3, "In115": 4}
    cells = []

    def rect(name, x0, x1, y0, y1, mat, flag=0):
        cells.append((name, RECT, (x0, x1, y0, y1), VACUUM if mat is None else mi[mat], flag))

    def ann(name, cx, cy, r0, r1, mat, flag=0):
        cells.append((name, ANNULUS, (cx, cy, r0, r1), VACUUM if mat is None else mi[mat], flag))

    if target_radius and target_radius > 0:
        ann("target_In115", 0.0, 0.0, 0.0, target_radius, "In115", FLAG_TARGET)
    if isinstance(sphere, str):
        D = SPHERE_OUTER_DIAMETERS_SET1[sphere]
    else:
        D = sphere
    if D:
        ann("bonner_PE", 0.0, 0.0, SPHERE_INNER_RADIUS, 0.5 * D, "PE")
    cx, cy, rd = DETECTOR
    ann("detector_D", cx, cy, 0.0, rd, None, FLAG_DET)
    h = HATCH_HALF_HEIGHT
    rect("hatch_Fe", HATCH_FE[0], HATCH_FE[1], -h, h, "Fe", FLAG_FE)
    rect("hatch_BPE", 40.0, 45.0, -h, h, "BPE")
    if not cd_on_hatch:
        rect("hatch_noCd_gap", 40.0 - CD, 40.0, -h, h, None)
    rect("cavity", -40.0 + CD, 40.0 - CD, -40.0 + CD, 40.0 - CD, None)
    rect("recess", -5.0 + CD, 5.0 - CD, 40.0 - CD, 50.0 - CD, None)
    rect("Cd_recess_top", -5.0 + CD, 5.0 - CD, 50.0 - CD, 50.0, "Cd")
    rect("Cd_recess_left", -5.0, -5.0 + CD, 40.0 - CD, 50.0, "Cd")
    rect("Cd_recess_right", 5.0 - CD, 5.0, 40.0 - CD, 50.0, "Cd")
    rect("Cd_lining", -40.0, 40.0, -40.0, 40.0, "Cd")
    rect("wall_BPE", -50.0, 50.0, -50.0, 50.0, "BPE")
    rect("external_zone", 50.0, box_x_max, -h, h, None)

    names = [c[0] for c in cells]
    ctype = np.array([c[1] for c in cells], dtype=np.int64)
    cp = np.array([c[2] for c in cells], dtype=np.float64)
    cmat = np.array([c[3] for c in cells], dtype=np.int64)
    cflag = np.array([c[4] for c in cells], dtype=np.int64)
    xl, yl, circ = set(), set(), set()
    for (_, t, p, _, _) in cells:
        if t == RECT:
            xl.update([p[0], p[1]]); yl.update([p[2], p[3]])
        else:
            if p[2] > 0:
                circ.add((p[0], p[1], p[2]))
            circ.add((p[0], p[1], p[3]))
    xl.update(extra_xlines)
    for c in extra_circles:
        circ.add(tuple(c))
    return Geometry(names=names, cell_type=ctype, cell_p=cp, cell_mat=cmat, cell_flag=cflag,
                    xlines=np.array(sorted(xl), dtype=np.float64),
                    ylines=np.array(sorted(yl), dtype=np.float64),
                    circles=np.array(sorted(circ), dtype=np.float64).reshape(-1, 3),
                    description={"sphere": sphere, "sphere_outer_diameter_cm": D,
                                 "target_radius_cm": target_radius, "cd_on_hatch": cd_on_hatch,
                                 "source": SOURCE_POSITION, "detector": DETECTOR})
