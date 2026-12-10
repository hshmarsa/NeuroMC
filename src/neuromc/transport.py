"""Numba Monte Carlo transport kernel (history-based, continuous energy).

Physics model (decisions approved with documented limitations, see DECISION_LOG.md):
  * geometry invariant along z (2D cells), neutron directions are 3D unit
    vectors (u, v, w); a path length s moves the neutron by (u s, v s) in the
    plane.  "Point" source = infinite line source along z, emission isotropic in 3D;
  * collisions: nuclide chosen with probability N_i sigma_t,i / Sigma_t, reaction
    with probability sigma_r,i / sigma_t,i;
  * elastic and discrete-level inelastic scattering: isotropic in the centre-of-mass
    frame with exact two-body kinematics (energy-angle correlation preserved);
  * thermal motion: free-gas target velocity (constant-cross-section algorithm)
    for elastic scattering below E_fg = 400 kT, Doppler-broadened cross sections;
  * continuum neutron emission (MT91, (n,2n), ...): evaporation spectrum in the
    CM frame with nuclear temperature theta = sqrt(E*/a), a = A/8 MeV^-1
    (systematics, approximate), multiplicity m carried as a weight factor;
  * capture and other absorption terminate the history (analog mode) or reduce
    the weight (implicit capture mode).

Random numbers (D-014): 63-bit LCG (MCNP/OpenMC constants, period 2^63) with one
sub-stream of STRIDE = 2^24 numbers per history obtained by skip-ahead (seed of
global history g = skip(seed0, g*STRIDE)), so the results do not depend on the
number of threads.  There are 2^63 / 2^24 = 2^39 distinct sub-streams: global
history indices are effectively taken modulo 2^39 (int64/uint64 wrap-around), and
two histories share random numbers only if their indices coincide modulo 2^39 or
if one of them consumes more than STRIDE numbers.  The kernel counts the numbers
drawn by every history (all progeny included): diag[10] = maximum per history,
diag[11] = number of histories that exceeded STRIDE (must be 0).

Diagnostics (diag[k], per batch): 0 collisions, 1 particles abandoned after
MAX_STEPS flights, 2 weight escaping along z in vacuum, 3 histories with more than
one entry into D (several split copies of one history; a single particle cannot
re-enter D in this geometry), 4 split copies banked, 5 roulette kills, 6 bank
overflows, 7 flight segments, 8 weight created by multiplicity, 9 source-sampling
failures (rejection loop exhausted: the history is not scored and the driver
raises an error), 10 max random numbers per history, 11 histories > STRIDE.

Audit corrections of 2026-12-10 (reports/FINAL_CHANGELOG.md): source-sampling
failures are flagged instead of silently accepted (P1-01); the spectral tally uses
the exact length of the segment inside the scoring disk (P1-02); random-number
consumption per history is counted (P1-03).  None of these changes alters the
sequence of random numbers, so all other tallies are bit-identical to V1.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

# ------------------------------------------------------------------ RNG
MASK63 = np.uint64(0x7FFFFFFFFFFFFFFF)
LCG_G = np.uint64(2806196910506780709)
LCG_C = np.uint64(1)
STRIDE = 16777216                      # random numbers reserved per history (2^24)
INV53 = 1.0 / 9007199254740992.0       # 2^-53

# reaction types (must match nuclear_data.py)
RT_ELASTIC, RT_LEVEL, RT_CONTINUUM, RT_CAPTURE, RT_ABSORB = 0, 1, 2, 3, 4
FLAG_TARGET, FLAG_DET, FLAG_FE = 1, 2, 4

# scalar tally indices
T_TL, T_COL, T_AN, D_EV, D_AN, D_CUR, LEAK, ABSW = 0, 1, 2, 3, 4, 5, 6, 7
N_SCALAR = 8
N_MAT = 5
N_ACT = 6
N_DIAG = 12
MAX_STEPS = 2000000                    # flights per particle before it is abandoned (diag[1])
MAX_WATT_TRIES = 1000                  # truncation rejection in sample_watt
MAX_SOURCE_REJECT = 10000000           # energy-class rejection in sample_source (source biasing)


@njit(cache=True)
def rand(st):
    """Next uniform number in (0, 1).  st[0] = LCG state; if st has a second
    element, st[1] counts the numbers drawn (audit instrumentation, P1-03)."""
    s = (LCG_G * st[0] + LCG_C) & MASK63
    st[0] = s
    if st.size > 1:
        st[1] += np.uint64(1)
    return (float(s >> np.uint64(10)) + 0.5) * INV53


@njit(cache=True)
def skip_ahead(seed, n):
    g = LCG_G
    c = LCG_C
    g_new = np.uint64(1)
    c_new = np.uint64(0)
    nn = np.uint64(n)
    one = np.uint64(1)
    while nn > np.uint64(0):
        if (nn & one) == one:
            g_new = (g_new * g) & MASK63
            c_new = (c_new * g + c) & MASK63
        c = ((g + one) * c) & MASK63
        g = (g * g) & MASK63
        nn = nn >> one
    return (g_new * np.uint64(seed) + c_new) & MASK63


# ------------------------------------------------------------------ tables
@njit(cache=True)
def bsearch(arr, off, n, E):
    if E <= arr[off]:
        return 0
    if E >= arr[off + n - 1]:
        return n - 2
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if arr[off + mid] <= E:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True)
def interp_tab(xarr, yarr, off, n, E):
    i = bsearch(xarr, off, n, E)
    e0 = xarr[off + i]
    e1 = xarr[off + i + 1]
    f = (E - e0) / (e1 - e0)
    if f < 0.0:
        f = 0.0
    elif f > 1.0:
        f = 1.0
    return yarr[off + i] + f * (yarr[off + i + 1] - yarr[off + i])


@njit(cache=True)
def det_efficiency(E):
    if E < 0.125:
        return 0.9
    elif E <= 10.0:
        return 0.1
    return 0.001


@njit(cache=True)
def ebin(E, lnemin, dln, nb):
    k = int((math.log(E) - lnemin) / dln)
    if k < 0:
        k = 0
    elif k >= nb:
        k = nb - 1
    return k


# ------------------------------------------------------------------ geometry
@njit(cache=True)
def locate(x, y, ctype, cp):
    for i in range(ctype.size):
        if ctype[i] == 0:
            if cp[i, 0] <= x < cp[i, 1] and cp[i, 2] <= y < cp[i, 3]:
                return i
        else:
            dx = x - cp[i, 0]
            dy = y - cp[i, 1]
            r2 = dx * dx + dy * dy
            if cp[i, 2] * cp[i, 2] <= r2 < cp[i, 3] * cp[i, 3]:
                return i
    return -1


@njit(cache=True)
def dist_surface(x, y, u, v, xl, yl, circ):
    """3D path length to the nearest surface crossing (inf if none)."""
    d = 1e300
    eps = 1e-12
    if u != 0.0:
        for k in range(xl.size):
            t = (xl[k] - x) / u
            if t > eps and t < d:
                d = t
    if v != 0.0:
        for k in range(yl.size):
            t = (yl[k] - y) / v
            if t > eps and t < d:
                d = t
    a = u * u + v * v
    if a > 0.0:
        for k in range(circ.shape[0]):
            dx = x - circ[k, 0]
            dy = y - circ[k, 1]
            R = circ[k, 2]
            b = dx * u + dy * v
            c = dx * dx + dy * dy - R * R
            disc = b * b - a * c
            if disc > 0.0:
                sq = math.sqrt(disc)
                t1 = (-b - sq) / a
                if t1 > eps:
                    if t1 < d:
                        d = t1
                else:
                    t2 = (-b + sq) / a
                    if t2 > eps and t2 < d:
                        d = t2
    return d


@njit(cache=True)
def disk_chord(x, y, u, v, s, r2):
    """3D path length of the flight segment {(x + t u, y + t v): 0 <= t <= s} that lies
    inside the disk x^2 + y^2 < r2 (centred at the origin, infinite along z).

    t is the 3D path length (the in-plane displacement is t (u, v), |(u, v)| <= 1), so
    the returned value is a true 3D track length.  Roots of a t^2 + 2 b t + c = 0 are
    computed in the cancellation-free form; a tangent line (disc <= 0) gives 0; a
    direction parallel to z (a = 0) gives s if the point is inside the disk, else 0."""
    a = u * u + v * v
    c = x * x + y * y - r2
    if a <= 1e-300:
        return s if c < 0.0 else 0.0
    b = x * u + y * v
    disc = b * b - a * c
    if disc <= 0.0:
        return 0.0
    sq = math.sqrt(disc)
    q = -(b + sq) if b >= 0.0 else sq - b
    ta = q / a
    tb = c / q
    t1 = min(ta, tb)
    t2 = max(ta, tb)
    lo = t1 if t1 > 0.0 else 0.0
    hi = t2 if t2 < s else s
    return hi - lo if hi > lo else 0.0


# ------------------------------------------------------------------ directions / kinematics
@njit(cache=True)
def iso_dir(st):
    w = 2.0 * rand(st) - 1.0
    phi = 2.0 * math.pi * rand(st)
    s = math.sqrt(max(0.0, 1.0 - w * w))
    return s * math.cos(phi), s * math.sin(phi), w


@njit(cache=True)
def rotate(u0, v0, w0, mu, phi):
    c = math.cos(phi)
    s = math.sin(phi)
    a = math.sqrt(max(0.0, 1.0 - mu * mu))
    b = math.sqrt(max(0.0, 1.0 - w0 * w0))
    if b > 1e-10:
        u = mu * u0 + a * (u0 * w0 * c - v0 * s) / b
        v = mu * v0 + a * (v0 * w0 * c + u0 * s) / b
        w = mu * w0 - a * b * c
    else:
        b = math.sqrt(max(0.0, 1.0 - v0 * v0))
        u = mu * u0 + a * (u0 * v0 * c + w0 * s) / b
        v = mu * v0 - a * b * c
        w = mu * w0 + a * (v0 * w0 * c - u0 * s) / b
    return u, v, w


@njit(cache=True)
def sample_target_velocity(st, E, u, v, w, A, kT):
    """Free-gas target velocity, constant cross-section algorithm (MCNP/OpenMC)."""
    beta_vn = math.sqrt(A * E / kT)
    alpha = 1.0 / (1.0 + math.sqrt(math.pi) * beta_vn / 2.0)
    beta_vt_sq = 0.0
    mu = 0.0
    for _ in range(100000):
        r1 = rand(st)
        r2 = rand(st)
        if rand(st) < alpha:
            beta_vt_sq = -math.log(r1 * r2)
        else:
            c = math.cos(0.5 * math.pi * rand(st))
            beta_vt_sq = -math.log(r1) - math.log(r2) * c * c
        beta_vt = math.sqrt(beta_vt_sq)
        mu = 2.0 * rand(st) - 1.0
        acc = math.sqrt(max(0.0, beta_vn * beta_vn + beta_vt_sq - 2.0 * beta_vn * beta_vt * mu)) / (beta_vn + beta_vt)
        if rand(st) < acc:
            break
    vt = math.sqrt(beta_vt_sq * kT / A)
    tu, tv, tw = rotate(u, v, w, mu, 2.0 * math.pi * rand(st))
    return vt * tu, vt * tv, vt * tw


@njit(cache=True)
def cm_emission(st, E, u, v, w, A, Vx, Vy, Vz, mode, Q):
    """Two-body emission isotropic in the CM frame.

    Velocities in units where E = |v|^2.  mode 0: elastic (|v_c| conserved);
    mode 1: discrete level of Q (<0): |v_c'|^2 = |v_c|^2 + Q A/(A+1);
    mode 2: evaporation, |v_c'|^2 = eps sampled from eps*exp(-eps/theta).
    Returns E', u', v', w'."""
    sn = math.sqrt(E)
    vnx, vny, vnz = sn * u, sn * v, sn * w
    cx = (vnx + A * Vx) / (A + 1.0)
    cy = (vny + A * Vy) / (A + 1.0)
    cz = (vnz + A * Vz) / (A + 1.0)
    rx, ry, rz = vnx - cx, vny - cy, vnz - cz
    sc2 = rx * rx + ry * ry + rz * rz
    if mode == 1:
        sc2 = sc2 + Q * A / (A + 1.0)
    elif mode == 2:
        eav = sc2 * (A + 1.0) / A + Q          # CM kinetic energy available (eV)
        if eav <= 0.0:
            sc2 = 0.0
        else:
            theta = math.sqrt(eav * 1e-6 / (A / 8.0)) * 1e6
            eps = eav
            for _ in range(200):
                eps = -theta * math.log(rand(st) * rand(st))
                if eps < eav:
                    break
            if eps >= eav:
                eps = eav * rand(st)
            sc2 = eps
    if sc2 < 0.0:
        sc2 = 0.0
    sc = math.sqrt(sc2)
    ou, ov, ow = iso_dir(st)
    nx = cx + sc * ou
    ny = cy + sc * ov
    nz = cz + sc * ow
    E2 = nx * nx + ny * ny + nz * nz
    if E2 <= 1e-12:
        u2, v2, w2 = iso_dir(st)
        return 1e-5, u2, v2, w2
    s = math.sqrt(E2)
    return E2, nx / s, ny / s, nz / s


# ------------------------------------------------------------------ source
@njit(cache=True)
def sample_watt(st, a, b, emax_ev):
    """Watt spectrum chi(E) ~ exp(-E/a) sinh(sqrt(bE)) (E, a in MeV), D-011.
    Exact algorithm: Maxwellian w (temperature a) then
    E = w + a^2 b/4 + (2 xi - 1) sqrt(a^2 b w).  Truncated to 1e-5 eV < E < emax by
    rejection, i.e. the sampled law is the normalised Watt pdf restricted to that
    interval (rejected mass ~7e-6 for emax = 20 MeV).  Returns -1.0 (failure flag) if
    MAX_WATT_TRIES proposals are all rejected (V1 silently returned emax/2)."""
    for _ in range(MAX_WATT_TRIES):
        c = math.cos(0.5 * math.pi * rand(st))
        wmx = -a * (math.log(rand(st)) + math.log(rand(st)) * c * c)
        E = wmx + 0.25 * a * a * b + (2.0 * rand(st) - 1.0) * math.sqrt(a * a * b * wmx)
        E = E * 1e6
        if 1e-5 < E < emax_ev:
            return E
    return -1.0


@njit(cache=True)
def sample_source(st, opt, sb_e, sb_phi, sb_cdf, sb_ratio):
    """Return E, u, v, w, weight, phi, ibin.  If sb_cdf.size > 0, the (E-bin, phi-bin)
    cell is sampled from q (cumulative sb_cdf) and the weight is p/q (sb_ratio); within
    the cell, E follows the physical law conditioned on the energy class (rejection
    from the Watt sampler) and phi is uniform.  ibin = -2 flags a sampling failure
    (Watt truncation or energy-class rejection exhausted): the caller must not score
    the history (P1-01: V1 could silently keep an energy outside the selected class)."""
    a = opt[11]
    b = opt[12]
    emax = opt[13]
    if sb_cdf.size == 0:
        E = sample_watt(st, a, b, emax)
        if E < 0.0:
            return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -2
        w = 2.0 * rand(st) - 1.0
        phi = 2.0 * math.pi * rand(st)
        s = math.sqrt(max(0.0, 1.0 - w * w))
        return E, s * math.cos(phi), s * math.sin(phi), w, 1.0, phi, -1
    xi = rand(st)
    k = 0
    while k < sb_cdf.size - 1 and xi > sb_cdf[k]:
        k += 1
    nphi = sb_phi.size - 1
    ie = k // nphi
    ip = k - ie * nphi
    elo = sb_e[ie]
    ehi = sb_e[ie + 1]
    E = -1.0
    accepted = False
    for _ in range(MAX_SOURCE_REJECT):
        E = sample_watt(st, a, b, emax)
        if E < 0.0:
            break
        if elo <= E < ehi:
            accepted = True
            break
    if not accepted:
        return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -2
    phi = sb_phi[ip] + (sb_phi[ip + 1] - sb_phi[ip]) * rand(st)
    w = 2.0 * rand(st) - 1.0
    s = math.sqrt(max(0.0, 1.0 - w * w))
    return E, s * math.cos(phi), s * math.sin(phi), w, sb_ratio[k], phi, k


# ------------------------------------------------------------------ importance map
@njit(cache=True)
def importance(x, y, imp_x, imp_val, ymax):
    if imp_x.size == 0 or abs(y) > ymax:
        return 1.0
    k = 0
    while k < imp_x.size and x >= imp_x[k]:
        k += 1
    return imp_val[k]


# ------------------------------------------------------------------ main kernel
@njit(cache=True)
def _history(hidx, seed, st, h, diag, rec, geo, xs, tfs, opt, iopt, imp_x, imp_val,
             sb_e, sb_phi, sb_cdf, sb_ratio, bank):
    ctype, cp, cmat, cflag, xl, yl, circ = geo
    (nuc_E, nuc_Eoff, nuc_En, nuc_tot, nuc_xs, nuc_xsoff, nuc_roff, nuc_nr, nuc_awr,
     r_type, r_q, r_mult, mat_noff, mat_nn, mat_nuc, mat_dens, mat_E, mat_Eoff, mat_En,
     mat_St) = xs
    tf_E, tf_y, tf_off, tf_n = tfs
    implicit = iopt[0] == 1
    splitting = iopt[1] == 1
    lab_iso = iopt[3] == 1
    nfe = iopt[4]
    neb = iopt[5]
    record = iopt[6] == 1
    maxbank = iopt[7]
    kT = opt[0]
    efg = opt[1]
    w_rr = opt[2]
    w_surv = opt[3]
    fe_x0 = opt[4]
    fe_x1 = opt[5]
    rspec2 = opt[6] * opt[6]
    lnemin = math.log(opt[7])
    dln = (math.log(opt[8]) - lnemin) / neb
    imp_ymax = opt[14]
    fe_dx = (fe_x1 - fe_x0) / nfe
    o_actTL = N_SCALAR + N_MAT
    o_actCOL = o_actTL + N_ACT * nfe
    o_spec = o_actCOL + N_ACT * nfe
    o_dspec = o_spec + neb
    o_tspec = o_dspec + neb

    sig_r = np.empty(N_ACT)
    st[0] = skip_ahead(seed, (iopt[8] + hidx) * STRIDE)     # iopt[8] = stream offset of the run
    if st.size > 1:
        st[1] = np.uint64(0)                                 # random numbers drawn by this history
    for k in range(h.size):
        h[k] = 0.0
    E, u, v, w, wgt, phi0, sbk = sample_source(st, opt, sb_e, sb_phi, sb_cdf, sb_ratio)
    if sbk == -2:
        diag[9] += 1.0          # sampling failure: history not scored, driver raises an error
        return
    if record:
        rec[hidx, 0] = E
        rec[hidx, 1] = phi0
        rec[hidx, 2] = w
        rec[hidx, 3] = wgt
    x = opt[9]
    y = opt[10]
    cell = locate(x, y, ctype, cp)
    nbank = 0
    n_dent = 0
    while True:
        alive = cell >= 0
        if not alive:
            h[LEAK] += wgt
        imp_cur = importance(x, y, imp_x, imp_val, imp_ymax) if splitting else 1.0
        nsteps = 0
        while alive:
            nsteps += 1
            if nsteps > MAX_STEPS:
                diag[1] += 1.0
                break
            mat = cmat[cell]
            flag = cflag[cell]
            St = 0.0
            if mat >= 0:
                St = interp_tab(mat_E, mat_St, mat_Eoff[mat], mat_En[mat], E)
            dsurf = dist_surface(x, y, u, v, xl, yl, circ)
            dcol = 1e300
            if St > 0.0:
                dcol = -math.log(rand(st)) / St
            collide = dcol < dsurf
            s = dcol if collide else dsurf
            if s >= 1e299:
                diag[2] += wgt          # moving parallel to z in vacuum: never returns
                h[LEAK] += wgt
                break
            diag[7] += 1.0
            # ---------------- track-length estimators on the segment [0, s]
            if (flag & FLAG_TARGET) != 0:
                h[T_TL] += wgt * s * interp_tab(tf_E, tf_y, tf_off[0], tf_n[0], E)
            if (flag & FLAG_FE) != 0:
                xa = x
                xb = x + u * s
                if xa > xb:
                    xa, xb = xb, xa
                ja = int((xa - fe_x0) / fe_dx)
                jb = int((xb - fe_x0) / fe_dx)
                ja = min(max(ja, 0), nfe - 1)
                jb = min(max(jb, 0), nfe - 1)
                for r in range(N_ACT):
                    sig_r[r] = interp_tab(tf_E, tf_y, tf_off[1 + r], tf_n[1 + r], E)
                for j in range(ja, jb + 1):
                    if ja == jb:
                        lpath = s
                    else:
                        lo = max(xa, fe_x0 + j * fe_dx)
                        hi = min(xb, fe_x0 + (j + 1) * fe_dx)
                        lpath = (hi - lo) / abs(u) if hi > lo else 0.0
                    for r in range(N_ACT):
                        h[o_actTL + r * nfe + j] += wgt * lpath * sig_r[r]
            # diagnostic spectra (instruction 9): exact 3D length inside the disk r < r_spec
            # (V1 used the segment midpoint, exact only because r_spec = 1.25 cm is also a
            # tracking surface in every configuration; P1-02) and full length in the target
            lsp = disk_chord(x, y, u, v, s, rspec2)
            if lsp > 0.0 or (flag & FLAG_TARGET) != 0:
                kb = ebin(E, lnemin, dln, neb)
                if lsp > 0.0:
                    h[o_spec + kb] += wgt * lsp
                if (flag & FLAG_TARGET) != 0:
                    h[o_tspec + kb] += wgt * s
            x += s * u
            y += s * v
            if not collide:
                # ---------------- surface crossing
                a2 = math.sqrt(u * u + v * v)
                x += 1e-9 * u / a2
                y += 1e-9 * v / a2
                newcell = locate(x, y, ctype, cp)
                if newcell < 0:
                    h[LEAK] += wgt
                    alive = False
                    break
                if (cflag[newcell] & FLAG_DET) != 0 and (flag & FLAG_DET) == 0:
                    eff = det_efficiency(E)
                    h[D_EV] += wgt * eff
                    h[D_CUR] += wgt
                    h[o_dspec + ebin(E, lnemin, dln, neb)] += wgt
                    if rand(st) < eff:
                        h[D_AN] += wgt
                    n_dent += 1
                if splitting:
                    imp_new = importance(x, y, imp_x, imp_val, imp_ymax)
                    if imp_new != imp_cur:
                        ratio = imp_new / imp_cur
                        if ratio > 1.0:
                            n = int(ratio)
                            if rand(st) < ratio - n:
                                n += 1
                            wcopy = wgt / ratio
                            unstored = 0
                            for _c in range(n - 1):
                                if nbank < maxbank:
                                    bank[nbank, 0] = x
                                    bank[nbank, 1] = y
                                    bank[nbank, 2] = u
                                    bank[nbank, 3] = v
                                    bank[nbank, 4] = w
                                    bank[nbank, 5] = E
                                    bank[nbank, 6] = wcopy
                                    bank[nbank, 7] = newcell
                                    nbank += 1
                                    diag[4] += 1.0
                                else:
                                    diag[6] += 1.0
                                    unstored += 1   # weight of an unstored copy stays on this particle
                            wgt = wcopy * (1 + unstored)
                        else:
                            if rand(st) < ratio:
                                wgt = wgt / ratio
                            else:
                                diag[5] += 1.0
                                alive = False
                                break
                        imp_cur = imp_new
                cell = newcell
                continue
            # ---------------- collision
            diag[0] += 1.0
            if (flag & FLAG_TARGET) != 0:
                h[T_COL] += wgt * interp_tab(tf_E, tf_y, tf_off[0], tf_n[0], E) / St
            if (flag & FLAG_FE) != 0:
                j = int((x - fe_x0) / fe_dx)
                j = min(max(j, 0), nfe - 1)
                for r in range(N_ACT):
                    h[o_actCOL + r * nfe + j] += wgt * interp_tab(tf_E, tf_y, tf_off[1 + r], tf_n[1 + r], E) / St
            # choose nuclide
            nn = mat_nn[mat]
            off = mat_noff[mat]
            xi = rand(st) * St
            inuc = mat_nuc[off + nn - 1]
            dens = mat_dens[off + nn - 1]
            acc = 0.0
            for kk in range(nn):
                ii = mat_nuc[off + kk]
                stn = mat_dens[off + kk] * interp_tab(nuc_E, nuc_tot, nuc_Eoff[ii], nuc_En[ii], E)
                acc += stn
                if xi <= acc:
                    inuc = ii
                    dens = mat_dens[off + kk]
                    break
            eo = nuc_Eoff[inuc]
            en = nuc_En[inuc]
            ki = bsearch(nuc_E, eo, en, E)
            f = (E - nuc_E[eo + ki]) / (nuc_E[eo + ki + 1] - nuc_E[eo + ki])
            f = min(max(f, 0.0), 1.0)
            nr = nuc_nr[inuc]
            ro = nuc_roff[inuc]
            xo = nuc_xsoff[inuc]
            tot = 0.0
            sabs = 0.0
            for r in range(nr):
                base = xo + r * en + ki
                sr = nuc_xs[base] + f * (nuc_xs[base + 1] - nuc_xs[base])
                tot += sr
                if r_type[ro + r] == RT_CAPTURE or r_type[ro + r] == RT_ABSORB:
                    sabs += sr
            if tot <= 0.0:
                continue
            if implicit:
                pabs = sabs / tot
                h[ABSW] += wgt * pabs
                h[N_SCALAR + mat] += wgt * pabs
                wgt = wgt * (1.0 - pabs)
                if tot - sabs <= 0.0:
                    alive = False
                    break
                xi = rand(st) * (tot - sabs)
            else:
                xi = rand(st) * tot
            acc = 0.0
            rsel = nr - 1
            for r in range(nr):
                t = r_type[ro + r]
                if implicit and (t == RT_CAPTURE or t == RT_ABSORB):
                    continue
                base = xo + r * en + ki
                acc += nuc_xs[base] + f * (nuc_xs[base + 1] - nuc_xs[base])
                if xi <= acc:
                    rsel = r
                    break
            t = r_type[ro + rsel]
            if t == RT_CAPTURE or t == RT_ABSORB:
                if (flag & FLAG_TARGET) != 0 and t == RT_CAPTURE:
                    h[T_AN] += wgt
                h[ABSW] += wgt
                h[N_SCALAR + mat] += wgt
                alive = False
                break
            A = nuc_awr[inuc]
            if t == RT_ELASTIC:
                Vx = 0.0
                Vy = 0.0
                Vz = 0.0
                if E < efg:
                    Vx, Vy, Vz = sample_target_velocity(st, E, u, v, w, A, kT)
                E, u, v, w = cm_emission(st, E, u, v, w, A, Vx, Vy, Vz, 0, 0.0)
            elif t == RT_LEVEL:
                E, u, v, w = cm_emission(st, E, u, v, w, A, 0.0, 0.0, 0.0, 1, r_q[ro + rsel])
            else:
                E, u, v, w = cm_emission(st, E, u, v, w, A, 0.0, 0.0, 0.0, 2, r_q[ro + rsel])
                diag[8] += wgt * (r_mult[ro + rsel] - 1.0)     # weight created by multiplicity
                wgt = wgt * r_mult[ro + rsel]
            if lab_iso:
                u, v, w = iso_dir(st)
            if E < 1e-5:
                E = 1e-5
            # Russian roulette (implicit capture / splitting weights)
            if implicit:
                wi = wgt * imp_cur
                if wi < w_rr:
                    if rand(st) < wi / w_surv:
                        wgt = w_surv / imp_cur
                    else:
                        diag[5] += 1.0
                        alive = False
                        break
        if nbank == 0:
            break
        nbank -= 1
        x = bank[nbank, 0]
        y = bank[nbank, 1]
        u = bank[nbank, 2]
        v = bank[nbank, 3]
        w = bank[nbank, 4]
        E = bank[nbank, 5]
        wgt = bank[nbank, 6]
        cell = int(bank[nbank, 7])
    if n_dent > 1:
        diag[3] += 1.0
    if st.size > 1:
        ndraw = float(st[1])
        if ndraw > diag[10]:
            diag[10] = ndraw
        if ndraw > STRIDE:
            diag[11] += 1.0     # sub-stream overrun: overlaps the next history's stream
    if record:
        rec[hidx, 4] = h[D_EV]
        rec[hidx, 5] = h[T_TL]


@njit(parallel=True, cache=True)
def run_kernel(n_hist, n_batch, seed, ntally, geo, xs, tfs, opt, iopt, imp_x, imp_val,
               sb_e, sb_phi, sb_cdf, sb_ratio, rec):
    """Run n_hist histories split in n_batch independent batches (parallel).

    Returns S1, S2 (per batch sums of per-history scores and squared scores),
    S3, S4 for the scalar tallies (variance of the variance), and diagnostics.
    Scores are accumulated per complete source history (all split copies included)."""
    S1 = np.zeros((n_batch, ntally))
    S2 = np.zeros((n_batch, ntally))
    S34 = np.zeros((n_batch, 2, N_SCALAR))
    DG = np.zeros((n_batch, N_DIAG))
    per = (n_hist + n_batch - 1) // n_batch
    for b in prange(n_batch):
        st = np.zeros(2, dtype=np.uint64)      # [LCG state, draws of the current history]
        h = np.zeros(ntally)
        bank = np.zeros((max(iopt[7], 1), 8))
        h0 = b * per
        h1 = min(n_hist, h0 + per)
        for hidx in range(h0, h1):
            _history(hidx, seed, st, h, DG[b], rec, geo, xs, tfs, opt, iopt, imp_x, imp_val,
                     sb_e, sb_phi, sb_cdf, sb_ratio, bank)
            for k in range(ntally):
                hk = h[k]
                if hk != 0.0:
                    S1[b, k] += hk
                    S2[b, k] += hk * hk
            for k in range(N_SCALAR):
                h2 = h[k] * h[k]
                S34[b, 0, k] += h2 * h[k]
                S34[b, 1, k] += h2 * h2
    return S1, S2, S34, DG
