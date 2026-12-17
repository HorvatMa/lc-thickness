"""Azimuthal anchoring W of a patterned (BY) surface from twisted-cell spectra.

Cell: light enters through the patterned (weak, BY) plate and leaves through
the rubbed (strong) plate. Planar, zero pretilt, director angle linear in z:

    ψ(z) = ψ_BY + Φ z/d,     Φ = ψ_rub − ψ_BY   (bulk twist, |Φ| ≤ 90°)

Jones matrix of the twisted slab in the local director frame
(X = sqrt(Φ² + Γ²/4), Γ = 2π Δn(λ) d / λ):

    M = [[cos X − i(Γ/2) sin X/X,   Φ sin X/X],
         [−Φ sin X/X,               cos X + i(Γ/2) sin X/X]]

checked against a 3000-layer stepwise product (agreement ~1e-7, see
twist_demo.py --check). T(λ; P, A) = |â·R(ψ_rub) M R(−ψ_BY) p̂|², with the
polarizer P and analyzer A given as lab angles of their transmission axes.

Anchoring (Rapini–Papoular, F_s = ½ W sin²Δ on the BY plate only, rubbed
plate taken as infinitely strong). Region k is patterned with its BY easy
axis at θ_k from the rubbing; the whole pattern may be rotated by an unknown
assembly offset δ. With S_k = θ_k + δ the set twist, the BY director lags its
easy axis by Δ_k, where

    K22 (|S_k| − Δ_k)/d = (W/2) sin 2Δ_k ,      |Φ_k| = |S_k| − Δ_k .

Normally the twist takes the short way, S_k wrapped into (−90°, 90°]. For a
region with |θ_k| ≥ NEAR90 (e.g. a 90° cell) the twist sense is not set by
the pattern: both senses are tried (S_k or S_k ∓ 180°, i.e. |S_k| up to
90° + |δ|) and the one that fits better is kept.

The joint fit determines d, ψ_rub, δ and W from all spectra of all regions.
A region is (group, θ), group = measurement folder, so several folders can be
fitted together (W shared, ψ_rub per folder, δ shared or per folder). The
written pattern angle can carry an uncertainty σ_θ (FitSettings.theta_err),
fitted as a Gaussian prior on each region's angle (see fit_joint).
Only b = K22/W (extrapolation length) is set by the optics; W scales with the
K22 that is assumed.
"""
from dataclasses import dataclass, field
import csv
import json
import os
import re

import numpy as np
from scipy.optimize import least_squares, brentq

import model as base_model  # load_table, spectrum_from_table (unchanged)

DEG = np.pi / 180.0
NEAR90 = 85.0   # deg: regions with |θ| ≥ this get both twist senses tried


def free_sense(theta):
    """True if the twist sense of a region θ (deg) is not set by the pattern."""
    return abs(theta) >= NEAR90


# ------------------------------------------------------------------ optics
def transmission(lam_um, dn, d_um, psi_by, psi_rub, P, A):
    """T(λ) of the twisted slab between polarizer P and analyzer A (radians).

    lam_um, dn: arrays of the same shape; d_um may be an array broadcastable
    against them (used for the d scan).
    """
    phi = psi_rub - psi_by
    G = 2.0 * np.pi * dn * d_um / lam_um
    X = np.sqrt(phi ** 2 + (G / 2.0) ** 2)
    sx = np.sinc(X / np.pi)            # sin X / X, safe at X = 0
    m11 = np.cos(X) - 1j * (G / 2.0) * sx
    m12 = phi * sx
    pl, pt = np.cos(P - psi_by), np.sin(P - psi_by)
    al, at = np.cos(A - psi_rub), np.sin(A - psi_rub)
    ol = m11 * pl + m12 * pt
    ot = -m12 * pl + np.conj(m11) * pt
    return np.abs(al * ol + at * ot) ** 2


def transmission_stepwise(lam_um, dn, d_um, psi_by, psi_rub, P, A, n=3000):
    """Brute-force product of n thin uniform layers (for checking only)."""
    out = []
    for lam, dni in zip(np.atleast_1d(lam_um), np.atleast_1d(dn)):
        g = np.pi * dni * (d_um / n) / lam
        Mtot = np.eye(2, dtype=complex)
        for i in range(n):
            a = psi_by + (psi_rub - psi_by) * (i + 0.5) / n
            c, s = np.cos(a), np.sin(a)
            R = np.array([[c, -s], [s, c]])
            Mtot = R @ np.diag([np.exp(-1j * g), np.exp(1j * g)]) @ R.T @ Mtot
        o = Mtot @ np.array([np.cos(P), np.sin(P)])
        out.append(abs(np.cos(A) * o[0] + np.sin(A) * o[1]) ** 2)
    return np.array(out)


# ------------------------------------------------------------------ anchoring
def wrap_twist(a):
    """Wrap an axis angle difference (rad) into (−π/2, π/2]."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def lag(S, W, K22, d_um):
    """Lag Δ ≥ 0 (rad) of the BY director behind its easy axis.

    Smallest root of K22(|S| − Δ)/d = (W/2) sin 2Δ (the branch that is
    continuous with strong anchoring). Returns |S| if W → 0.
    """
    s = abs(S)
    if s < 1e-12:
        return 0.0
    k = K22 / (d_um * 1e-6)
    f = lambda D: k * (s - D) - 0.5 * W * np.sin(2 * D)
    grid = np.linspace(0.0, s, 200)
    vals = f(grid)
    idx = np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if len(idx) == 0:
        return s if vals[-1] >= 0 else 0.0
    i = idx[0]
    return brentq(f, grid[i], grid[i + 1], xtol=1e-14)


def lag_symmetric(S, W, K22, d_um):
    """Lag Δ ≥ 0 (rad) per plate for two plates with equal W (uniform cell).

    Easy axes differ by S; the director twist is |S| − 2Δ. Smallest root of
    K22(|S| − 2Δ)/d = (W/2) sin 2Δ (torque balance on each plate).
    """
    s = abs(S)
    if s < 1e-12:
        return 0.0
    k = K22 / (d_um * 1e-6)
    f = lambda D: k * (s - 2 * D) - 0.5 * W * np.sin(2 * D)
    grid = np.linspace(0.0, s / 2, 200)
    vals = f(grid)
    idx = np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if len(idx) == 0:
        return s / 2 if vals[-1] >= 0 else 0.0
    i = idx[0]
    return brentq(f, grid[i], grid[i + 1], xtol=1e-14)


def W_from_twist(phi_abs, delta, K22, d_um):
    """W = 2 K22 |Φ| / (d sin 2Δ) (J/m²; angles in rad)."""
    return 2.0 * K22 * phi_abs / (d_um * 1e-6 * np.sin(2 * delta))


# ------------------------------------------------------------------ data
@dataclass
class Spectrum:
    """One normalized spectrum: region pattern angle θ, polarizer, analyzer."""
    theta: float          # BY easy axis relative to rubbing, deg (as patterned)
    P: float              # deg, lab
    A: float              # deg, lab
    lam_nm: np.ndarray
    T: np.ndarray
    label: str = ""
    group: str = ""       # measurement folder (several folders can be fitted together)


def region_keys(spectra):
    """Regions as sorted (group, θ) keys: one region = one patterned area of one folder."""
    return sorted({(sp.group, sp.theta) for sp in spectra})


def region_name(key, multi=True):
    g, t = key
    return f"{g}: θ = {t:+.1f}°" if (g and multi) else f"θ = {t:+.1f}°"


@dataclass
class Row:
    """One measured file as listed in the GUI table / manifest."""
    path: str
    theta: float
    P: float
    A: float


ANGLE_RE = {"P": re.compile(r"(?:^|[^A-Za-z])P[_=-]?(-?\d+(?:[.p]\d+)?)", re.I),
            "A": re.compile(r"(?:^|[^A-Za-z])A[_=-]?(-?\d+(?:[.p]\d+)?)", re.I)}


def angles_from_name(path):
    """Guess (P, A) from a file name like 'cell_P30_A120.csv' (or None)."""
    name = os.path.splitext(os.path.basename(path))[0]
    out = []
    for key in ("P", "A"):
        m = ANGLE_RE[key].search(name)
        out.append(float(m.group(1).replace("p", ".")) if m else None)
    return tuple(out)


def read_manifest(path):
    """CSV with header file,theta,P,A (paths relative to the manifest)."""
    rows = []
    base = os.path.dirname(os.path.abspath(path))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            p = r["file"].strip()
            if not os.path.isabs(p):
                p = os.path.join(base, p)
            rows.append(Row(p, float(r["theta"]), float(r["P"]), float(r["A"])))
    return rows


def write_manifest(path, rows):
    base = os.path.dirname(os.path.abspath(path))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "theta", "P", "A"])
        for r in rows:
            w.writerow([os.path.relpath(r.path, base), r.theta, r.P, r.A])


def _load(path, lam_col, int_col):
    return base_model.spectrum_from_table(base_model.load_table(path),
                                          lam_col, int_col)


def build_spectra(rows, mode, lam_col=0, int_col=1, ref_path=None,
                  dark_path=None, min_ref_fraction=0.05):
    """Normalize the raw files.

    mode: "pair"  T = S/(S + S'), S' = same region and P, analyzer ±90°
                  (T(P,A) + T(P,A+90°) = 1 for any lossless cell); a file
                  without such a partner (e.g. analyzer at 45°) is normalized
                  by the sum of a ±90° pair at the same region and P;
          "lamp"  T = (S − D)/(R − D), R = parallel polarizers, no cell;
          "T"     files already contain T.
    Returns (list of Spectrum, list of warnings).
    """
    warn = []
    dark = _load(dark_path, lam_col, int_col) if dark_path else None
    ref = _load(ref_path, lam_col, int_col) if (mode == "lamp" and ref_path) else None
    if mode == "lamp" and ref is None:
        raise ValueError("Lamp mode needs a reference spectrum.")
    raw = [_load(r.path, lam_col, int_col) for r in rows]
    out = []
    for i, (r, (lam, I)) in enumerate(zip(rows, raw)):
        S = I.astype(float)
        D = np.interp(lam, *dark) if dark is not None else 0.0
        if mode == "T":
            T = S
        elif mode == "lamp":
            R = np.interp(lam, *ref, left=np.nan, right=np.nan) - D
            S = S - D
            T = np.full_like(S, np.nan)
            ok = np.isfinite(R) & (R > min_ref_fraction * np.nanmax(R))
            T[ok] = S[ok] / R[ok]
        else:
            partner = [j for j, q in enumerate(rows) if j != i
                       and abs(q.theta - r.theta) < 1e-6
                       and abs(((q.P - r.P) + 90) % 180 - 90) < 0.5
                       and abs(((q.A - r.A) % 180) - 90) < 0.5]
            S = S - D
            if partner:
                lam2, I2 = raw[partner[0]]
                tot = S + (np.interp(lam, lam2, I2, left=np.nan, right=np.nan) - D)
            else:
                # 45° spectrum: normalize by a crossed/parallel pair at the same θ, P
                same = [j for j, q in enumerate(rows) if j != i
                        and abs(q.theta - r.theta) < 1e-6
                        and abs(((q.P - r.P) + 90) % 180 - 90) < 0.5]
                pair = next(((j, k) for j in same for k in same if j < k
                             and abs(((rows[j].A - rows[k].A) % 180) - 90) < 0.5), None)
                if pair is None:
                    warn.append(f"{os.path.basename(r.path)}: no partner with "
                                f"A ± 90° at the same P and θ; skipped.")
                    continue
                tot = sum(np.interp(lam, raw[j][0], raw[j][1], left=np.nan, right=np.nan) - D
                          for j in pair)
            T = np.full_like(S, np.nan)
            ok = np.isfinite(tot) & (tot > min_ref_fraction * np.nanmax(tot))
            T[ok] = S[ok] / tot[ok]
        out.append(Spectrum(r.theta, r.P, r.A, lam, T,
                            os.path.basename(r.path)))
    return out, warn


def old_slm_convention(meta):
    """True for a measured patterned folder written before the pol_angle fix.

    Until 25. 11. 2026 twist_acquire.pol_angle added +90° on top of the +90°
    the SLM program adds itself, so the actual easy axes are θ ∓ 90°. Such
    folders have no ``slm_value`` field. Uniform cells (no pattern) and
    simulated folders are not affected.
    """
    return (meta.get("cell", "patterned") == "patterned" and not meta.get("simulated")
            and "slm_value" not in meta)


def slm_corrected_theta(theta):
    """Actual easy axis of a region written with the old convention, in (−90°, 90°].

    +80 → −10, −80 → +10 (θ − 90° mod 180°).
    """
    v = (theta % 180.0) - 90.0
    return 90.0 if v == -90.0 else v


def load_measurement(folder, min_ref_fraction=0.05, dark_choice="mean", slm_correction=False,
                     group=""):
    """Spectra from a twist_acquire measurement folder (measurement.json).

    Each spectrum: S = (I − D(t))/t, with I offset-corrected counts, D(t) the
    mean of the start and end dark at the same exposure t (if only one exposure
    is missing, the nearest dark is scaled ∝ t). Pairs crossed/parallel at the
    same θ and ρ give T = S⊥/(S⊥ + S∥), returned at the crossed P, A. A 45°
    spectrum (pol "diag", folders with ``analyzer_45``) at the same θ and ρ
    gives a second spectrum T45 = S45/(S⊥ + S∥) at its own P, A.
    dark_choice: "mean" (start and end averaged), "start" or "end" (only that
    one; falls back to all darks, with a warning, if it is missing).
    slm_correction: for folders with the old SLM convention (see
    old_slm_convention), replace θ by the actual easy axis θ ∓ 90°.
    group: label of the folder put on every spectrum (to fit several folders
    together; "" for a single folder).
    Returns (list of Spectrum, warnings, metadata dict).
    """
    with open(os.path.join(folder, "measurement.json")) as f:
        meta = json.load(f)
    warn = []
    fix = slm_correction and old_slm_convention(meta)
    if old_slm_convention(meta):
        warn.append("Pattern written with the old twist_acquire convention (before 25. 11. 2026): "
                    "actual easy axes are θ ∓ 90° (+80 → −10, −80 → +10). "
                    + ("Corrected θ used." if fix else "θ NOT corrected (as written)."))

    def read(fn):
        lam, I = _load(os.path.join(folder, fn), 0, 1)
        return lam, I

    if dark_choice not in ("mean", "start", "end"):
        raise ValueError(f"Unknown dark choice {dark_choice!r}.")
    all_darks = meta.get("darks", [])
    use = all_darks if dark_choice == "mean" else \
        [d for d in all_darks if d["when"] == dark_choice]
    if dark_choice != "mean":
        if use:
            warn.append(f"Using only the {dark_choice} dark spectra.")
        elif all_darks:
            warn.append(f"No {dark_choice} dark spectra; used all darks.")
            use = all_darks
    darks = {}
    for d in use:
        darks.setdefault(float(d["exposure_ms"]), []).append(read(d["file"]))
    whens = {d["when"] for d in all_darks}
    if not darks:
        warn.append("No dark spectra: only the shielded-pixel offset is subtracted.")
    elif whens != {"start", "end"}:
        warn.append(f"Dark spectra only at {', '.join(sorted(whens))}.")

    def dark(lam, t):
        if not darks:
            return 0.0
        if t in darks:
            return np.mean([np.interp(lam, *x) for x in darks[t]], axis=0)
        tn = min(darks, key=lambda x: abs(np.log(x / t)))
        warn.append(f"No dark at {t:g} ms; used {tn:g} ms scaled.")
        return np.mean([np.interp(lam, *x) for x in darks[tn]], axis=0) * t / tn

    S = {}
    for e in meta["spectra"]:
        lam, I = read(e["file"])
        t = float(e["exposure_ms"])
        S[(e["theta"], e["rho"], e["pol"])] = (lam, (I - dark(lam, t)) / t, e)
        if e.get("max_raw", 0) >= meta.get("saturation_raw", np.inf):
            warn.append(f"{e['file']} is saturated.")
    out = []
    for (th, rho, pol), (lam, Sx, e) in sorted(S.items()):
        if pol != "crossed":
            continue
        if (th, rho, "parallel") not in S:
            warn.append(f"{e['file']}: no parallel partner; skipped.")
            continue
        lam2, Sp, _ = S[(th, rho, "parallel")]
        Sp = np.interp(lam, lam2, Sp, left=np.nan, right=np.nan)
        tot = Sx + Sp
        T = np.full_like(Sx, np.nan)
        ok = np.isfinite(tot) & (tot > min_ref_fraction * np.nanmax(tot))
        T[ok] = Sx[ok] / tot[ok]
        out.append(Spectrum(slm_corrected_theta(float(th)) if fix else float(th),
                            float(e["P"]), float(e["A"]), lam, T, e["file"]))
        if (th, rho, "diag") in S:
            lam3, Sd, e3 = S[(th, rho, "diag")]
            Sd = np.interp(lam, lam3, Sd, left=np.nan, right=np.nan)
            T45 = np.full_like(Sx, np.nan)
            T45[ok] = Sd[ok] / tot[ok]
            out.append(Spectrum(slm_corrected_theta(float(th)) if fix else float(th),
                                float(e3["P"]), float(e3["A"]), lam, T45, e3["file"]))
    n_diag = sum(1 for k in S if k[2] == "diag")
    used = sum(1 for sp in out if "_diag" in sp.label)
    if n_diag > used:
        warn.append(f"{n_diag - used} 45° spectra without a crossed + parallel pair; skipped.")
    for sp in out:
        sp.group = group
    return out, warn, meta


# ------------------------------------------------------------------ fitting
@dataclass
class FitSettings:
    dn_func: callable                 # Δn(λ_µm)
    K22: float = 6.2e-12              # N
    lam_range: tuple = (450.0, 700.0) # nm
    d_range: tuple = (5.0, 40.0)      # µm, scan range
    free_ab: bool = True              # per-spectrum amplitude a and offset b
    share_d: bool = True              # used only if d_mode is None
    fit_delta: bool = True            # False: δ fixed at delta_fixed
    delta_fixed: float = 0.0          # deg
    psi_rub_guess: float = None       # deg; None = scan 0–180°
    max_points: int = 300             # λ points per spectrum used in the fit
    cell: str = "patterned"           # "patterned" (BY regions, rubbed plate strong)
                                      # or "uniform" (two equal plates, θ = assembly angle)
    assembly_err: float = 0.5         # deg, uncertainty of θ for uniform cells
    d_mode: str = None                # "all", "group" (per folder) or "region";
                                      # None → "all" if share_d else "region"
    share_delta: bool = True          # one δ for all folders (same patterned plate)
    theta_err: float = 0.0            # deg, σ of the written pattern angle per region
    theta_err_label: str = ""         # e.g. "live-corrected SLM, conservative"
    exclude: tuple = ()               # (group, θ) regions left out of the fit
    profile: bool = True              # profile over log W for the W interval

    def dmode(self):
        return self.d_mode or ("all" if self.share_d else "region")


@dataclass
class Prepared:
    lam: list
    dn: list
    T: list
    spectra: list


def is_excluded(key, exclude):
    g, t = key
    return any(g == e[0] and abs(t - float(e[1])) < 1e-6 for e in exclude)


def prepare(spectra, s: FitSettings):
    lams, dns, Ts, keep = [], [], [], []
    for sp in spectra:
        if is_excluded((sp.group, sp.theta), s.exclude):
            continue
        m = (np.isfinite(sp.T) & (sp.lam_nm >= s.lam_range[0])
             & (sp.lam_nm <= s.lam_range[1]))
        lam = sp.lam_nm[m] / 1000.0
        T = sp.T[m]
        if lam.size < 10:
            continue
        if lam.size > s.max_points:
            idx = np.linspace(0, lam.size - 1, s.max_points).round().astype(int)
            lam, T = lam[idx], T[idx]
        lams.append(lam)
        dns.append(s.dn_func(lam))
        Ts.append(T)
        keep.append(sp)
    if not keep:
        raise ValueError("No data in the λ range.")
    return Prepared(lams, dns, Ts, keep)


def _ab(m, y, free):
    """Best a, b for y ≈ a m + b (rows = last axis)."""
    if not free:
        return 1.0, 0.0
    n = m.shape[-1]
    sm, sy = m.sum(-1), y.sum(-1)
    smm, smy = (m * m).sum(-1), (m * y).sum(-1)
    det = n * smm - sm ** 2
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    a = (n * smy - sm * sy) / det
    b = (sy - a * sm) / n
    return a, b


def _residuals_angles(pp, idx, d, psi_by, psi_rub, free_ab):
    """Residual vector and per-spectrum (a, b) for given director angles.

    idx: indices into pp of the spectra; psi_by may differ per spectrum.
    """
    res, ab = [], []
    for k, i in enumerate(idx):
        sp = pp.spectra[i]
        m = transmission(pp.lam[i], pp.dn[i], d[k], psi_by[k], psi_rub,
                         sp.P * DEG, sp.A * DEG)
        a, b = _ab(m, pp.T[i], free_ab)
        res.append(a * m + b - pp.T[i])
        ab.append((float(a), float(b)))
    return np.concatenate(res), ab


def _d_step(pp, lo):
    lam_min = min(l.min() for l in pp.lam)
    dn_max = max(np.max(np.abs(x)) for x in pp.dn)
    return 0.02 * lam_min / (np.pi * dn_max)


def _scan_region(pp, idx, theta, s: FitSettings):
    """Grid over (ψ_rub, Φ, d) for one region; returns sorted candidates."""
    d_grid = np.arange(s.d_range[0], s.d_range[1], _d_step(pp, s.d_range[0]))
    if s.psi_rub_guess is None:
        psi_grid = np.arange(0.0, 90.0, 7.5)   # ψ_rub ≡ ψ_rub + 90°
    else:
        psi_grid = s.psi_rub_guess + np.arange(-10.0, 10.1, 5.0)
    t = abs(theta)
    sgn = -1.0 if theta >= 0 else 1.0       # Φ ≈ −θ
    both = s.cell == "uniform" or free_sense(theta)
    phi_grid = sorted({sgn * t * f for f in (1.0, 0.9, 0.75, 0.5)}
                      | ({-4.0, 0.0, 4.0} if t < 10 else set()))
    if both:   # twist sense not set by the pattern: try both
        phi_grid = sorted(set(phi_grid) | {-x for x in phi_grid})
    phi_max = 179.0 if both else 89.9
    cands = []
    for psi in psi_grid:
        for phi in phi_grid:
            if abs(phi) >= phi_max:
                continue
            tot = np.zeros(d_grid.size)
            for i in idx:
                sp = pp.spectra[i]
                m = transmission(pp.lam[i][None, :], pp.dn[i][None, :],
                                 d_grid[:, None], (psi - phi) * DEG,
                                 psi * DEG, sp.P * DEG, sp.A * DEG)
                a, b = _ab(m, pp.T[i][None, :], s.free_ab)
                a, b = np.atleast_1d(a), np.atleast_1d(b)
                r = a[:, None] * m + b[:, None] - pp.T[i][None, :]
                tot += (r ** 2).sum(-1)
            j = int(np.argmin(tot))
            cands.append((tot[j], d_grid[j], psi, phi))
    cands.sort(key=lambda c: c[0])
    return cands




@dataclass
class RegionFit:
    theta: float
    n_spectra: int
    d: float
    d_err: float
    psi_rub: float
    psi_rub_err: float
    phi: float            # Φ = ψ_rub − ψ_BY, deg
    phi_err: float
    rms: float
    group: str = ""

    @property
    def key(self):
        return (self.group, self.theta)


def _cov(r):
    J = r.jac
    dof = max(r.fun.size - J.shape[1], 1)
    s2 = np.sum(r.fun ** 2) / dof
    try:
        return np.linalg.pinv(J.T @ J) * s2
    except np.linalg.LinAlgError:
        return np.full((J.shape[1],) * 2, np.nan)


def fit_region(pp, idx, theta, s: FitSettings, n_starts=6, group=""):
    """Free fit of one region: d, ψ_rub, Φ (no anchoring model)."""
    cands = _scan_region(pp, idx, theta, s)

    def res(p):
        d, psi, phi = p
        return _residuals_angles(pp, idx, [d] * len(idx),
                                 [(psi - phi) * DEG] * len(idx),
                                 psi * DEG, s.free_ab)[0]

    phi_max = 179.0 if (s.cell == "uniform" or free_sense(theta)) else 89.9
    best = None
    for c in cands[:n_starts]:
        x0 = [c[1], c[2], c[3]]
        r = least_squares(res, x0, bounds=([s.d_range[0], -360, -phi_max],
                                           [s.d_range[1], 360, phi_max]),
                          x_scale=[0.1, 1.0, 1.0])
        if best is None or r.cost < best.cost:
            best = r
    C = _cov(best)
    e = np.sqrt(np.abs(np.diag(C)))
    d, psi, phi = best.x
    return RegionFit(theta, len(idx), d, e[0], psi % 90.0, e[1], phi, e[2],
                     float(np.sqrt(np.mean(best.fun ** 2))), group)


NAN = float("nan")


@dataclass
class JointFit:
    thetas: list          # per region (θ as patterned)
    d: list               # per region (equal where shared)
    d_err: list
    psi_rub: float        # first folder (all regions if one folder)
    psi_rub_err: float
    delta: float          # δ, deg (first δ; all regions if shared)
    delta_err: float      # total (stat ⊕ pattern angle)
    W: float              # J/m²
    logW_err: float       # total, linearized
    b_um: float           # K22/W
    K22: float
    phi: list             # predicted Φ_k, deg
    lag: list             # Δ_k, deg
    rms: float            # of the spectra only (no prior terms)
    ab: list              # (a, b) per spectrum of pp
    at_bound: bool
    fit_delta: bool
    senses: list = None   # per region: None (short way) or ±1 = sign of S used
    alternatives: list = field(default_factory=list)  # other twist-sense fits (dicts)
    groups: list = None           # folder of each region
    psi_rub_r: list = None        # ψ_rub (deg, not wrapped) used for each region
    psi_rub_err_r: list = None
    delta_r: list = None          # δ used for each region
    delta_err_r: list = None      # total
    delta_err_stat_r: list = None
    delta_fitted_r: list = None
    theta_fit: list = None        # θ_k + ε_k (fitted pattern angle; = θ_k if σ_θ = 0)
    eps_err: list = None
    theta_err: float = 0.0
    logW_err_stat: float = NAN
    W_1s: tuple = (NAN, NAN)      # profile interval, Δχ² = 1 (nan: no limit within the fit bounds)
    W_2s: tuple = (NAN, NAN)      # Δχ² = 4
    d_mode: str = "all"

    @property
    def keys(self):
        return list(zip(self.groups or [""] * len(self.thetas), self.thetas))


def _region_angles(theta, delta, W, K22, d, psi_rub, sense=None):
    """Director angle at the BY plate, Φ and lag for region θ (deg).

    sense: None → short way (S wrapped into (−90°, 90°]); ±1 → the BY easy
    axis is taken on that side of the rubbing, S → S ± 180° if needed (used
    for |θ| near 90°, where the twist sense is not set by the pattern).
    """
    S = wrap_twist((theta + delta) * DEG)
    if sense is not None and S != 0 and np.sign(S) != sense:
        S = S + sense * np.pi
    D = lag(S, W, K22, d)
    phi_abs = abs(S) - D
    psi_by = psi_rub * DEG + np.sign(S) * phi_abs      # director at BY plate
    return psi_by, -np.sign(S) * phi_abs, D            # Φ = ψ_rub − ψ_BY


def _psi_mean90(fits):
    """Weighted circular mean (period 90°) of the free-fit ψ_rub, weights 1/σ²."""
    ang = np.array([f.psi_rub for f in fits]) * 4 * DEG
    w = 1.0 / np.maximum([f.psi_rub_err for f in fits], 0.01) ** 2
    return (np.degrees(np.arctan2((w * np.sin(ang)).sum(),
                                  (w * np.cos(ang)).sum())) / 4) % 90


def fit_joint(pp, s: FitSettings, region_fits):
    """Fit d, ψ_rub, δ, log10 W to all spectra with the anchoring model.

    Regions are (folder, θ). W is shared by all regions. ψ_rub is fitted per
    folder (every measurement is a separate mounting). δ is shared by all
    folders (s.share_delta, same plate) or fitted per folder (only for folders
    with ≥ 2 regions; else fixed at s.delta_fixed). d: s.dmode().

    Pattern angle uncertainty (s.theta_err = σ_θ > 0): the written angle of
    region k is θ_k + ε_k with a Gaussian prior ε_k ~ N(0, σ_θ²), added as
    prior residuals ε_k/σ_θ·σ_r (σ_r = residual rms of the fit without ε).
    The covariance and the W profile then include the pattern error.
    """
    keys = region_keys(pp.spectra)
    thetas = [k[1] for k in keys]
    rgroups = [k[0] for k in keys]
    groups = sorted(set(rgroups))
    gi = [groups.index(g) for g in rgroups]
    nreg, ng = len(keys), len(groups)
    idx_of = [[i for i, sp in enumerate(pp.spectra) if (sp.group, sp.theta) == k]
              for k in keys]
    dmode = s.dmode()
    d_index = [0] * nreg if dmode == "all" else (gi if dmode == "group" else list(range(nreg)))
    nd = max(d_index) + 1
    if s.share_delta or ng == 1:
        slots = [0] * nreg if (s.fit_delta and nreg >= 2) else [None] * nreg
        nds = 1 if slots[0] is not None else 0
    else:
        fg = [g for g in groups if s.fit_delta and rgroups.count(g) >= 2]
        slots = [fg.index(g) if g in fg else None for g in rgroups]
        nds = len(fg)
    fit_delta = nds > 0
    npar0 = nd + ng + nds + 1
    iW = npar0 - 1
    use_eps = s.theta_err > 0

    def unpack(p):
        p = np.asarray(p, float)
        eps = p[npar0:] if p.size > npar0 else np.zeros(nreg)
        return p[:nd], p[nd:nd + ng], p[nd + ng:nd + ng + nds], p[iW], eps

    def region_par(p, k):
        ds, psis, deltas, logW, eps = unpack(p)
        delta = deltas[slots[k]] if slots[k] is not None else s.delta_fixed
        return ds[d_index[k]], psis[gi[k]], delta, logW, thetas[k] + eps[k]

    free = [k for k, t in enumerate(thetas) if free_sense(t)]
    sense_sets = []
    for c in range(2 ** len(free)):
        sv = [None] * nreg
        for j, k in enumerate(free):
            sv[k] = 1.0 if (c >> j) & 1 else -1.0
        sense_sets.append(sv)

    def res(p, senses, sig=1.0, return_ab=False):
        out, ab = [], [None] * len(pp.spectra)
        for k in range(nreg):
            d, psi, delta, logW, th = region_par(p, k)
            psi_by, _, _ = _region_angles(th, delta, 10 ** logW, s.K22, d, psi, senses[k])
            r, abk = _residuals_angles(pp, idx_of[k], [d] * len(idx_of[k]),
                                       [psi_by] * len(idx_of[k]), psi * DEG, s.free_ab)
            out.append(r)
            for i, a in zip(idx_of[k], abk):
                ab[i] = a
        if len(p) > npar0:
            out.append(np.asarray(p[npar0:]) / s.theta_err * sig)
        r = np.concatenate(out)
        return (r, ab) if return_ab else r

    rf = {f.key: f for f in region_fits}
    d0 = [float(np.mean([rf[keys[k]].d for k in range(nreg) if d_index[k] == j]))
          for j in range(nd)]
    pl = []
    for g in groups:
        fs = [rf[k] for k in keys if k[0] == g]
        m = _psi_mean90(fs)
        pl.append([m] + [m + ((f.psi_rub - m + 45) % 90 - 45) for f in fs])
    nst = max(len(x) for x in pl)
    psi_starts = [[pl[g][min(j, len(pl[g]) - 1)] for g in range(ng)] for j in range(nst)]
    psi0 = [x[0] for x in pl]

    lo = [s.d_range[0]] * nd + [p - 60 for p in psi0] + [-20.0] * nds + [-9.0]
    hi = [s.d_range[1]] * nd + [p + 60 for p in psi0] + [20.0] * nds + [-1.0]
    xs = [0.1] * nd + [1.0] * ng + [1.0] * nds + [0.3]
    starts = [(ps, w0, dl0) for ps in psi_starts
              for w0 in (-7.0, -6.0, -5.0, -4.0, -3.0)
              for dl0 in ((-2.0, 0.0, 2.0) if fit_delta else (None,))]
    best_of = []                   # (least_squares result, senses) per sense set
    for senses in sense_sets:      # both twist senses for |θ| near 90°
        best = None
        for ps, logW0, dl0 in starts:
            x0 = list(d0) + list(ps) + [dl0] * nds + [logW0]
            r = least_squares(lambda p: res(p, senses), x0, bounds=(lo, hi), x_scale=xs)
            if best is None or r.cost < best.cost:
                best = r
        best_of.append((best, senses))

    def region_results(p, senses):
        phis, lags = [], []
        for k in range(nreg):
            d, psi, delta, logW, th = region_par(p, k)
            _, phi, D = _region_angles(th, delta, 10 ** logW, s.K22, d, psi, senses[k])
            phis.append(float(np.degrees(phi))); lags.append(float(np.degrees(D)))
        return phis, lags

    def summary(r, senses):
        _, psis, deltas, logW, _ = unpack(r.x)
        phis, lags = region_results(r.x, senses)
        short = all(abs(p) + D <= 90.0 + 1e-9 for p, D in zip(phis, lags))
        return dict(senses=list(senses), rms=float(np.sqrt(np.mean(r.fun ** 2))),
                    W=10 ** logW, delta=float(deltas[0]) if nds else s.delta_fixed,
                    psi_rub=float(psis[0] % 90), phi=phis, lag=lags,
                    short_way=short, cost=r.cost)

    # The twist sense of a region near 90° is often not set by the spectra:
    # mirrored director fields (Φ → −Φ, ψ_rub shifted) give the same cost. Of
    # the sense sets that fit equally well (cost within 0.1 %), prefer the one
    # where every region twists the short way (ground state); keep the others
    # as alternatives for the report.
    sums = [summary(r, sv) for r, sv in best_of]
    cmin = min(x["cost"] for x in sums)
    tied = [i for i, x in enumerate(sums) if x["cost"] <= cmin * (1 + 1e-3) + 1e-15]
    pick = next((i for i in tied if sums[i]["short_way"]),
                min(tied, key=lambda i: sums[i]["cost"]))
    best, senses = best_of[pick]
    alternatives = [dict(x, tied=i in tied) for i, x in enumerate(sums) if i != pick]

    n_data = best.fun.size
    s2 = float(np.sum(best.fun ** 2) / max(n_data - npar0, 1))
    sig = np.sqrt(s2)
    C_stat = _cov(best)
    LO, HI, XS = list(lo), list(hi), list(xs)
    final = best
    C = C_stat
    if use_eps:
        b_eps = max(10 * s.theta_err, 2.0)
        LO += [-b_eps] * nreg; HI += [b_eps] * nreg; XS += [1.0] * nreg
        f2 = lambda p: res(p, senses, sig)
        cands = [list(best.x) + [0.0] * nreg]
        cands += [list(best.x[:iW]) + [w0] + [0.0] * nreg for w0 in (-6.0, -5.0, -4.0)
                  if abs(w0 - best.x[iW]) > 0.3]
        final = min((least_squares(f2, x0, bounds=(LO, HI), x_scale=XS) for x0 in cands),
                    key=lambda r: r.cost)
        J = final.jac
        try:
            C = np.linalg.pinv(J.T @ J) * s2
        except np.linalg.LinAlgError:
            C = np.full((J.shape[1],) * 2, np.nan)

    # ---- profile over log W (other parameters, incl. ε, re-minimized)
    c0 = final.cost
    cache = {}

    def dchi(logW):
        if logW not in cache:
            q0 = np.clip(np.delete(final.x, iW), np.delete(LO, iW) + 1e-9,
                         np.delete(HI, iW) - 1e-9)
            fr = lambda q: res(np.insert(q, iW, logW), senses, sig)
            r = least_squares(fr, q0, bounds=(np.delete(LO, iW), np.delete(HI, iW)),
                              x_scale=np.delete(XS, iW))
            cache[logW] = 2.0 * (r.cost - c0) / s2
        return cache[logW]

    def limit(level, direction):
        x0 = final.x[iW]
        b = LO[iW] if direction < 0 else HI[iW]
        if abs(b - x0) < 0.02 or dchi(b) < level:
            return NAN
        a_, b_ = x0, b
        for _ in range(9):
            m = 0.5 * (a_ + b_)
            if dchi(m) < level:
                a_ = m
            else:
                b_ = m
        return 10 ** (0.5 * (a_ + b_))

    W_1s, W_2s = (NAN, NAN), (NAN, NAN)
    if s.profile:
        W_1s = (limit(1.0, -1), limit(1.0, +1))
        W_2s = (limit(4.0, -1), limit(4.0, +1))

    e = np.sqrt(np.abs(np.diag(C)))
    es = np.sqrt(np.abs(np.diag(C_stat)))
    ds, psis, deltas, logW, eps = unpack(final.x)
    W = 10 ** logW
    phis, lags = region_results(final.x, senses)
    _, ab = res(final.x, senses, sig, return_ab=True)
    at_bound = logW > hi[iW] - 0.05 or logW < lo[iW] + 0.05
    d_r = [float(ds[d_index[k]]) for k in range(nreg)]
    de_r = [float(e[d_index[k]]) for k in range(nreg)]
    psi_r = [float(psis[gi[k]]) for k in range(nreg)]
    psie_r = [float(e[nd + gi[k]]) for k in range(nreg)]
    dl_r = [float(deltas[slots[k]]) if slots[k] is not None else s.delta_fixed
            for k in range(nreg)]
    dle_r = [float(e[nd + ng + slots[k]]) if slots[k] is not None else 0.0 for k in range(nreg)]
    dls_r = [float(es[nd + ng + slots[k]]) if slots[k] is not None else 0.0 for k in range(nreg)]
    eps_err = [float(x) for x in e[npar0:]] if use_eps else [0.0] * nreg
    rms = float(np.sqrt(np.mean(final.fun[:n_data] ** 2)))
    return JointFit(list(thetas), d_r, de_r, psi_r[0] % 90, psie_r[0], dl_r[0], dle_r[0],
                    W, float(e[iW]), s.K22 / W * 1e6, s.K22, phis, lags, rms, ab,
                    bool(at_bound), fit_delta, list(senses), alternatives,
                    groups=list(rgroups), psi_rub_r=psi_r, psi_rub_err_r=psie_r,
                    delta_r=dl_r, delta_err_r=dle_r, delta_err_stat_r=dls_r,
                    delta_fitted_r=[sl is not None for sl in slots],
                    theta_fit=[float(t + x) for t, x in zip(thetas, eps)], eps_err=eps_err,
                    theta_err=s.theta_err, logW_err_stat=float(es[iW]),
                    W_1s=W_1s, W_2s=W_2s, d_mode=dmode)


def model_curves(pp, s: FitSettings, jf: JointFit, lam_nm_list):
    """Fitted T on the full λ grid of each spectrum (for plotting/saving)."""
    keys = jf.keys
    out = []
    for i, sp in enumerate(pp.spectra):
        k = keys.index((sp.group, sp.theta))
        sense = jf.senses[k] if jf.senses else None
        psi_by, _, _ = _region_angles(jf.theta_fit[k], jf.delta_r[k], jf.W, s.K22,
                                      jf.d[k], jf.psi_rub_r[k], sense)
        lam_um = lam_nm_list[i] / 1000.0
        m = transmission(lam_um, s.dn_func(lam_um), jf.d[k], psi_by,
                         jf.psi_rub_r[k] * DEG, sp.P * DEG, sp.A * DEG)
        a, b = jf.ab[i]
        out.append(a * m + b)
    return out


def pair_estimate(region_fits, K22, theta_err=0.0):
    """Analytic cross-check from ±θ pairs of free region fits (within one folder).

    |Φ±| = θ ± δ − Δ±  →  Δ ≈ θ − (|Φ+| + |Φ−|)/2,  δ ≈ (|Φ+| − |Φ−|)/2.
    σ_Δ = ½ √(σ_Φ+² + σ_Φ−² + 2σ_θ²) (σ_θ: written pattern angle, per region).
    W_lo2: 2σ lower bound (from Δ + 2σ_Δ); W_max: largest W this pair can
    resolve (Δ = 2σ_Δ). Skipped for |θ| near 90° (twist sense not set by the
    pattern; ±90° is the same easy axis).
    """
    out = []
    by = {(f.group, round(f.theta, 6)): f for f in region_fits}
    for g, t in sorted({(f.group, round(f.theta, 6)) for f in region_fits
                        if f.theta > 0 and not free_sense(f.theta)}):
        if (g, -t) not in by:
            continue
        fp, fm = by[(g, t)], by[(g, -t)]
        pa, ma = abs(fp.phi), abs(fm.phi)
        D = t - (pa + ma) / 2
        dlt = (pa - ma) / 2
        d = (fp.d + fm.d) / 2
        phi_m = (pa + ma) / 2
        D_err = 0.5 * float(np.sqrt(fp.phi_err ** 2 + fm.phi_err ** 2 + 2 * theta_err ** 2))
        W = W_from_twist(phi_m * DEG, D * DEG, K22, d) if D > 0 else np.inf
        W_lo2 = W_from_twist(phi_m * DEG, (max(D, 0.0) + 2 * D_err) * DEG, K22, d)
        W_max = W_from_twist((t - 2 * D_err) * DEG, 2 * D_err * DEG, K22, d)
        out.append(dict(group=g, theta=t, lag=D, lag_err=D_err, delta=dlt, d=d, W=W,
                        W_lo2=W_lo2, W_max=W_max, resolved=bool(D >= 2 * D_err)))
    return out


def symmetric_estimate(f: RegionFit, K22, assembly_err):
    """W of two equal plates from a uniform cell (free region fit f).

    θ = f.theta is the angle between the two easy axes (assembly angle). The
    deficit 2Δ = |θ| − |Φ| is shared by the two plates (Δ each), and
    K22|Φ|/d = (W/2) sin 2Δ  →  W = 2 K22 |Φ| / (d sin 2Δ).
    Uncertainty of 2Δ: σ = hypot(σ_Φ, assembly_err). If 2Δ < σ only a lower
    bound (from 2Δ + σ) is given.
    """
    phi = abs(f.phi)
    deficit = abs(f.theta) - phi
    err = float(np.hypot(f.phi_err, assembly_err))
    W_of = lambda dd: (W_from_twist(phi * DEG, dd / 2 * DEG, K22, f.d)
                       if dd > 0 else np.inf)
    out = dict(theta=f.theta, group=f.group, phi=phi, deficit=deficit, deficit_err=err,
               d=f.d, W=np.nan, W_lo=np.nan, W_hi=np.nan, lower_bound=False)
    if deficit < err:
        out.update(lower_bound=True, W_lo=W_of(max(deficit, 0.0) + err))
    else:
        out.update(W=W_of(deficit), W_lo=W_of(deficit + err), W_hi=W_of(deficit - err))
    return out


def model_curves_free(pp, s: FitSettings, region_fits, lam_nm_list):
    """Free-fit T on the full λ grid of each spectrum (uniform cells)."""
    out = [None] * len(pp.spectra)
    for f in region_fits:
        for i, sp in enumerate(pp.spectra):
            if (sp.group, sp.theta) != f.key:
                continue
            args = (f.d, (f.psi_rub - f.phi) * DEG, f.psi_rub * DEG, sp.P * DEG, sp.A * DEG)
            a, b = _ab(transmission(pp.lam[i], pp.dn[i], *args), pp.T[i], s.free_ab)
            lam_um = lam_nm_list[i] / 1000.0
            out[i] = a * transmission(lam_um, s.dn_func(lam_um), *args) + b
    return out


def _multi(region_fits):
    return len({f.group for f in region_fits}) > 1


def _excluded_lines(s: FitSettings):
    if not s.exclude:
        return []
    return ["Regions left out: " + "; ".join(region_name((g, float(t)), bool(g))
                                             for g, t in s.exclude), ""]


def format_report_uniform(region_fits, sym, s: FitSettings, systematics=None,
                          warnings=(), spectra=()):
    multi = _multi(region_fits)
    L = diag_note(spectra) + _excluded_lines(s) + [
         "=== Uniform cell (two equal plates, no pattern) ===",
         "θ = angle between the two easy axes (assembly angle); Φ = director twist.",
         "The joint fit (one weak BY plate + strong rubbed plate) does not apply and is not run.",
         ""]
    for f, e in zip(region_fits, sym):
        L.append((region_name(f.key) + ", " if multi else "")
                 + f"Free fit ({f.n_spectra} spectra): d = {f.d:.3f} ± {f.d_err:.3f} µm, "
                 f"ψ_rub = {f.psi_rub:.2f} ± {f.psi_rub_err:.2f}°, "
                 f"Φ = {f.phi:+.2f} ± {f.phi_err:.2f}°, rms = {f.rms:.4f}")
        if abs(abs(f.phi) - 90) < 0.5 and not n_diag_spectra(spectra):
            L.append("  (|Φ| ≈ 90°: the twist sense cannot be told from the spectra)")
        L.append(f"Deficit 2Δ = |θ| − |Φ| = {abs(f.theta):.1f} − {abs(f.phi):.2f} = "
                 f"{e['deficit']:+.2f} ± {e['deficit_err']:.2f}°  "
                 f"(σ_Φ ⊕ assembly {s.assembly_err:.2f}°)")
        if e["lower_bound"]:
            L.append(f"W > {e['W_lo']:.3g} J/m² per plate (deficit not resolved; lower bound "
                     f"from 2Δ + σ), K22 = {s.K22 * 1e12:.2f} pN")
        else:
            L.append(f"W = {e['W']:.3g} J/m² per plate  (range {e['W_lo']:.3g} – {e['W_hi']:.3g} "
                     f"for 2Δ ∓ σ), K22 = {s.K22 * 1e12:.2f} pN")
            L.append(f"b = K22/W = {s.K22 / e['W'] * 1e6:.3g} µm")
        if e["deficit"] < -e["deficit_err"]:
            L.append("  ! |Φ| > |θ|: twist larger than the assembly angle. Check θ, or the "
                     "domain twists the long way.")
    L.append("Assumes equal W on both plates, Rapini–Papoular anchoring, uniform twist.")
    if systematics:
        L.append("")
        L.append("=== Δn(λ) dataset spread (refit) ===")
        for name, d, W in systematics:
            L.append(f"{name}: d = {d:.3f} µm, W = {W:.3g} J/m²")
    if warnings:
        L.append("")
        L.extend("! " + w for w in warnings)
    return "\n".join(L)


def n_diag_spectra(spectra):
    """Number of spectra not taken with crossed or parallel polarizers (45° analyzer)."""
    return sum(1 for sp in spectra
               if min(abs(((sp.A - sp.P) % 180.0) - 90.0), abs(((sp.A - sp.P + 90.0) % 180.0) - 90.0)) > 1.0)


def diag_note(spectra):
    n = n_diag_spectra(spectra)
    return ([f"{n} spectra with the analyzer at 45° (T45 = S45/(S⊥ + S∥)): they fix the twist "
             "sense and decorrelate ψ_rub and ψ_BY.", ""] if n else [])


def _fmt_W_interval(jf: JointFit):
    """Text for the profile intervals of W."""
    out = []
    for name, (a, b) in (("1σ", jf.W_1s), ("2σ", jf.W_2s)):
        if np.isfinite(a) and np.isfinite(b):
            out.append(f"{name}: {a:.3g} – {b:.3g}")
        elif np.isfinite(a):
            out.append(f"{name}: > {a:.3g}")
        elif np.isfinite(b):
            out.append(f"{name}: < {b:.3g}")
        else:
            out.append(f"{name}: not limited")
    return "; ".join(out)


def format_report(region_fits, jf: JointFit, pairs, s: FitSettings,
                  systematics=None, warnings=(), spectra=()):
    if s.cell == "uniform":
        return format_report_uniform(region_fits, pairs, s, systematics, warnings, spectra)
    multi = _multi(region_fits)
    L = diag_note(spectra) + _excluded_lines(s)
    if s.theta_err > 0:
        L += [f"Pattern angle σ_θ = {s.theta_err:.2f}° per region"
              + (f" ({s.theta_err_label})" if s.theta_err_label else "")
              + ": included in the joint fit as a prior on each region's written angle.", ""]
    else:
        L += ["Pattern angles taken as exact (σ_θ = 0, fit-limited).", ""]
    L.append("=== Free fit per region (no anchoring model) ===")
    L.append("θ_set = BY easy axis vs rubbing as patterned; Φ = ψ_rub − ψ_BY")
    for f in region_fits:
        L.append(f"{region_name(f.key, multi)}  ({f.n_spectra} spectra): d = {f.d:.3f} ± {f.d_err:.3f} µm, "
                 f"ψ_rub = {f.psi_rub:.2f} ± {f.psi_rub_err:.2f}°, "
                 f"Φ = {f.phi:+.2f} ± {f.phi_err:.2f}°, rms = {f.rms:.4f}"
                 + ("  (|θ| near 90°: sign of Φ not determined)" if free_sense(f.theta) else ""))
    for f in region_fits:
        if abs(f.theta) > 1 and not free_sense(f.theta) and np.sign(f.phi) == np.sign(f.theta):
            L.append(f"  ! {region_name(f.key, multi)}: twist sign opposite to the expected (Φ ≈ −θ). "
                     "Check that P/A angles and θ use the same rotation sense.")
    L.append("")
    L.append("=== Joint fit with anchoring (Rapini–Papoular, rubbed plate strong) ===")
    keys = jf.keys
    groups = sorted(set(jf.groups or [""]))
    if jf.d_mode == "all" or len(set(jf.d)) == 1:
        L.append(f"d       = {jf.d[0]:.3f} ± {jf.d_err[0]:.3f} µm (shared)")
    elif jf.d_mode == "group":
        for g in groups:
            k = [i for i, kk in enumerate(keys) if kk[0] == g][0]
            L.append(f"d({g}) = {jf.d[k]:.3f} ± {jf.d_err[k]:.3f} µm")
    else:
        for k, key in enumerate(keys):
            L.append(f"d({region_name(key, multi)}) = {jf.d[k]:.3f} ± {jf.d_err[k]:.3f} µm")
    for g in groups:
        k = [i for i, kk in enumerate(keys) if kk[0] == g][0]
        L.append(f"ψ_rub{('(' + g + ')') if multi else ''}   = {jf.psi_rub_r[k] % 90:.2f} ± "
                 f"{jf.psi_rub_err_r[k]:.2f}° (lab, mod 90°: spectra cannot tell the director from its normal)")
    shared_delta = len({(round(x, 9), f) for x, f in zip(jf.delta_r, jf.delta_fitted_r)}) == 1
    seen = set()
    for k, key in enumerate(keys):
        tag = "" if (shared_delta or not multi) else f"({key[0]})"
        if tag in seen:
            continue
        seen.add(tag)
        if jf.delta_fitted_r[k]:
            pat = (f", stat {jf.delta_err_stat_r[k]:.2f}°" if jf.theta_err > 0 else "")
            L.append(f"δ{tag}       = {jf.delta_r[k]:+.2f} ± {jf.delta_err_r[k]:.2f}°{pat} "
                     "(pattern rotation vs rubbing" + (", shared by all folders)" if multi and shared_delta else ")"))
        else:
            L.append(f"δ{tag}       = {jf.delta_r[k]:+.2f}° FIXED (one region: W is only as good as this assumption)")
    rel = np.log(10) * jf.logW_err
    L.append(f"W       = {jf.W:.3g} J/m²   with K22 = {jf.K22 * 1e12:.2f} pN")
    L.append(f"  profile (Δχ² = 1 / 4): {_fmt_W_interval(jf)} J/m²")
    if not jf.at_bound:
        L.append(f"  linearized: +{(np.exp(rel) - 1) * 100:.0f} / −{(1 - np.exp(-rel)) * 100:.0f} %"
                 + (f" (stat only: ×/÷ {np.exp(np.log(10) * jf.logW_err_stat):.2f})" if jf.theta_err > 0 else ""))
    L.append(f"b=K22/W = {jf.b_um:.3g} µm  (independent of K22)")
    senses = jf.senses or [None] * len(jf.thetas)
    for k, (key, phi, D, sv) in enumerate(zip(keys, jf.phi, jf.lag, senses)):
        note = ""
        if sv is not None:
            way = "long way" if abs(phi) + D > 90.0 + 1e-6 else "short way"
            note = f"  (twist sense from the fit: Φ {'<' if sv > 0 else '>'} 0, {way})"
        eps = ""
        if jf.theta_err > 0:
            eps = (f", written angle θ + ε = {jf.theta_fit[k]:+.2f}° "
                   f"(ε = {jf.theta_fit[k] - key[1]:+.2f} ± {jf.eps_err[k]:.2f}°)")
        L.append(f"  region {region_name(key, multi)}: Φ = {phi:+.2f}°, lag Δ = {D:.2f}°{eps}{note}")
    if any(sv is not None for sv in senses):
        L.append(f"  |θ| ≥ {NEAR90:g}°: twist sense not set by the pattern; both senses fitted.")
        tied = [a for a in jf.alternatives if a["tied"]]
        if tied:
            L.append("  ! Twist sense NOT determined by the spectra (other sense fits equally well);"
                     " short way assumed. Other sense:")
            for a in tied:
                L.append("      " + ", ".join(
                    f"{region_name(key, multi)}: Φ = {p:+.2f}°, Δ = {D:.2f}°"
                    for key, p, D, sv in zip(keys, a["phi"], a["lag"], a["senses"])
                    if sv is not None)
                    + f"  →  W = {a['W']:.3g} J/m², δ = {a['delta']:+.2f}°, rms = {a['rms']:.4f}")
            L.append("    For one region with δ fixed, W differs between the senses only through "
                     "|S| = 90° ± δ (same W at θ = 90°, δ = 0).")
    L.append(f"rms residual = {jf.rms:.4f}")
    if jf.theta_err > 0:
        pulls = [(key, (tf - key[1]) / jf.theta_err) for key, tf in zip(keys, jf.theta_fit)]
        bad = [(key, z) for key, z in pulls if abs(z) > 2]
        if bad:
            L.append("  ! Pattern-angle prior strained: the spectra need "
                     + ", ".join(f"ε = {z * jf.theta_err:+.2f}° ({z:+.1f}σ_θ) at {region_name(key, multi)}"
                                 for key, z in bad)
                     + f". σ_θ = {jf.theta_err:.2f}° looks too small for these data (e.g. a pattern "
                     "written without the live correction), or there is a fit systematic. "
                     "The W limits then lean on the prior.")
    if jf.at_bound:
        lo2 = jf.W_2s[0]
        L.append("  ! W at the fit bound: the lag is not resolved (anchoring too strong for this d) "
                 "or the twist is lost (too weak). Treat W as a limit only"
                 + (f": W > {lo2:.3g} J/m² (2σ, profile)." if np.isfinite(lo2) else "."))
    elif rel > 0.7:
        L.append("  ! W poorly determined (> factor 2). Use a thinner cell or larger θ.")
    if pairs:
        L.append("")
        L.append("=== Analytic ±θ cross-check (from the free fits) ===")
        L.append(f"σ_Δ = ½ √(σ_Φ+² + σ_Φ−² + 2σ_θ²), σ_θ = {s.theta_err:.2f}°; "
                 "resolved if Δ ≥ 2σ_Δ; W_max = largest W resolvable (Δ = 2σ_Δ)")
        for p in pairs:
            head = (f"{p['group']}: " if multi else "") + f"θ = ±{p['theta']:.1f}°: "
            if p["resolved"]:
                wtxt = f"W = {p['W']:.3g} J/m²"
            else:
                wtxt = f"not resolved, W > {p['W_lo2']:.3g} J/m² (2σ)"
            L.append(head + f"Δ = {p['lag']:+.2f} ± {p['lag_err']:.2f}°, δ = {p['delta']:+.2f}°, "
                     f"{wtxt}; W_max ≈ {p['W_max']:.2g} J/m² at d = {p['d']:.2f} µm")
            if p["lag"] < -2 * p["lag_err"]:
                L.append("    ! |Φ| > |θ| beyond 2σ: over-twist (pattern magnitude or fit systematic).")
    if systematics:
        L.append("")
        L.append("=== Δn(λ) dataset spread (refit) ===")
        for name, d, W in systematics:
            L.append(f"{name}: d = {d:.3f} µm, W = {W:.3g} J/m²")
    if warnings:
        L.append("")
        L.extend("! " + w for w in warnings)
    return "\n".join(L)


def results_dict(region_fits, jf, pairs, s: FitSettings):
    """Numbers of a fit as plain JSON-able dicts (for the saved results)."""
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        return x
    from dataclasses import asdict
    out = dict(region_fits=[asdict(f) for f in region_fits], pairs=pairs)
    if jf is not None:
        out["joint"] = asdict(jf)
    return clean(out)


def run_all(spectra, s: FitSettings, extra_dn=None, progress=None):
    """Free region fits, joint fit, ±θ check, optional Δn systematics.

    Regions are (folder, θ); s.exclude lists regions to leave out. Returns
    (pp, region_fits, joint_fit, pairs, systematics). For a uniform cell
    (s.cell == "uniform") joint_fit is None and pairs holds the symmetric
    two-plate estimates (see symmetric_estimate).
    """
    pp = prepare(spectra, s)
    keys = region_keys(pp.spectra)
    multi = len({k[0] for k in keys}) > 1

    def region_fits(pp_, s_):
        out = []
        for key in keys:
            if progress and s_ is s:
                progress(f"Scanning region {region_name(key, multi)} …")
            idx = [i for i, sp in enumerate(pp_.spectra) if (sp.group, sp.theta) == key]
            out.append(fit_region(pp_, idx, key[1], s_, group=key[0]))
        return out

    rfs = region_fits(pp, s)
    if s.cell == "uniform":
        sym = [symmetric_estimate(f, s.K22, s.assembly_err) for f in rfs]
        syst = []
        for name, fn in (extra_dn or {}).items():
            if progress: progress(f"Systematics: {name} …")
            s2 = FitSettings(**{**s.__dict__, "dn_func": fn,
                                "d_range": (0.8 * rfs[0].d, 1.2 * rfs[0].d)})
            pp2 = prepare(spectra, s2)
            f2 = region_fits(pp2, s2)[0]
            e2 = symmetric_estimate(f2, s.K22, s.assembly_err)
            syst.append((name, f2.d, e2["W"] if not e2["lower_bound"] else e2["W_lo"]))
        return pp, rfs, None, sym, syst
    if progress: progress("Joint fit …")
    jf = fit_joint(pp, s, rfs)
    pairs = pair_estimate(rfs, s.K22, s.theta_err)
    syst = []
    for name, f in (extra_dn or {}).items():
        if progress: progress(f"Systematics: {name} …")
        s2 = FitSettings(**{**s.__dict__, "dn_func": f, "profile": False,
                            "d_range": (0.8 * min(jf.d), 1.2 * max(jf.d))})
        pp2 = prepare(spectra, s2)
        j2 = fit_joint(pp2, s2, region_fits(pp2, s2))
        syst.append((name, j2.d[0], j2.W))
    return pp, rfs, jf, pairs, syst
