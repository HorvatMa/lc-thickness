"""Tests for fitting several measurement folders together and for the pattern-angle prior.

Synthetic spectra from the model itself: folder "A" with ±60° regions, folder
"B" with ±80° regions, a different ψ_rub (separate mounting) and d per folder,
one δ (same plate) and one W. Region B −80° is replaced by garbage and left out
with FitSettings.exclude, as with a region that has defects.

Run:  uv run python tests/test_multi.py   (or with pytest, if installed)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import twist_model as tm  # noqa: E402
from test_slm_convention import DN  # noqa: E402

RHO = [0.0, 22.5, 45.0, 67.5]
K22 = 6.2e-12
LAM = np.linspace(480.0, 700.0, 120)


def region_spectra(theta, group, d, psi_rub, delta, W, noise, rng):
    psi_by, _, _ = tm._region_angles(theta, delta, W, K22, d, psi_rub)
    out = []
    for rho in RHO:
        for A in (90.0 - rho, -rho):          # crossed, parallel
            P = -rho
            T = tm.transmission(LAM / 1000, DN(LAM / 1000), d, psi_by, psi_rub * tm.DEG,
                                P * tm.DEG, A * tm.DEG)
            out.append(tm.Spectrum(theta, P, A, LAM.copy(),
                                   T + noise * rng.standard_normal(LAM.size),
                                   f"{group}_{theta:+g}_P{P:g}_A{A:g}", group))
    return out


def settings(**kw):
    base = dict(dn_func=DN, K22=K22, lam_range=(480, 700), d_range=(8.0, 12.0),
                free_ab=False, d_mode="group", max_points=80)
    base.update(kw)
    return tm.FitSettings(**base)


def test_two_folders_with_excluded_region():
    rng = np.random.default_rng(1)
    W, delta = 1e-5, 1.0
    sp = (region_spectra(60.0, "A", 10.0, 10.0, delta, W, 0.003, rng)
          + region_spectra(-60.0, "A", 10.0, 10.0, delta, W, 0.003, rng)
          + region_spectra(80.0, "B", 10.3, 25.0, delta, W, 0.003, rng))
    bad = region_spectra(-80.0, "B", 10.3, 25.0, delta, W, 0.003, rng)
    for b in bad:                      # a region with defects: unusable spectra
        b.T = rng.uniform(0, 1, b.T.size)
    s = settings(exclude=[("B", -80.0)])
    pp, rfs, jf, pairs, _ = tm.run_all(sp + bad, s)
    assert {f.key for f in rfs} == {("A", -60.0), ("A", 60.0), ("B", 80.0)}
    assert all(sp_.group != "B" or sp_.theta != -80.0 for sp_ in pp.spectra)
    assert abs(jf.W / W - 1) < 0.1, jf.W
    assert abs(jf.delta - delta) < 0.1, jf.delta
    dA = jf.d[jf.keys.index(("A", 60.0))]
    dB = jf.d[jf.keys.index(("B", 80.0))]
    assert abs(dA - 10.0) < 0.01 and abs(dB - 10.3) < 0.01, (dA, dB)
    pA = jf.psi_rub_r[jf.keys.index(("A", 60.0))] % 90
    pB = jf.psi_rub_r[jf.keys.index(("B", 80.0))] % 90
    assert abs(pA - 10.0) < 0.2 and abs(pB - 25.0) < 0.2, (pA, pB)
    lo, hi = jf.W_1s
    assert lo < jf.W < hi, jf.W_1s
    assert len(pairs) == 1 and pairs[0]["group"] == "A"
    txt = tm.format_report(rfs, jf, pairs, s, [], [], pp.spectra)
    assert "Regions left out: B: θ = -80.0°" in txt
    print(f"two folders: W = {jf.W:.3g} (1σ {lo:.3g} – {hi:.3g}), δ = {jf.delta:+.3f}, "
          f"d = {dA:.3f} / {dB:.3f}")


def test_theta_err_propagation():
    """One ±θ pair: δ = (|Φ+| − |Φ−|)/2 ⇒ the pattern part of σ_δ is σ_θ/√2."""
    rng = np.random.default_rng(2)
    sp = (region_spectra(60.0, "", 10.0, 10.0, 0.5, 1e-5, 0.001, rng)
          + region_spectra(-60.0, "", 10.0, 10.0, 0.5, 1e-5, 0.001, rng))
    s = settings(theta_err=1.0, profile=False)
    pp, rfs, jf, pairs, _ = tm.run_all(sp, s)
    pat = np.sqrt(jf.delta_err ** 2 - jf.delta_err_stat_r[0] ** 2)
    assert abs(pat - 1 / np.sqrt(2)) < 0.07, pat
    assert abs(pairs[0]["lag_err"] - 0.5 * np.sqrt(2) ) < 0.05, pairs[0]["lag_err"]
    assert all(abs(t - k[1]) < 0.2 for t, k in zip(jf.theta_fit, jf.keys))  # no pull without errors
    print(f"σ_θ = 1°: pattern part of σ_δ = {pat:.3f} (expected 0.707), "
          f"pair σ_Δ = {pairs[0]['lag_err']:.3f}")


if __name__ == "__main__":
    test_two_folders_with_excluded_region()
    test_theta_err_propagation()
    print("OK")
