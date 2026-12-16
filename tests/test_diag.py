"""Tests for the optional 45° analyzer (twist_acquire ``analyzer_45``).

With crossed/parallel spectra only, the swapped-plates twin (ψ_BY, ψ_rub) →
(ψ_rub − 90°, ψ_BY − 90°), Φ → −Φ, gives identical spectra (optical
reciprocity), so e.g. the twist sense of a single 90° region is not determined.
A 45° spectrum, normalized by the crossed + parallel sum, breaks this.

Run:  uv run python tests/test_diag.py   (or with pytest, if installed)
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import twist_acquire as ta  # noqa: E402
import twist_model as tm  # noqa: E402
from test_slm_convention import DN  # noqa: E402

RHO = [0.0, 22.5, 45.0, 67.5]
PSI_RUB, D_UM = 10.0, 20.0


def base_cfg(**kw):
    cfg = dict(cell="patterned", regions_deg=[80.0, -80.0], rho_deg=list(RHO),
               stage_sense=1, order="pairs", n_avg=2, discard_frames=0,
               exposure_mode="manual", exp_crossed_ms=80.0, exp_parallel_ms=80.0,
               exp_diag_ms=80.0, analyzer_45=False, A_diag_lab_deg=45.0,
               max_exposure_ms=1000.0, saturation_raw=16383, auto_target=0.7,
               auto_lambda_nm=[480.0, 720.0])
    cfg.update(kw)
    return cfg


def simulate(folder, W, thetas, delta=1.0, diag=True, A_diag=45.0, force_sense=None):
    """Headless twist_acquire run with the simulator; optionally force the twist sense."""
    ta.time.sleep = lambda s: None
    cfg = base_cfg(regions_deg=list(thetas), analyzer_45=diag, A_diag_lab_deg=A_diag)
    spec = ta.FakeSpectrometer(W=W, delta=delta, psi_rub=PSI_RUB, sense=1, d_um=D_UM)
    meta = dict(app="twist_acquire", version=ta.APP_VERSION, sample="sim", simulated=True,
                slm_value=ta.SLM_VALUE, **cfg, spectra=[], darks=[])
    orig = tm._region_angles
    if force_sense is not None:
        tm._region_angles = (lambda *a, **k: orig(*a, sense=force_sense)
                             if tm.free_sense(a[0]) else orig(*a))
    try:
        for st in ta.build_steps(cfg):
            if st["kind"] == "dark":
                spec.state = dict(dark=True)
                wl, s, mx, off = ta.grab(spec, 80.0, cfg["n_avg"])
                fn = f"dark_{st['when']}_80ms.txt"
                np.savetxt(os.path.join(folder, fn), np.column_stack([wl, s]), delimiter="\t")
                meta["darks"].append(dict(file=fn, when=st["when"], exposure_ms=80.0))
            elif st["kind"] == "sample":
                spec.state = dict(dark=False, theta=st["theta"], rho=st["rho"], pol=st["pol"],
                                  A_diag=A_diag, cell="patterned")
                wl, s, mx, off = ta.grab(spec, 80.0, cfg["n_avg"])
                fn = ta.fname(st)
                np.savetxt(os.path.join(folder, fn), np.column_stack([wl, s]), delimiter="\t")
                P, A = ta.angles(cfg, st["rho"], st["pol"])
                meta["spectra"].append(dict(key=st["key"], file=fn, theta=st["theta"],
                                            rho=st["rho"], pol=st["pol"], P=P, A=A,
                                            exposure_ms=80.0, max_raw=mx))
    finally:
        tm._region_angles = orig
    json.dump(meta, open(os.path.join(folder, "measurement.json"), "w"), indent=1)
    return meta


def fit(folder, **kw):
    spectra, warn, meta = tm.load_measurement(folder)
    s = tm.FitSettings(dn_func=DN, free_ab=False, lam_range=(480.0, 700.0), **kw)
    pp, rfs, jf, pairs, syst = tm.run_all(spectra, s)
    return spectra, s, rfs, jf, pairs


# ------------------------------------------------------------------ acquisition
def test_steps_and_angles():
    off = ta.build_steps(base_cfg())
    on = ta.build_steps(base_cfg(analyzer_45=True))
    n_off = sum(st["kind"] == "sample" for st in off)
    n_on = sum(st["kind"] == "sample" for st in on)
    assert n_off == 2 * len(RHO) * 2 and n_on == 2 * len(RHO) * 3, (n_off, n_on)
    assert [st["pol"] for st in on if st["kind"] == "sample"][:3] == ["crossed", "parallel", "diag"]
    assert ta.fname(next(st for st in on if st.get("pol") == "diag")) == "R+80_rho0_diag.txt"
    # series: one switch to parallel and one to 45° per region
    ser = ta.build_steps(base_cfg(analyzer_45=True, order="series"))
    sw = [st["key"] for st in ser if st["kind"] == "switch"]
    assert sw == ["switch_+80", "switch_diag_+80", "switch_-80", "switch_diag_-80"], sw
    # angles: polarizer −sρ, analyzer A_lab − sρ
    for sense in (1, -1):
        for A_d in (45.0, -45.0):
            c = base_cfg(stage_sense=sense, A_diag_lab_deg=A_d)
            assert ta.angles(c, 22.5, "crossed") == (-sense * 22.5, 90.0 - sense * 22.5)
            assert ta.angles(c, 22.5, "parallel") == (-sense * 22.5, 0.0 - sense * 22.5)
            assert ta.angles(c, 22.5, "diag") == (-sense * 22.5, A_d - sense * 22.5)
    # old folders (no analyzer_45 field) are unchanged
    c = base_cfg(); del c["analyzer_45"]
    assert [st["key"] for st in ta.build_steps(c)] == [st["key"] for st in off]
    print("  steps and angles OK")


# ------------------------------------------------------------------ normalization
def test_load_measurement_diag():
    W, delta = 1e-5, 1.0
    with tempfile.TemporaryDirectory() as d:
        simulate(d, W, (80.0,), delta)
        spectra, warn, meta = tm.load_measurement(d)
    diag = [sp for sp in spectra if "_diag" in sp.label]
    assert len(spectra) == 2 * len(RHO) and len(diag) == len(RHO), (len(spectra), len(diag))
    assert tm.n_diag_spectra(spectra) == len(RHO)
    psi_by, _, _ = tm._region_angles(80.0, delta, W, 6.2e-12, D_UM, PSI_RUB)
    worst = 0.0
    for sp in diag:
        m = (sp.lam_nm > 480) & (sp.lam_nm < 700) & np.isfinite(sp.T)
        lam = sp.lam_nm[m] / 1000
        T = tm.transmission(lam, DN(lam), D_UM, psi_by, PSI_RUB * tm.DEG, sp.P * tm.DEG, sp.A * tm.DEG)
        worst = max(worst, float(np.sqrt(np.mean((sp.T[m] - T) ** 2))))
    print(f"  T45 = S45/(S⊥+S∥) vs exact T: worst rms {worst:.4f}")
    assert worst < 0.01


def test_build_spectra_diag_files():
    """File mode ("pair"): a 45° file is normalized by the crossed/parallel sum."""
    lam_nm = np.linspace(450, 750, 301)
    lam = lam_nm / 1000
    lamp = 1000 * np.exp(-((lam_nm - 600) / 150) ** 2)
    pb, pr = 80 * tm.DEG, 0.0
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for name, A in (("x", 120.0), ("p", 30.0), ("diag", 75.0)):
            T = tm.transmission(lam, DN(lam), 10.0, pb, pr, 30 * tm.DEG, A * tm.DEG)
            path = os.path.join(d, f"cell_{name}.txt")
            np.savetxt(path, np.column_stack([lam_nm, lamp * T]))
            rows.append(tm.Row(path, 80.0, 30.0, A))
        spectra, warn = tm.build_spectra(rows, "pair")
    assert not warn and len(spectra) == 3, warn
    sp = spectra[2]
    T = tm.transmission(lam, DN(lam), 10.0, pb, pr, 30 * tm.DEG, 75 * tm.DEG)
    assert np.allclose(sp.T, T, atol=1e-9)
    print("  file mode: 45° file normalized by the crossed + parallel sum")


# ------------------------------------------------------------------ fits
def test_twin_broken_single_90():
    """θ = 90°, long way simulated: crossed only → tied senses; with 45° → true sense wins."""
    W, delta = 2e-6, 1.0
    for diag in (False, True):
        with tempfile.TemporaryDirectory() as d:
            simulate(d, W, (90.0,), delta, diag=diag, force_sense=1.0)
            spectra, s, rfs, jf, pairs = fit(d, delta_fixed=delta)
        tied = [a for a in jf.alternatives if a["tied"]]
        other = jf.alternatives[0]
        print(f"  45° {'on ' if diag else 'off'}: picked senses {jf.senses}, W = {jf.W:.2e} (sim {W:.0e}), "
              f"rms {jf.rms:.4f}; other sense rms {other['rms']:.4f}, tied: {bool(tied)}")
        if diag:
            assert jf.senses == [1.0] and not tied
            assert other["rms"] > 5 * jf.rms
            assert abs(np.log10(jf.W / W)) < 0.1
            rep = tm.format_report(rfs, jf, pairs, s, spectra=spectra)
            assert "analyzer at 45°" in rep and "NOT determined" not in rep
        else:
            assert jf.senses == [-1.0] and len(tied) == 1


def test_pm80_with_diag():
    W, delta = 1e-5, 1.0
    with tempfile.TemporaryDirectory() as d:
        simulate(d, W, (80.0, -80.0), delta, diag=True, A_diag=-45.0)
        spectra, s, rfs, jf, pairs = fit(d)
    print(f"  ±80°, analyzer −45°: W = {jf.W:.2e} (sim {W:.0e}), δ = {jf.delta:+.2f}° (sim {delta:+g}), "
          f"d = {jf.d[0]:.3f}, ψ_rub = {jf.psi_rub:.2f}° (sim {PSI_RUB:g}), rms {jf.rms:.4f}")
    assert abs(np.log10(jf.W / W)) < 0.1
    assert abs(jf.delta - delta) < 0.3 and abs(jf.d[0] - D_UM) < 0.05
    assert abs(((jf.psi_rub - PSI_RUB) + 45) % 90 - 45) < 0.3
    assert jf.rms < 0.01


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            f()
    print("all passed")
