"""Tests for the SLM pattern-value convention (pol_angle fix, Dec 2026).

Run:  uv run python tests/test_slm_convention.py [--real FOLDER]
(or with pytest, if installed). The real-data test is skipped if the folder
of 24. 11. 2026 is not found.
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import twist_acquire as ta  # noqa: E402
import twist_model as tm  # noqa: E402
from dispersion import MATERIALS  # noqa: E402

REAL_FOLDER = "/mnt/data/anchoring_measurements/2026-11-24_1600_cell_1"
DN = MATERIALS["E7"]["Li et al. 2005 (25 °C)"].delta_n


def test_pol_angle_is_easy_axis():
    # ±80° pattern: SLM values ≡ 80° / 100° (mod 180), not 170° / 190° as before
    for th, want in ((80, 80), (-80, 100), (0, 0), (10, 10), (-10, 170), (90, 90)):
        v = ta.pol_angle(th)
        assert 90 <= v < 270, v
        assert abs((v - want) % 180) < 1e-9, (th, v)
    assert ta.pol_angle(80) == 260 and ta.pol_angle(-80) == 100
    pol = ta.make_pattern([80, -80], label_easy_deg=0)
    assert set(np.unique(pol)) == {100.0, 180.0, 260.0}


def test_pattern_json_has_convention():
    with tempfile.TemporaryDirectory() as d:
        ta.save_pattern(os.path.join(d, "p.npy"), [80, -80])
        info = json.load(open(os.path.join(d, "p.json")))
    assert info["slm_value"] == "easy_axis"
    assert info["region_slm_deg"] == [260.0, 100.0]


def test_corrected_theta():
    assert tm.slm_corrected_theta(80) == -10 and tm.slm_corrected_theta(-80) == 10
    assert tm.slm_corrected_theta(45) == -45 and tm.slm_corrected_theta(0) == 90
    assert tm.old_slm_convention({"cell": "patterned"})
    assert not tm.old_slm_convention({"cell": "uniform"})
    assert not tm.old_slm_convention({"simulated": True})
    assert not tm.old_slm_convention({"slm_value": "easy_axis"})


def simulate_folder(folder, W, thetas=(80.0, -80.0), delta=1.0, sense=1):
    """Headless twist_acquire run with the simulator (manual exposures)."""
    ta.time.sleep = lambda s: None
    spec = ta.FakeSpectrometer(W=W, delta=delta, psi_rub=10.0, sense=sense, d_um=20.0)
    cfg = dict(cell="patterned", regions_deg=list(thetas), rho_deg=[0.0, 22.0, 45.0, 67.0],
               stage_sense=sense, order="pairs", n_avg=2, discard_frames=0,
               exposure_mode="manual", exp_crossed_ms=200.0, exp_parallel_ms=200.0,
               max_exposure_ms=1000.0, saturation_raw=16383, auto_target=0.7,
               auto_lambda_nm=[480.0, 720.0])
    meta = dict(app="twist_acquire", version=ta.APP_VERSION, sample="sim", simulated=True,
                slm_value=ta.SLM_VALUE, **cfg, spectra=[], darks=[])

    def save(fn, wl, s):
        np.savetxt(os.path.join(folder, fn), np.column_stack([wl, s]), delimiter="\t")

    for st in ta.build_steps(cfg):
        if st["kind"] == "dark":
            spec.state = dict(dark=True)
            for t in (200.0,):
                wl, s, mx, off = ta.grab(spec, t, cfg["n_avg"])
                fn = f"dark_{st['when']}_{t:g}ms.txt"
                save(fn, wl, s)
                meta["darks"].append(dict(file=fn, when=st["when"], exposure_ms=t))
        elif st["kind"] == "sample":
            spec.state = dict(dark=False, theta=st["theta"], rho=st["rho"], pol=st["pol"],
                              cell="patterned")
            wl, s, mx, off = ta.grab(spec, 200.0, cfg["n_avg"])
            fn = ta.fname(st)
            save(fn, wl, s)
            P, A = ta.angles(cfg, st["rho"], st["pol"])
            meta["spectra"].append(dict(key=st["key"], file=fn, theta=st["theta"], rho=st["rho"],
                                        pol=st["pol"], P=P, A=A, exposure_ms=200.0, max_raw=mx))
    json.dump(meta, open(os.path.join(folder, "measurement.json"), "w"), indent=1)
    return meta


def fit_folder(folder, **kw):
    spectra, warn, meta = tm.load_measurement(folder, **kw)
    s = tm.FitSettings(dn_func=DN, free_ab=False, lam_range=(480.0, 700.0))
    _, rfs, jf, _, _ = tm.run_all(spectra, s)
    return spectra, warn, rfs, jf


def test_simulator_round_trip():
    for W in (3e-6, 1e-5):
        with tempfile.TemporaryDirectory() as d:
            simulate_folder(d, W)
            spectra, warn, rfs, jf = fit_folder(d, slm_correction=True)
        assert {sp.theta for sp in spectra} == {80.0, -80.0}      # new folder: never corrected
        assert not any("old twist_acquire" in w for w in warn)
        print(f"  sim W = {W:.1e}: fit W = {jf.W:.2e}, d = {jf.d[0]:.2f} µm, δ = {jf.delta:+.2f}°, "
              f"rms {jf.rms:.4f}")
        assert abs(np.log10(jf.W / W)) < 0.1, jf.W
        assert abs(jf.d[0] - 20.0) < 0.1


def flipped_sense_copy(folder, dest):
    """Copy of a measurement folder with the stage sense flipped (P, A recomputed)."""
    meta = json.load(open(os.path.join(folder, "measurement.json")))
    meta["stage_sense"] = -meta["stage_sense"]
    for e in meta["spectra"]:
        e["P"], e["A"] = ta.angles(meta, e["rho"], e["pol"])
    for e in meta["spectra"] + meta["darks"]:
        os.symlink(os.path.join(folder, e["file"]), os.path.join(dest, e["file"]))
    json.dump(meta, open(os.path.join(dest, "measurement.json"), "w"), indent=1)


def test_real_folder_corrected(folder=REAL_FOLDER):
    if not os.path.isdir(folder):
        print(f"  skipped: {folder} not found")
        return
    spectra, warn, rfs, jf = fit_folder(folder, slm_correction=False)
    assert {sp.theta for sp in spectra} == {80.0, -80.0}
    assert any("NOT corrected" in w for w in warn)
    print(f"  as written (±80°):    W = {jf.W:.2e} J/m², lags {', '.join(f'{x:.1f}' for x in jf.lag)}°, "
          f"rms {jf.rms:.4f}")
    spectra, warn, rfs, jf = fit_folder(folder, slm_correction=True)
    assert {sp.theta for sp in spectra} == {-10.0, 10.0}
    assert any("Corrected θ used" in w for w in warn)
    print(f"  corrected, sense {meta_sense(folder):+d}: W = {jf.W:.2e} J/m², δ = {jf.delta:+.2f}°, "
          f"lags {', '.join(f'{x:.2f}' for x in jf.lag)}°, rms {jf.rms:.4f}")
    # with the stored stage sense (−1) the corrected θ do not fit (old "opposite sign", rms 0.078)
    assert jf.rms > 0.05
    with tempfile.TemporaryDirectory() as d:
        flipped_sense_copy(folder, d)
        spectra, warn, rfs, jf = fit_folder(d, slm_correction=True)
        print(f"  corrected, sense {meta_sense(d):+d}: W = {jf.W:.2e} J/m², δ = {jf.delta:+.2f}°, "
              f"Φ = {', '.join(f'{x:+.1f}' for x in jf.phi)}°, lags "
              f"{', '.join(f'{x:.2f}' for x in jf.lag)}°, rms {jf.rms:.4f}")
    # strong anchoring: lags ≲ 1° (old reading: 62° / 78°), same rms as the old fit
    assert max(abs(x) for x in jf.lag) < 2.0, jf.lag
    assert jf.rms < 0.03


def meta_sense(folder):
    return json.load(open(os.path.join(folder, "measurement.json")))["stage_sense"]


if __name__ == "__main__":
    real = sys.argv[sys.argv.index("--real") + 1] if "--real" in sys.argv else REAL_FOLDER
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn(real) if name == "test_real_folder_corrected" else fn()
    print("all passed")
