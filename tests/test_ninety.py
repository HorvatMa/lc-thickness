"""Tests for patterned regions at θ = ±90° (twist sense not set by the pattern).

Run:  uv run python tests/test_ninety.py   (or with pytest, if installed)
"""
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
from test_slm_convention import DN, simulate_folder  # noqa: E402


def test_acquire_accepts_90():
    ta.check_patterned_thetas([90.0])
    ta.check_patterned_thetas([90.0, 0.0])
    ta.check_patterned_thetas([80.0, -80.0])
    for bad in ([90.0, -90.0], [100.0], [30.0, -150.0]):
        try:
            ta.check_patterned_thetas(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} accepted")


def test_region_angles_sense():
    K, d, W = 6.2e-12, 20.0, 1e-5
    # θ + δ = 92°: short way (default) wraps to −88°, sense +1 keeps +92° (long way)
    _, phi0, D0 = tm._region_angles(90.0, 2.0, W, K, d, 0.0)
    _, phi1, D1 = tm._region_angles(90.0, 2.0, W, K, d, 0.0, sense=1.0)
    _, phi2, _ = tm._region_angles(90.0, 2.0, W, K, d, 0.0, sense=-1.0)
    assert np.isclose(np.degrees(abs(phi0)) + np.degrees(D0), 88.0)
    assert np.isclose(np.degrees(abs(phi1)) + np.degrees(D1), 92.0)
    assert phi1 < 0 < phi0 and np.isclose(phi2, phi0)
    # away from 90° nothing changes
    a = tm._region_angles(80.0, 2.0, W, K, d, 0.0)
    b = tm._region_angles(80.0, 2.0, W, K, d, 0.0, sense=1.0)
    assert np.allclose(a, b)


def fit(folder, delta_fixed=0.0, fit_delta=True):
    spectra, warn, meta = tm.load_measurement(folder)
    s = tm.FitSettings(dn_func=DN, free_ab=False, lam_range=(480.0, 700.0),
                       fit_delta=fit_delta, delta_fixed=delta_fixed)
    pp, rfs, jf, pairs, syst = tm.run_all(spectra, s)
    return s, rfs, jf, pairs


def simulate_long_way(folder, W, thetas, delta, sense):
    """Simulator with the twist forced into one sense (long way if needed)."""
    orig = tm._region_angles
    tm._region_angles = lambda *a, **k: orig(*a, sense=sense) if tm.free_sense(a[0]) else orig(*a)
    try:
        simulate_folder(folder, W, thetas=thetas, delta=delta)
    finally:
        tm._region_angles = orig


def check(jf, W, label, d=20.0):
    print(f"  {label}: W = {jf.W:.2e} (sim {W:.1e}), d = {jf.d[0]:.2f}, δ = {jf.delta:+.2f}°, "
          f"Φ = {', '.join(f'{x:+.1f}' for x in jf.phi)}°, senses {jf.senses}, rms {jf.rms:.4f}")
    assert abs(np.log10(jf.W / W)) < 0.1, jf.W
    assert abs(jf.d[0] - d) < 0.1
    assert jf.rms < 0.01


def test_single_90_short_way():
    W, delta = 2e-6, 1.0  # lag ≈ 13°; at 1e-5 (lag ≈ 3°) single regions are biased ~20 % (also at 80°)
    with tempfile.TemporaryDirectory() as d:
        simulate_folder(d, W, thetas=(90.0,), delta=delta)
        s, rfs, jf, pairs = fit(d, delta_fixed=delta)
    check(jf, W, "θ = 90°, δ = +1° (short way, Φ > 0)")
    assert jf.senses == [-1.0] and jf.phi[0] > 0
    assert not pairs
    rep = tm.format_report(rfs, jf, pairs, s)
    assert "twist sense from the fit" in rep and "short way" in rep


def test_single_90_long_way():
    # A single 90° region: the mirrored field (Φ → −Φ) fits equally well, so the
    # sense is not determined. The fit takes the short way and reports the long
    # way (the simulated truth) as the tied alternative.
    W, delta = 2e-6, 1.0
    with tempfile.TemporaryDirectory() as d:
        simulate_long_way(d, W, (90.0,), delta, sense=1.0)
        s, rfs, jf, pairs = fit(d, delta_fixed=delta)
    print(f"  θ = 90°, δ = +1° (long way simulated): picked senses {jf.senses}, W = {jf.W:.2e}, "
          f"rms {jf.rms:.4f}")
    assert jf.senses == [-1.0] and jf.rms < 0.01
    alt = [a for a in jf.alternatives if a["tied"]]
    assert len(alt) == 1 and alt[0]["senses"] == [1.0] and not alt[0]["short_way"]
    print(f"  tied alternative: W = {alt[0]['W']:.2e} (sim {W:.1e}), Φ = {alt[0]['phi'][0]:+.1f}°")
    assert abs(np.log10(alt[0]["W"] / W)) < 0.1
    rep = tm.format_report(rfs, jf, pairs, s)
    assert "NOT determined" in rep


def test_90_and_0_fit_delta():
    W, delta = 1e-5, 2.0
    with tempfile.TemporaryDirectory() as d:
        simulate_folder(d, W, thetas=(90.0, 0.0), delta=delta)
        s, rfs, jf, pairs = fit(d)
    check(jf, W, "θ = 90°, 0°, δ fitted")
    # δ comes from the small lag of the 0° region (correlated with W): ±1°
    assert abs(jf.delta - delta) < 1.5, jf.delta


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all passed")
