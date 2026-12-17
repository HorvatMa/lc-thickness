"""GUI test of twist_app: two measurement folders, an unticked region, σ_θ,
fit, Save results… and Load results… in a fresh window (settings, folders,
excluded regions, report and plots must come back).

Uses two simulated twist_acquire folders (±60° and ±80°, same W and δ).
Run:  uv run python tests/test_app_results.py   (or with pytest, if installed)
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt5 import QtCore, QtWidgets  # noqa: E402

import twist_app as app_mod  # noqa: E402
from test_diag import simulate  # noqa: E402

W_TRUE = 1e-5


def fit_and_wait(w):
    loop = QtCore.QEventLoop()
    w.run_fit()
    out = {}
    w.worker.done.connect(lambda *_: QtCore.QTimer.singleShot(0, loop.quit))
    w.worker.failed.connect(lambda m: (out.setdefault("err", m), loop.quit()))
    loop.exec_()
    assert "err" not in out, out
    return w.result


def test_two_folders_save_load():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        fa, fb = os.path.join(tmp, "run_A"), os.path.join(tmp, "run_B")
        os.makedirs(fa); os.makedirs(fb)
        simulate(fa, W_TRUE, [60.0, -60.0], delta=1.0, diag=False)
        simulate(fb, W_TRUE, [80.0, -80.0], delta=1.0, diag=False)
        w = app_mod.MainWindow()
        w.qs = QtCore.QSettings(os.path.join(tmp, "qs.ini"), QtCore.QSettings.IniFormat)
        assert w.add_folder(fa) and w.add_folder(fb)
        assert w.region_list.count() == 4
        for i in range(w.region_list.count()):
            it = w.region_list.item(i)
            if it.data(QtCore.Qt.UserRole) == ["run_B", -80.0]:
                it.setCheckState(QtCore.Qt.Unchecked)
        w.theta_err_mode.setCurrentIndex(w.theta_err_mode.findData("cons"))
        w.free_ab.setChecked(False)
        w.dmin.setValue(15.0); w.dmax.setValue(25.0)
        s = w.settings()
        assert s.exclude == (("run_B", -80.0),) and s.theta_err == 0.6 and s.d_mode == "group"
        pp, rfs, jf, pairs, _ = fit_and_wait(w)
        assert {f.key for f in rfs} == {("run_A", -60.0), ("run_A", 60.0), ("run_B", 80.0)}
        assert abs(jf.W / W_TRUE - 1) < 0.15, jf.W
        report = w.report.toPlainText()
        assert "Regions left out: run_B: θ = -80.0°" in report
        base = os.path.join(tmp, "res")
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (base + ".csv", ""))
        w.save_results()
        assert all(os.path.exists(base + e) for e in (".csv", ".png", ".json"))
        saved = json.load(open(base + ".json"))
        assert abs(saved["results"]["joint"]["W"] / W_TRUE - 1) < 0.15

        w2 = app_mod.MainWindow()
        w2.qs = QtCore.QSettings(os.path.join(tmp, "qs2.ini"), QtCore.QSettings.IniFormat)
        w2.theta_err_mode.setCurrentIndex(0); w2.free_ab.setChecked(True)
        w2.load_results(base + ".json")
        assert w2.state()["settings"] == saved["settings"]
        assert [f["group"] for f in w2.folders] == ["run_A", "run_B"]
        assert w2.exclude_list() == [("run_B", -80.0)]
        assert len(w2.fig.axes) == len(w.fig.axes) == len(pp.spectra)
        assert report in w2.report.toPlainText()
        # an old results CSV without .json: report and plots, no settings
        os.remove(base + ".json")
        w3 = app_mod.MainWindow()
        w3.load_results(base + ".csv")
        assert len(w3.fig.axes) == len(pp.spectra)
        assert "settings NOT restored" in w3.report.toPlainText()
        print(f"  GUI save/load OK (W = {jf.W:.3g})")


if __name__ == "__main__":
    test_two_folders_save_load()
    print("OK")
