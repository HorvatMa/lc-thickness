"""Anchoring strength W of a patterned surface from twisted-cell spectra (GUI).

Cell: patterned (BY) plate where the light enters, rubbed plate where it exits.
List the spectra with their region pattern angle θ (BY easy axis relative to
the rubbing, as patterned: e.g. 0, +80, −80), polarizer P and analyzer A
(lab angles, same rotation sense as θ). One region → W with δ fixed;
two or three regions → δ (pattern rotation vs rubbing) is fitted as well.
θ = ±90° (e.g. a BY plate at 90° to the rubbing) is allowed: for |θ| ≥ 85°
both twist senses are fitted; if they fit equally well, the short way is
taken and the other sense is listed in the report.

Several measurement folders can be fitted together (e.g. a ±60° and a ±80°
run on the same plate): W and δ are shared, ψ_rub is fitted per folder
(separate mounting), d per folder by default. Untick regions in the region
list to leave them out (e.g. a region with defects). The written pattern
angle can be given an uncertainty σ_θ (fit-limited 0, live-corrected SLM
0.6°, uncorrected 2°, or custom), which goes into the fit as a prior on each
region's angle. Save results… writes <name>.csv/.png/.json; Load results…
shows them again with all settings applied.

Run:  uv run twist_app.py [measurement folder ...]   or   twist_app.py <results.json>
Physics and conventions: twist_model.py and the analysis note
"Anchoring strength from twisted-cell spectra" in the notes vault.
"""
import json
import os
import sys

import numpy as np
from PyQt5 import QtCore, QtWidgets
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure

import twist_model as tm
from dispersion import MATERIALS

NORM_MODES = [("pair", "Crossed + parallel pairs  T = S/(S+S′)  (45° files: S/(S⊥+S∥))"),
              ("lamp", "Lamp reference  T = (S−D)/(R−D)"),
              ("T", "Files already contain T")]
COLS = ["θ_set (°)", "P (°)", "A (°)", "File", "Folder"]
# σ_θ of the written pattern angle per region. 0.6° = RMS polarization-angle
# error after the live correction of the SLM pattern (SLM_photopatterning,
# docs/LIVE_CORRECTION.md, 17. 12. 2026); 2.0° = before (minimizer output).
THETA_ERR_MODES = [("fit", "Fit-limited (σ_θ = 0)", 0.0, ""),
                   ("cons", "Live-corrected SLM, conservative (0.6°)", 0.6,
                    "live-corrected SLM, conservative"),
                   ("uncorr", "Uncorrected SLM (2.0°)", 2.0, "uncorrected SLM pattern"),
                   ("custom", "Custom", None, "custom")]
D_MODES = [("group", "One d per folder"), ("all", "Same d everywhere"),
           ("region", "One d per region")]
RESULTS_VERSION = 2


def short_names(groups):
    """Folder labels without their common prefix/suffix (for plot titles)."""
    groups = list(groups)
    if len(groups) < 2:
        return {g: "" for g in groups}
    pre = os.path.commonprefix(groups)
    pre = pre[:max(pre.rfind("_"), pre.rfind("-")) + 1]          # cut at a separator
    suf = os.path.commonprefix([g[::-1] for g in groups])[::-1]
    cut = [i for i in (suf.find("_"), suf.find("-")) if i >= 0]
    suf = suf[min(cut):] if cut else ""
    out = {}
    for g in groups:
        s = g[len(pre):len(g) - len(suf) if suf else None]
        out[g] = s if s else g
    return out


def unique_label(path, taken):
    base = os.path.basename(os.path.normpath(path))
    lab, i = base, 2
    while lab in taken:
        lab = f"{base}_{i}"; i += 1
    return lab


def dspin(lo, hi, val, decimals=2, step=1.0, suffix=""):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    return w


class FitWorker(QtCore.QObject):
    progress = QtCore.pyqtSignal(str)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, spectra, settings, extra):
        super().__init__()
        self.spectra, self.settings, self.extra = spectra, settings, extra

    def run(self):
        try:
            res = tm.run_all(self.spectra, self.settings, self.extra,
                             progress=self.progress.emit)
            self.done.emit(res)
        except Exception as e:  # report in the GUI instead of crashing
            self.failed.emit(f"{type(e).__name__}: {e}")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Twisted-cell anchoring fit")
        self.qs = QtCore.QSettings("lc_thickness", "twist_app")
        self.result = None          # (pp, rfs, jf, pairs, syst) of the last fit
        self.loaded = None          # curves of loaded results
        self.spectra = None
        self.warn = []
        self.folders = []           # [{"path", "group", "cell", "old"}]
        self.excluded = set()       # {(group, θ rounded)}
        self.plot_range = None

        # ---------- spectra table
        self.table = QtWidgets.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.itemChanged.connect(lambda *_: self.refresh_regions())
        btn_add = QtWidgets.QPushButton("Add files…")
        btn_rm = QtWidgets.QPushButton("Remove")
        btn_load = QtWidgets.QPushButton("Load list…")
        btn_save = QtWidgets.QPushButton("Save list…")
        btn_add.clicked.connect(self.add_files)
        btn_rm.clicked.connect(self.remove_rows)
        btn_load.clicked.connect(self.load_list)
        btn_save.clicked.connect(self.save_list)
        self.theta_new = dspin(-179, 179, 0.0, 1, 5.0, "°")
        # measurement folders from twist_acquire.py (preferred input)
        self.folder_list = QtWidgets.QListWidget()
        self.folder_list.setMaximumHeight(70)
        self.folder_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        btn_folder = QtWidgets.QPushButton("Add folder…")
        btn_unfolder = QtWidgets.QPushButton("Remove folder")
        btn_folder.clicked.connect(lambda: self.add_folder())
        btn_unfolder.clicked.connect(self.remove_folders)
        fl = QtWidgets.QHBoxLayout()
        fv = QtWidgets.QVBoxLayout()
        fv.addWidget(QtWidgets.QLabel("Measurement folders"))
        fv.addWidget(btn_folder); fv.addWidget(btn_unfolder); fv.addStretch()
        fl.addLayout(fv); fl.addWidget(self.folder_list, 1)
        self.manual_widgets = [btn_add, btn_rm, btn_load, btn_save, self.theta_new]
        tb = QtWidgets.QHBoxLayout()
        for w in (btn_add, QtWidgets.QLabel("with θ ="), self.theta_new,
                  btn_rm, btn_load, btn_save):
            tb.addWidget(w)
        tb.addStretch()
        # regions: tick to use in the fit
        self.region_list = QtWidgets.QListWidget()
        self.region_list.setMaximumHeight(100)
        self.region_list.setToolTip("Untick a region to leave it out of the fit "
                                    "(e.g. defects or a spot at a region boundary).")
        self.region_list.itemChanged.connect(self.region_toggled)

        # ---------- settings
        self.lc = QtWidgets.QComboBox()
        for mat, sets in MATERIALS.items():
            for name in sets:
                self.lc.addItem(f"{mat} – {name}", [mat, name])
        self.k22 = dspin(0.1, 50, 6.2, 2, 0.1, " pN")
        self.dmin = dspin(0.5, 200, 5.0, 2, 1, " µm")
        self.dmax = dspin(0.5, 200, 40.0, 2, 1, " µm")
        self.lmin = dspin(300, 2000, 480, 0, 10, " nm")
        self.lmax = dspin(300, 2000, 700, 0, 10, " nm")
        self.lamcol = QtWidgets.QSpinBox(); self.lamcol.setRange(1, 50); self.lamcol.setValue(1)
        self.intcol = QtWidgets.QSpinBox(); self.intcol.setRange(1, 50); self.intcol.setValue(2)
        self.norm = QtWidgets.QComboBox()
        for key, label in NORM_MODES:
            self.norm.addItem(label, key)
        self.ref = QtWidgets.QLineEdit(); self.ref.setPlaceholderText("lamp reference (lamp mode)")
        self.dark = QtWidgets.QLineEdit(); self.dark.setPlaceholderText("dark spectrum (optional)")
        ref_b = QtWidgets.QPushButton("…"); ref_b.setFixedWidth(30)
        dark_b = QtWidgets.QPushButton("…"); dark_b.setFixedWidth(30)
        ref_b.clicked.connect(lambda: self.pick(self.ref))
        dark_b.clicked.connect(lambda: self.pick(self.dark))
        self.free_ab = QtWidgets.QCheckBox("Free amplitude a and offset b per spectrum")
        self.free_ab.setChecked(True)
        self.d_mode = QtWidgets.QComboBox()
        for key, label in D_MODES:
            self.d_mode.addItem(label, key)
        self.share_delta = QtWidgets.QCheckBox("Same δ in all folders (same patterned plate)")
        self.share_delta.setChecked(True)
        self.fit_delta = QtWidgets.QCheckBox("Fit pattern offset δ (needs ≥ 2 regions)")
        self.fit_delta.setChecked(True)
        self.delta_fixed = dspin(-30, 30, 0.0, 2, 0.1, "°")
        self.theta_err_mode = QtWidgets.QComboBox()
        for key, label, _, _ in THETA_ERR_MODES:
            self.theta_err_mode.addItem(label, key)
        self.theta_err_mode.setToolTip(
            "Uncertainty of the written pattern angle of each region, used as a prior in the "
            "joint fit and in the ±θ check.\n0.6° = RMS angle error after the live correction "
            "with the polarization camera; 2.0° = minimizer output without it (17. 12. 2026).")
        self.theta_err_custom = dspin(0.0, 20.0, 1.0, 2, 0.1, "°")
        self.theta_err_mode.currentIndexChanged.connect(
            lambda *_: self.theta_err_custom.setEnabled(self.theta_err_mode.currentData() == "custom"))
        self.theta_err_custom.setEnabled(False)
        self.psi_guess = QtWidgets.QLineEdit()
        self.psi_guess.setPlaceholderText("blank = scan 0–90°")
        self.syst = QtWidgets.QCheckBox("Refit with the other Δn datasets (systematics)")
        self.cell = QtWidgets.QComboBox()
        self.cell.addItem("Patterned (BY regions θ, rubbed plate strong)", "patterned")
        self.cell.addItem("Uniform (two equal plates, θ = assembly angle)", "uniform")
        self.assembly_err = dspin(0.0, 10, 0.5, 2, 0.1, "°")
        self.dark_choice = QtWidgets.QComboBox()
        for k, v in (("mean", "Mean of start and end"), ("start", "Start only"), ("end", "End only")):
            self.dark_choice.addItem(v, k)
        self.dark_choice.setToolTip("Dark spectra used for a measurement folder")
        self.slm_fix = QtWidgets.QCheckBox("Correct θ → θ ∓ 90° (old SLM convention)")
        self.slm_fix.setToolTip("Patterned folders measured before 25. 11. 2026: twist_acquire "
                                "added +90° on top of the SLM program's own +90°, so the actual "
                                "easy axes are θ ∓ 90° (+80 → −10, −80 → +10). Applies to every "
                                "such folder in the list.")
        self.slm_fix.setEnabled(False)
        self.slm_fix.toggled.connect(lambda *_: self.reload_folders())
        self.cell.currentIndexChanged.connect(self.cell_changed)

        form = QtWidgets.QFormLayout()
        form.addRow("Cell", self.cell)
        form.addRow("  assembly angle ±", self.assembly_err)
        form.addRow("Dark (folder)", self.dark_choice)
        form.addRow("Old pattern", self.slm_fix)
        form.addRow("LC / Δn(λ)", self.lc)
        form.addRow("K22", self.k22)
        dr = QtWidgets.QHBoxLayout(); dr.addWidget(self.dmin); dr.addWidget(self.dmax)
        form.addRow("d scan range", dr)
        lr = QtWidgets.QHBoxLayout(); lr.addWidget(self.lmin); lr.addWidget(self.lmax)
        form.addRow("λ fit range", lr)
        cr = QtWidgets.QHBoxLayout(); cr.addWidget(QtWidgets.QLabel("λ")); cr.addWidget(self.lamcol)
        cr.addWidget(QtWidgets.QLabel("I")); cr.addWidget(self.intcol); cr.addStretch()
        form.addRow("Columns", cr)
        form.addRow("Normalization", self.norm)
        rr = QtWidgets.QHBoxLayout(); rr.addWidget(self.ref); rr.addWidget(ref_b)
        form.addRow("Reference", rr)
        dk = QtWidgets.QHBoxLayout(); dk.addWidget(self.dark); dk.addWidget(dark_b)
        form.addRow("Dark", dk)
        form.addRow(self.free_ab)
        form.addRow("Cell thickness d", self.d_mode)
        form.addRow(self.fit_delta)
        form.addRow(self.share_delta)
        form.addRow("δ if fixed", self.delta_fixed)
        te = QtWidgets.QHBoxLayout(); te.addWidget(self.theta_err_mode, 1); te.addWidget(self.theta_err_custom)
        form.addRow("Pattern angle σ_θ", te)
        form.addRow("ψ_rub guess (°)", self.psi_guess)
        form.addRow(self.syst)

        self.btn_fit = QtWidgets.QPushButton("Fit")
        self.btn_fit.clicked.connect(self.run_fit)
        self.btn_out = QtWidgets.QPushButton("Save results…")
        self.btn_out.clicked.connect(self.save_results)
        self.btn_out.setEnabled(False)
        self.btn_in = QtWidgets.QPushButton("Load results…")
        self.btn_in.clicked.connect(lambda: self.load_results())
        fb = QtWidgets.QHBoxLayout()
        fb.addWidget(self.btn_fit); fb.addWidget(self.btn_out); fb.addWidget(self.btn_in)

        left_w = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left_w)
        ll.addLayout(fl)
        ll.addLayout(tb)
        ll.addWidget(self.table, 2)
        ll.addWidget(QtWidgets.QLabel("Regions (untick to leave out of the fit)"))
        ll.addWidget(self.region_list)
        ll.addLayout(form)
        ll.addLayout(fb)
        left = QtWidgets.QScrollArea()
        left.setWidgetResizable(True)
        left.setWidget(left_w)

        # ---------- plots + report
        self.fig = Figure(figsize=(8, 6), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.report = QtWidgets.QPlainTextEdit(); self.report.setReadOnly(True)
        f = self.report.font(); f.setFamily("monospace"); self.report.setFont(f)
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        pw = QtWidgets.QWidget(); pl = QtWidgets.QVBoxLayout(pw)
        pl.addWidget(NavigationToolbar(self.canvas, self)); pl.addWidget(self.canvas)
        right.addWidget(pw); right.addWidget(self.report)
        right.setSizes([600, 300])

        split = QtWidgets.QSplitter()
        split.addWidget(left); split.addWidget(right)
        split.setSizes([560, 900])
        self.setCentralWidget(split)
        self.status = self.statusBar()
        self.restore()
        self.cell_changed()

    def cell_changed(self, *_):
        uniform = self.cell.currentData() == "uniform"
        self.assembly_err.setEnabled(uniform)
        for w in (self.fit_delta, self.delta_fixed, self.d_mode, self.share_delta,
                  self.theta_err_mode):
            w.setEnabled(not uniform)
        self.theta_err_custom.setEnabled(not uniform and self.theta_err_mode.currentData() == "custom")

    # ---------------------------------------------------------- table
    def add_row(self, row: tm.Row, group=""):
        r = self.table.rowCount()
        self.table.blockSignals(True)
        self.table.insertRow(r)
        for c, v in enumerate((row.theta, row.P, row.A)):
            self.table.setItem(r, c, QtWidgets.QTableWidgetItem(f"{v:g}"))
        it = QtWidgets.QTableWidgetItem(os.path.basename(row.path))
        it.setData(QtCore.Qt.UserRole, row.path)
        it.setToolTip(row.path)
        it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
        self.table.setItem(r, 3, it)
        g = QtWidgets.QTableWidgetItem(group)
        g.setFlags(g.flags() & ~QtCore.Qt.ItemIsEditable)
        self.table.setItem(r, 4, g)
        self.table.blockSignals(False)

    def rows(self):
        out = []
        for r in range(self.table.rowCount()):
            try:
                th, P, A = (float(self.table.item(r, c).text().replace(",", "."))
                            for c in range(3))
            except (AttributeError, ValueError):
                raise ValueError(f"Row {r + 1}: θ, P and A must be numbers.")
            out.append(tm.Row(self.table.item(r, 3).data(QtCore.Qt.UserRole), th, P, A))
        return out

    def add_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Spectra", self.qs.value("dir", ""),
            "Spectra (*.csv *.txt *.dat);;All files (*)")
        if not paths:
            return
        self.qs.setValue("dir", os.path.dirname(paths[0]))
        missing = 0
        for p in paths:
            P, A = tm.angles_from_name(p)
            missing += P is None or A is None
            self.add_row(tm.Row(p, self.theta_new.value(),
                                P if P is not None else 0.0,
                                A if A is not None else 90.0))
        self.refresh_regions()
        if missing:
            self.status.showMessage(f"{missing} file(s): P/A not found in the name "
                                    "(pattern …P30_A120…); set them in the table.", 8000)

    # ---------------------------------------------------------- folders
    def add_folder(self, d=None, ask=True):
        if not d:
            d = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Measurement folder", self.qs.value("dir", ""))
        if not d:
            return False
        d = os.path.normpath(d)
        if any(os.path.normpath(f["path"]) == d for f in self.folders):
            self.status.showMessage("Folder already in the list.", 5000)
            return False
        try:
            with open(os.path.join(d, "measurement.json")) as f:
                meta = json.load(f)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Measurement folder", str(e)); return False
        old = tm.old_slm_convention(meta)
        if old and ask and not any(f["old"] for f in self.folders):
            ans = QtWidgets.QMessageBox.question(
                self, "Old pattern convention",
                "This patterned folder was measured before the pol_angle fix (25. 11. 2026): "
                "the SLM program adds +90° itself, so the actual easy axes are θ ∓ 90° "
                "(+80 → −10, −80 → +10). This applies only to patterns written with the SLM "
                "from twist_acquire, not to LED-exposed cells (answer No for those).\n\n"
                "Use the corrected θ?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
            self.slm_fix.blockSignals(True)
            self.slm_fix.setChecked(ans == QtWidgets.QMessageBox.Yes)
            self.slm_fix.blockSignals(False)
        cell = meta.get("cell", "patterned")
        if self.folders and cell != self.folders[0]["cell"]:
            QtWidgets.QMessageBox.warning(
                self, "Measurement folder",
                f"This folder is a {cell} cell, the others are {self.folders[0]['cell']}: "
                "they cannot be fitted together.")
            return False
        self.qs.setValue("dir", os.path.dirname(d))
        self.folders.append(dict(path=d, group=unique_label(d, {f["group"] for f in self.folders}),
                                 cell=cell, old=old, sample=meta.get("sample", ""),
                                 simulated=bool(meta.get("simulated"))))
        if len(self.folders) == 1:
            self.cell.setCurrentIndex(max(self.cell.findData(cell), 0))
        self.reload_folders()
        return True

    def open_folder(self, d=None):      # kept for scripts / command line
        return self.add_folder(d)

    def remove_folders(self):
        rows = sorted({i.row() for i in self.folder_list.selectedIndexes()}, reverse=True)
        if not rows and self.folders:
            rows = [len(self.folders) - 1]
        for r in rows:
            del self.folders[r]
        self.reload_folders()

    def group_of(self, folder):
        """Group label of a folder: "" if it is the only one (same as before)."""
        return folder["group"] if len(self.folders) > 1 else ""

    def load_folder_spectra(self):
        spectra, warn = [], []
        for f in self.folders:
            sp, w, _ = tm.load_measurement(f["path"], dark_choice=self.dark_choice.currentData(),
                                           slm_correction=self.slm_fix.isChecked(),
                                           group=self.group_of(f))
            spectra += sp
            pre = f"{f['group']}: " if len(self.folders) > 1 else ""
            warn += [pre + x for x in w]
        return spectra, warn

    def reload_folders(self):
        self.folder_list.clear()
        for f in self.folders:
            it = QtWidgets.QListWidgetItem(f["group"] + ("  [SIMULATED]" if f["simulated"] else ""))
            it.setToolTip(f["path"])
            self.folder_list.addItem(it)
        has = bool(self.folders)
        old = any(f["old"] for f in self.folders)
        self.slm_fix.setEnabled(old)
        if not old:
            self.slm_fix.blockSignals(True); self.slm_fix.setChecked(False); self.slm_fix.blockSignals(False)
        self.table.setRowCount(0)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers if has else
                                   QtWidgets.QAbstractItemView.DoubleClicked
                                   | QtWidgets.QAbstractItemView.EditKeyPressed
                                   | QtWidgets.QAbstractItemView.AnyKeyPressed)
        for w in self.manual_widgets + [self.norm, self.ref, self.dark, self.lamcol, self.intcol]:
            w.setEnabled(not has)
        if not has:
            self.refresh_regions()
            return
        try:
            spectra, warn = self.load_folder_spectra()
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Measurement folder", str(e))
            spectra, warn = [], []
        for sp in spectra:
            f = next(f for f in self.folders if self.group_of(f) == sp.group)
            self.add_row(tm.Row(os.path.join(f["path"], sp.label), sp.theta, sp.P, sp.A), sp.group)
        self.refresh_regions(spectra)
        parts = []
        for f in self.folders:
            th = sorted({sp.theta for sp in spectra if sp.group == self.group_of(f)})
            parts.append(f"{f['group']}: θ = {', '.join(f'{t:+g}°' for t in th)}")
        nd = tm.n_diag_spectra(spectra)
        self.status.showMessage(f"{len(spectra) - nd} crossed/parallel pairs"
                                + (f" + {nd} spectra at 45°" if nd else "") + "; "
                                + "; ".join(parts), 10000)
        if warn:
            self.report.setPlainText("\n".join("! " + w for w in warn))

    # ---------------------------------------------------------- regions
    @staticmethod
    def rkey(group, theta):
        return (group, round(float(theta), 6))

    def current_region_counts(self, spectra=None):
        counts = {}
        if spectra is not None:
            for sp in spectra:
                k = self.rkey(sp.group, sp.theta)
                counts[k] = counts.get(k, 0) + 1
            return counts
        for r in range(self.table.rowCount()):
            try:
                th = float(self.table.item(r, 0).text().replace(",", "."))
            except (AttributeError, ValueError):
                continue
            g = self.table.item(r, 4).text() if self.table.item(r, 4) else ""
            k = self.rkey(g, th)
            counts[k] = counts.get(k, 0) + 1
        return counts

    def refresh_regions(self, spectra=None):
        counts = self.current_region_counts(spectra)
        multi = len({k[0] for k in counts}) > 1
        self.region_list.blockSignals(True)
        self.region_list.clear()
        for k in sorted(counts):
            it = QtWidgets.QListWidgetItem(f"{tm.region_name(k, multi)}   ({counts[k]} spectra)")
            it.setData(QtCore.Qt.UserRole, list(k))
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Unchecked if k in self.excluded else QtCore.Qt.Checked)
            self.region_list.addItem(it)
        self.region_list.blockSignals(False)

    def region_toggled(self, it):
        k = tuple(it.data(QtCore.Qt.UserRole))
        k = self.rkey(*k)
        if it.checkState() == QtCore.Qt.Checked:
            self.excluded.discard(k)
        else:
            self.excluded.add(k)

    def exclude_list(self):
        present = {self.rkey(*self.region_list.item(i).data(QtCore.Qt.UserRole))
                   for i in range(self.region_list.count())}
        return sorted(k for k in self.excluded if k in present)

    # ---------------------------------------------------------- lists
    def remove_rows(self):
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self.refresh_regions()

    def load_list(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Spectrum list", self.qs.value("dir", ""), "CSV (*.csv)")
        if not p:
            return
        try:
            rows = tm.read_manifest(p)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Load list", str(e)); return
        self.table.setRowCount(0)
        for r in rows:
            self.add_row(r)
        self.refresh_regions()

    def save_list(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save spectrum list", self.qs.value("dir", ""), "CSV (*.csv)")
        if p:
            try:
                tm.write_manifest(p, self.rows())
            except ValueError as e:
                QtWidgets.QMessageBox.warning(self, "Save list", str(e))

    def pick(self, edit):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Spectrum", self.qs.value("dir", ""),
            "Spectra (*.csv *.txt *.dat);;All files (*)")
        if p:
            edit.setText(p)

    # ---------------------------------------------------------- fit
    def theta_err(self):
        key = self.theta_err_mode.currentData()
        _, _, val, label = next(m for m in THETA_ERR_MODES if m[0] == key)
        return (self.theta_err_custom.value() if val is None else val), label

    def settings(self):
        mat, name = self.lc.currentData()
        g = self.psi_guess.text().strip()
        te, te_label = self.theta_err()
        return tm.FitSettings(
            dn_func=MATERIALS[mat][name].delta_n, K22=self.k22.value() * 1e-12,
            lam_range=(self.lmin.value(), self.lmax.value()),
            d_range=(self.dmin.value(), self.dmax.value()),
            free_ab=self.free_ab.isChecked(), d_mode=self.d_mode.currentData(),
            share_delta=self.share_delta.isChecked(),
            fit_delta=self.fit_delta.isChecked(),
            delta_fixed=self.delta_fixed.value(),
            psi_rub_guess=float(g.replace(",", ".")) if g else None,
            cell=self.cell.currentData(), assembly_err=self.assembly_err.value(),
            theta_err=te, theta_err_label=te_label,
            exclude=tuple(self.exclude_list()))

    def run_fit(self):
        try:
            s = self.settings()
            if s.d_range[0] >= s.d_range[1] or s.lam_range[0] >= s.lam_range[1]:
                raise ValueError("Check the d and λ ranges.")
            if self.folders:
                self.spectra, self.warn = self.load_folder_spectra()
            else:
                rows = self.rows()
                if not rows:
                    raise ValueError("Add a measurement folder or spectra first.")
                self.spectra, self.warn = tm.build_spectra(
                    rows, self.norm.currentData(), self.lamcol.value() - 1,
                    self.intcol.value() - 1, self.ref.text() or None,
                    self.dark.text() or None)
            if not self.spectra:
                raise ValueError("No usable spectra.\n" + "\n".join(self.warn))
            used = {(sp.group, sp.theta) for sp in self.spectra
                    if not tm.is_excluded((sp.group, sp.theta), s.exclude)}
            if not used:
                raise ValueError("All regions are unticked.")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Fit", str(e)); return
        extra = {}
        if self.syst.isChecked():
            mat, name = self.lc.currentData()
            extra = {n: c.delta_n for n, c in MATERIALS[mat].items() if n != name}
        self.s = s
        self.fit_state = self.state()
        self.btn_fit.setEnabled(False)
        old = getattr(self, "_thread", None)
        if old is not None and old.isRunning():
            old.quit(); old.wait()
        self._thread = QtCore.QThread()
        self.worker = FitWorker(self.spectra, s, extra)
        self.worker.moveToThread(self._thread)
        self._thread.started.connect(self.worker.run)
        self.worker.progress.connect(lambda m: self.status.showMessage(m))
        self.worker.done.connect(self.fit_done)
        self.worker.failed.connect(self.fit_failed)
        self.worker.done.connect(self._thread.quit)
        self.worker.failed.connect(self._thread.quit)
        self._thread.start()

    def fit_failed(self, msg):
        self.btn_fit.setEnabled(True)
        self.status.showMessage("Fit failed.", 5000)
        QtWidgets.QMessageBox.warning(self, "Fit", msg)

    def fit_done(self, res):
        self.btn_fit.setEnabled(True)
        self.btn_out.setEnabled(True)
        self.status.showMessage("Done.", 3000)
        self.result = res
        self.loaded = None
        pp, rfs, jf, pairs, syst = res
        txt = tm.format_report(rfs, jf, pairs, self.s, syst, self.warn, pp.spectra)
        if jf is not None and len(jf.thetas) == 1:
            txt = ("Single region: δ fixed, so W depends on the assembly angle. "
                   "Use ±θ regions for a calibrated W.\n\n" + txt)
        self.report.setPlainText(txt)
        self.plot_range = self.s.lam_range
        self.draw()

    def curves(self):
        """List of dicts (label, group, theta, P, A, lam, T, fit) for plotting/saving."""
        if self.loaded is not None:
            return self.loaded
        pp, rfs, jf, pairs, syst = self.result
        lam_full = [sp.lam_nm for sp in pp.spectra]
        if jf is None:     # uniform cell: free fit only
            fits = tm.model_curves_free(pp, self.s, rfs, lam_full)
        else:
            fits = tm.model_curves(pp, self.s, jf, lam_full)
        return [dict(label=sp.label, group=sp.group, theta=sp.theta, P=sp.P, A=sp.A,
                     lam=sp.lam_nm, T=sp.T, fit=f) for sp, f in zip(pp.spectra, fits)]

    def draw(self):
        cs = self.curves()
        n = len(cs)
        self.fig.clear()
        if not n:
            self.canvas.draw_idle(); return
        ncol = min(4, n)
        nrow = int(np.ceil(n / ncol))
        lo, hi = self.plot_range or (self.lmin.value(), self.lmax.value())
        short = short_names(sorted({c["group"] for c in cs}))
        for k, c in enumerate(cs):
            ax = self.fig.add_subplot(nrow, ncol, k + 1)
            m = (c["lam"] >= lo) & (c["lam"] <= hi)
            ax.plot(c["lam"][m], c["T"][m], ".", ms=1.5, color="0.45")
            ax.plot(c["lam"][m], c["fit"][m], "-", lw=1.0, color="C3")
            tag = short.get(c["group"], "")
            ax.set_title((f"{tag}  " if tag else "")
                         + f"θ={c['theta']:+g}° P={c['P']:g}° A={c['A']:g}°", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.set_ylim(-0.05, 1.05)
        self.canvas.draw_idle()

    # ---------------------------------------------------------- save / load results
    STATE_WIDGETS = ("cell", "assembly_err", "dark_choice", "slm_fix", "lc", "k22", "dmin", "dmax",
                     "lmin", "lmax", "lamcol", "intcol", "norm", "ref", "dark", "free_ab",
                     "d_mode", "fit_delta", "share_delta", "delta_fixed", "theta_err_mode",
                     "theta_err_custom", "psi_guess", "syst")

    def state(self):
        """All settings and inputs (JSON-able), to save with the results."""
        st = {}
        for n in self.STATE_WIDGETS:
            w = getattr(self, n)
            if isinstance(w, QtWidgets.QComboBox):
                st[n] = w.currentData()
            elif isinstance(w, QtWidgets.QCheckBox):
                st[n] = w.isChecked()
            elif isinstance(w, QtWidgets.QLineEdit):
                st[n] = w.text()
            else:
                st[n] = w.value()
        rows = []
        if not self.folders:
            try:
                rows = [[r.path, r.theta, r.P, r.A] for r in self.rows()]
            except ValueError:
                rows = []
        return dict(settings=st,
                    folders=[dict(path=f["path"], group=f["group"]) for f in self.folders],
                    rows=rows, excluded=[list(k) for k in self.exclude_list()])

    def apply_state(self, st):
        for n, v in st.get("settings", {}).items():
            if n not in self.STATE_WIDGETS:
                continue
            w = getattr(self, n)
            w.blockSignals(True)
            if isinstance(w, QtWidgets.QComboBox):
                i = next((i for i in range(w.count()) if w.itemData(i) == v), -1)
                if i >= 0:
                    w.setCurrentIndex(i)
            elif isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QtWidgets.QLineEdit):
                w.setText(str(v))
            else:
                w.setValue(v)
            w.blockSignals(False)
        self.cell_changed()
        self.excluded = {self.rkey(*k) for k in st.get("excluded", [])}
        missing = []
        self.folders = []
        slm = self.slm_fix.isChecked()
        for f in st.get("folders", []):
            if os.path.isdir(f["path"]):
                self.add_folder(f["path"], ask=False)
            else:
                missing.append(f["path"])
        self.slm_fix.blockSignals(True); self.slm_fix.setChecked(slm and self.slm_fix.isEnabled())
        self.slm_fix.blockSignals(False)
        if self.folders:
            self.reload_folders()
        else:
            self.reload_folders()
            self.table.setRowCount(0)
            for p, th, P, A in st.get("rows", []):
                self.add_row(tm.Row(p, th, P, A))
            self.refresh_regions()
        return missing

    def save_results(self):
        if not self.result:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save results (base name)", self.qs.value("dir", ""), "CSV (*.csv)")
        if not p:
            return
        base = os.path.splitext(p)[0]
        cs = self.curves()
        with open(base + ".csv", "w") as f:
            for line in self.report.toPlainText().splitlines():
                f.write("# " + line + "\n")
            f.write("spectrum,theta_deg,P_deg,A_deg,lambda_nm,T_meas,T_fit,folder\n")
            for c in cs:
                for l, t, m in zip(c["lam"], c["T"], c["fit"]):
                    f.write(f"{c['label']},{c['theta']:g},{c['P']:g},{c['A']:g},"
                            f"{l:.3f},{t:.6g},{m:.6g},{c['group']}\n")
        self.fig.savefig(base + ".png", dpi=200)
        pp, rfs, jf, pairs, syst = self.result
        out = dict(app="twist_app", version=RESULTS_VERSION,
                   saved=QtCore.QDateTime.currentDateTime().toString(QtCore.Qt.ISODate),
                   csv=os.path.basename(base + ".csv"), plot_lam_range=list(self.s.lam_range),
                   report=self.report.toPlainText(),
                   results=tm.results_dict(rfs, jf, pairs, self.s),
                   systematics=[list(x) for x in syst], **self.fit_state)
        with open(base + ".json", "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        self.status.showMessage(f"Saved {base}.csv/.png/.json", 5000)

    @staticmethod
    def read_results_csv(path):
        report, data = [], {}
        with open(path) as f:
            header = None
            for line in f:
                if line.startswith("# "):
                    report.append(line[2:].rstrip("\n")); continue
                if line.startswith("#"):
                    report.append(""); continue
                if header is None:
                    header = line.strip().split(","); continue
                v = line.rstrip("\n").split(",")
                r = dict(zip(header, v))
                key = (r["spectrum"], r.get("folder", ""), r["theta_deg"], r["P_deg"], r["A_deg"])
                d = data.setdefault(key, ([], [], []))
                d[0].append(float(r["lambda_nm"]))
                d[1].append(float(r["T_meas"]) if r["T_meas"] not in ("nan", "") else np.nan)
                d[2].append(float(r["T_fit"]) if r["T_fit"] not in ("nan", "") else np.nan)
        cs = [dict(label=k[0], group=k[1], theta=float(k[2]), P=float(k[3]), A=float(k[4]),
                   lam=np.array(v[0]), T=np.array(v[1]), fit=np.array(v[2]))
              for k, v in data.items()]
        return "\n".join(report), cs

    def load_results(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load results", self.qs.value("dir", ""),
                "Results (*.json *.csv);;All files (*)")
        if not path:
            return
        base = os.path.splitext(path)[0]
        meta, notes = None, []
        if os.path.exists(base + ".json"):
            try:
                with open(base + ".json") as f:
                    meta = json.load(f)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Load results", str(e)); return
        csv_path = os.path.join(os.path.dirname(base), meta["csv"]) if meta and meta.get("csv") \
            else base + ".csv"
        try:
            report, cs = self.read_results_csv(csv_path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Load results", f"{csv_path}: {e}"); return
        if meta:
            missing = self.apply_state(meta)
            report = meta.get("report", report)
            self.plot_range = tuple(meta.get("plot_lam_range", (self.lmin.value(), self.lmax.value())))
            if missing:
                notes.append("Measurement folders not found (settings applied, plots from the "
                             "saved CSV): " + "; ".join(missing))
        else:
            self.plot_range = None
            notes.append("No .json next to this CSV (saved by an older version): report and "
                         "plots shown, settings NOT restored.")
        self.qs.setValue("dir", os.path.dirname(path))
        self.loaded = cs
        self.result = None
        self.btn_out.setEnabled(False)
        head = f"=== Loaded results: {os.path.basename(csv_path)}" + \
               (f" (saved {meta.get('saved', '?')})" if meta else "") + " ==="
        self.report.setPlainText("\n".join([head] + ["! " + n for n in notes] + ["", report]))
        self.draw()
        self.status.showMessage("Loaded saved results; press Fit to refit with these settings.", 8000)

    # ---------------------------------------------------------- persistence
    WIDGETS = ("k22", "dmin", "dmax", "lmin", "lmax", "delta_fixed", "assembly_err",
               "theta_err_custom")
    COMBOS = ("d_mode", "theta_err_mode")

    def restore(self):
        for n in self.WIDGETS:
            v = self.qs.value(n)
            if v is not None:
                getattr(self, n).setValue(float(v))
        i = self.qs.value("lc")
        if i is not None and int(i) < self.lc.count():
            self.lc.setCurrentIndex(int(i))
        for n in self.COMBOS:
            v = self.qs.value(n)
            w = getattr(self, n)
            if v is not None and w.findData(v) >= 0:
                w.setCurrentIndex(w.findData(v))

    def closeEvent(self, ev):
        for n in self.WIDGETS:
            self.qs.setValue(n, getattr(self, n).value())
        self.qs.setValue("lc", self.lc.currentIndex())
        for n in self.COMBOS:
            self.qs.setValue(n, getattr(self, n).currentData())
        super().closeEvent(ev)


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.resize(1400, 850)
    w.show()
    for a in sys.argv[1:]:
        if os.path.isdir(a):
            w.add_folder(a)                  # twist_app.py <folder> [<folder> ...]
        elif a.lower().endswith((".json", ".csv")) and os.path.isfile(a):
            w.load_results(a)                # twist_app.py <results.json>
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
