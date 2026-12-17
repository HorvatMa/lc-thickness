# lc_thickness

A Qt GUI that finds the thickness `d` of a planar nematic cell from its spectrum. The cell sits at 45° between crossed (or parallel) polarizers. Works in transmission or reflection.

```
uv run app.py                       # uv project (pyproject.toml, uv.lock, Python 3.12)
```
Without uv: `pip install -r requirements.txt` (PyQt5, numpy, scipy, matplotlib; plus `hidapi` for `twist_acquire.py`).

The repo also contains the **twisted-cell anchoring** apps (see the section at the end).

The full physics write-up (Jones calculus, dispersion and group birefringence, normalization modes, reflection, systematic errors, first results) is in the notes vault: `phd-notes/doc/dynamic-cell/analysis/Cell thickness from crossed-polarizer spectra.md`.

## Model

At normal incidence, a uniform planar cell at 45° between crossed polarizers transmits

    T(λ) = sin²(π Δn(λ) d / λ)          (parallel polarizers: cos²)

(textbook result for a uniaxial retarder; no source is cited here). In **reflection** (epi-illumination, crossed polarizers) the light crosses the layer twice, so Δn·d → 2Δn·d. Front-surface reflections keep their polarization and are blocked by the analyzer.

The fitted model is `T_model = a·sin²(π p Δn(λ) d / λ) + b`, with p = 1 (transmission) or 2 (reflection). The measured T comes from one of three **normalization modes**, where D is the optional dark spectrum:

| Mode | Files | T | Comment |
|---|---|---|---|
| Lamp reference | S (cell), R (lamp) | (S−D)/(R−D) | R taken with parallel polarizers and no cell (in reflection: a mirror) |
| Crossed + parallel pair | S⊥, S∥ (same spot) | (S⊥−D)/(S⊥+S∥−2D) | uses T⊥ + T∥ = 1 for a non-absorbing cell; lamp, spectrometer **and** polarizer spectra cancel. In reflection S∥ also contains the front-surface reflection, so a < 1 (keep a free) |
| No reference | S only | – | uses only the wavelengths of the minima (see below) |

The free parameters `a` and `b` absorb imperfect polarizers, an azimuth that is not exactly 45° (factor sin²2φ), reflections and stray light. The "Amplitude a, offset b" setting has three options:
- **Free**: the default for lamp mode, where a also absorbs intensity changes between sample and reference.
- **Constrained**: the default for pair mode, where physically a ≈ 1 and b ≈ 0. Bounds default to a ∈ [0.8, 1.05], b ∈ [−0.05, 0.1].
- **Fixed**: a = 1, b = 0.

A low fitted amplitude with a large offset usually means d is in the wrong interference order. Free a and b then flatten the model curve to a compromise. With constraints, the wrong order shows up as visibly misplaced fringes.

When "Use first estimate" is ticked, the app also scans 0.5–60 µm and warns if a much better fit lies outside the estimate window.

`d` is found in two steps:

1. A brute-force scan over d. At each d, a and b are solved linearly. The thickness step changes the phase by ≤ 0.03 rad.
2. A nonlinear least-squares refinement starting from the best point of the scan.

The scan is needed because the residual has one local minimum per interference order. The *RMS vs d* plot and the "next-best minimum" line show how well the correct order is singled out.

**No-reference mode.** The zeros of S = L(λ)·sin²(…) do not depend on the lamp spectrum L(λ). The minima are detected (with a minimum prominence setting) and refined with a parabola. Then p·Δn(λ_k)·d/λ_k = q_0 − k is fitted, with integer orders (half-integer for parallel polarizers). Neighbouring minima are assumed to be neighbouring orders. For each q_0, d follows by linear least squares; the q_0 with the smallest residual in the scan range wins. A missed or spurious minimum breaks this, so check the red markers. The method needs ≳ 3 minima, so it suits thick cells; leakage on a sloped background shifts the minima slightly.

Optionally, add a spectrum of the same spot with the other polarizer setting. Its minima get half-integer orders and are fitted together with the first set (shared d, separate q_0). Only positions are used, so the two spectra may have **different intensity scales and tilts**, as with a hand-held spectrometer. In **transmission** both sets are true zeros. In **reflection** the parallel spectrum also contains the front-surface reflection, so its minima are not zeros and are shifted by the spectral slope. There, use the crossed minima alone.

**Hand-held / unstable coupling.** The lamp and pair modes divide spectra taken at different times, so a changing intensity scale or spectral tilt between them distorts T. The minima mode is insensitive to this, as long as the spectrometer records all wavelengths at the same time (array spectrometer).

**Fit range.** Drag in the transmission plot to set the λ fit window: drag inside it to move it, drag its edges to resize it, or drag elsewhere to draw a new one. The λ-range fields follow, and an existing fit is redone automatically. Zoom/pan mode of the toolbar has to be off.

* **Use first estimate** ticked: scan only `d0 ± window`.
* Unticked: scan the full range (default 1–60 µm).

## Δn(λ) data

Each index follows the extended Cauchy model n(λ) = A + B/λ² + C/λ⁴ (λ in µm). The coefficients come from the refractiveindex.info database (`database/data/other/liquid crystals/`), which transcribes these papers:

| LC | Dataset | T | Fit range | Δn(550 nm) |
|---|---|---|---|---|
| E7 | Li et al. 2005 | 25 °C | 450–656 nm | 0.2236 |
| E7 | Tkachenko et al. 2006 | not stated | 532–1700 nm | 0.2224 |
| 5CB | Li et al. 2005 | 25 °C | 450–656 nm | 0.184 |
| 5CB | Tkachenko et al. 2006 | not stated | 532–1700 nm | 0.178 |

The values were not checked against the tables in the papers themselves (no PDFs available). Use "Custom (Cauchy)" to enter your own coefficients; B = C = 0 gives a constant Δn.

**Accuracy.** The fit really measures the retardation Γ = Δn·d, so d ∝ 1/Δn. The GUI refits the same data with every dataset of the selected LC to show the systematic spread. Δn also depends on temperature.

### References
- J. Li, C.-H. Wen, S. Gauza, R. Lu, S.-T. Wu (2005). Refractive indices of liquid crystals for display applications. *J. Display Technol.* 1, 51–61. doi:10.1109/JDT.2005.853357
- V. Tkachenko, G. Abbate, A. Marino, F. Vita, M. Giocondo, A. Mazzulla, F. Ciuchi, L. De Stefano (2006). Nematic liquid crystal optical dispersion in the visible-near infrared range. *Mol. Cryst. Liq. Cryst.* 454, 263–271. doi:10.1080/15421400600655816

## Input files

The loader accepts CSV/TXT with `,` `;` tab or whitespace delimiters and decimal commas. Non-numeric header lines are skipped. The λ and intensity columns can be chosen (1-based). Wavelengths in µm or m are converted to nm. The reference is interpolated onto the sample grid. Wavelengths where the reference falls below the "min. reference" fraction of its maximum are ignored.

*Save results…* writes `<name>.csv` (λ, T_meas, T_fit, with the fit report in the header) and `<name>.png`.

## Files
- `app.py`: GUI
- `model.py`: loading, normalization, scan + fit
- `dispersion.py`: Cauchy coefficients and references
- `twist_acquire.py`, `twist_app.py`, `twist_model.py`, `twist_demo.py`: twisted-cell anchoring (below)

## Twisted-cell anchoring W (BY plate + rubbed plate)

Measures the azimuthal anchoring W of a patterned (photoaligned) plate in a twisted cell whose other plate is rubbed (strong). Regions with the BY easy axis at θ = +80° and −80° from the rubbing cancel the pattern-vs-rubbing assembly offset δ. Physics, conventions and protocol: `phd-notes/doc/dynamic-cell/analysis/Anchoring strength from twisted-cell spectra.md`.

```
uv run twist_acquire.py [--simulate]     # guided acquisition (ASEQ LR2 spectrometer, rotation stage)
uv run twist_app.py [folder ...]         # fit (or: twist_app.py results.json)
uv run twist_demo.py --check             # closed-form Jones matrix vs stepwise product
```

- **Acquisition** needs the [aseq-spectrometer](https://github.com/HorvatMa/aseq-spectrometer) repo next to this one (`aseq_spectrometer` or `aseq-spectrometer`) or `ASEQ_DIR` set. The app prompts for each region, stage angle ρ and crossed/parallel setting, sets the exposure (auto ladder 0.5, 1, 2, 5, … ms up to the GUI maximum, or manual ⊥/∥), acquires and saves to `<date>_<sample>/` with `measurement.json`. Darks are taken at the start for every ladder exposure and at the end only for the exposures actually used. Click a step to redo it; *Resume folder…* continues a run. *Order* sets the step sequence: crossed + parallel at each ρ (default), or per region all ρ crossed, then the analyzer switched once and all ρ parallel (return to each ρ from the same side, because of stage backlash). It is stored as `order` in `measurement.json`, and the analysis is the same for both. *Cell = Uniform* is for cells without a pattern (e.g. two rubbed plates assembled at θ = 90°). You give one twist angle θ (the assembly angle), and `twist_app` then reports W per plate from the twist deficit θ − |Φ| (equal plates; W = 2K₂₂|Φ|/(d sin(θ − |Φ|))), with an assembly-angle uncertainty set in the GUI. If the deficit is smaller than that uncertainty it gives a lower bound on W. In `twist_app`, *Dark (folder)* chooses which dark spectra are subtracted: the mean of start and end (default), or only the start or the end one (e.g. if one was taken with the lamp not fully blocked). *Generate pattern* writes the BY **easy axis** as the SLM value (wrapped into [90°, 270°)); the SLM writing program adds the +90° to the exposure polarization itself. Patterns and `measurement.json` record this as `slm_value: "easy_axis"`. Patterned folders measured before 25. 11. 2026 lack the field: their easy axes are θ ∓ 90° (+80 → −10, −80 → +10), and `twist_app` asks whether to fit with the corrected θ (*Old pattern* checkbox; answer No for LED-exposed cells). Tests: `uv run python tests/test_slm_convention.py`.
- **Several folders, region selection, pattern-angle uncertainty (`twist_app`):** *Add folder…* can be used repeatedly to fit several measurement folders together (e.g. a ±60° and a ±80° run on the same plate). W is shared; ψ_rub is fitted per folder (each run is a separate mounting); δ is shared (*Same δ in all folders*, same patterned plate; untick for different cells: then one δ per folder with ≥ 2 regions); *Cell thickness d*: one per folder (default), shared, or per region. The *Regions* list has a tick box per (folder, θ): untick a region to leave it out (defects, spot at a region boundary). A ±θ pair is not needed in every folder: an unpaired region (e.g. +80 alone) is fitted with δ from the other folders. *Pattern angle σ_θ* is the uncertainty of the written angle of each region: fit-limited (0), live-corrected SLM, conservative (0.6°, RMS after the camera live correction, `SLM_photopatterning/docs/LIVE_CORRECTION.md`), uncorrected SLM (2.0°) or custom. It enters the joint fit as a Gaussian prior on each region's angle θ_k + ε_k, so δ and W carry the pattern error; the report gives the fitted ε_k (and warns if one is > 2σ_θ), and W as a profile interval over log W (Δχ² = 1 and 4), or a 2σ lower bound if the lag is not resolved. The ±θ cross-check uses σ_Δ = ½√(σ_Φ+² + σ_Φ−² + 2σ_θ²) and reports W_max, the largest W the pair can resolve (Δ = 2σ_Δ). *Save results…* writes `<name>.csv` (data + fit, with a `folder` column), `.png` and `.json` (all settings, folders, unticked regions, report and fit numbers); *Load results…* (or `uv run twist_app.py <name>.json`) shows them again with all settings applied, without refitting (*Fit* refits with them). Scripts: `tm.load_measurement(folder, group=...)`, `FitSettings(d_mode=..., share_delta=..., theta_err=..., exclude=[(group, θ)])`. Tests: `uv run python tests/test_multi.py`, `tests/test_app_results.py`.
- **45° analyzer (optional):** *45° analyzer* adds a third spectrum at every ρ with the analyzer at A_diag = +45° or −45° (*45° sense*: +45° means turned from parallel in the same sense as θ; stored as `analyzer_45`, `A_diag_lab_deg`, files `R<θ>_rho<ρ>_diag.txt`, own manual exposure). `twist_app` normalizes it with the crossed + parallel sum at the same ρ, T₄₅ = S₄₅/(S⊥ + S∥), and fits it together with the crossed spectra (file mode: a 45° file is normalized by a crossed/parallel pair at the same θ and P). Why: crossed spectra near a 90° twist barely depend on Φ, so ψ_rub and ψ_BY are correlated (ρ ≈ −0.55); and by reciprocity, swapping the plates (ψ_BY, ψ_rub) → (ψ_rub − 90°, ψ_BY − 90°), Φ → −Φ, gives identical crossed/parallel spectra, so the twist sense is not measured. The 45° spectra remove the correlation (σ(Φ) about 3× smaller) and break the swap, so the twist sense is fitted. See `phd-notes/doc/reports/2026-12-16 Anchoring fit - symbols and procedure.md` §9. Tests: `uv run python tests/test_diag.py`.
- **Angles:** the polarizer is the lab zero (analyzer 90° crossed, 0° parallel, ±45° for the 45° option). A stage rotation ρ is stored as P = −sρ, A = A_lab − sρ, where s = ±1 is the stage sense relative to θ.
- **Fit:** dark subtraction, division by exposure and ⊥/∥ pairing (T = S⊥/(S⊥+S∥)) come from the folder. The app first fits each region freely (d, ψ_rub, twist Φ), then does a joint Jones + Rapini–Papoular fit (d, ψ_rub, δ, W) with an analytic ±θ cross-check. ψ_rub is defined only mod 90° (T is even in Δn). Patterned regions may have |θ| up to 90° (e.g. a BY plate at 90° to the rubbing; `twist_acquire` only refuses two regions with the same easy axis, such as +90° and −90°). For |θ| ≥ 85° the twist sense is not set by the pattern: the joint fit tries both senses (short way, or long way with |S| = 90° + |δ|). A single 90° region gives equal fits for both senses (mirrored director field), so the short way is taken and the other sense's W is listed in the report. With δ fixed the two differ only through |S| = 90° ± δ. Tests: `uv run python tests/test_ninety.py`.
