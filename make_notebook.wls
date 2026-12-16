#!/usr/bin/env wolframscript
(* Builds twist_anchoring_derivation.nb: a readable, already evaluated derivation
   of the twisted-cell anchoring fit equations (lc_thickness/twist_model.py).
   Each "In" cell is evaluated here in the kernel and its result stored as the
   Output cell, so no front end is needed. Run:
       wolframscript -file make_notebook.wls [output.nb]                       *)

(* wolframscript reads this file as Latin-1: re-decode strings as UTF-8 *)
fix[s_String] := FromCharacterCode[ToCharacterCode[s], "UTF-8"];

out = If[Length[$ScriptCommandLine] > 1, $ScriptCommandLine[[2]],
   FileNameJoin[{DirectoryName[$InputFileName], "twist_anchoring_derivation.nb"}]];

nbSpec = {
{"Title", "Twisted-cell anchoring measurement: derivation of the fit equations"},
{"Text", "This notebook derives, step by step, every equation used by the anchoring fit in lc_thickness/twist_model.py, and checks each result against the code. Symbols and the fit procedure are described in doc/reports/2026-12-16 Anchoring fit - symbols and procedure.md; the physics background is in the analysis note \"Anchoring strength from twisted-cell spectra\"."},
{"Text", "Cell: light enters through the patterned BY plate (z = 0), crosses the LC layer of thickness d and leaves through the rubbed plate (z = d). Planar alignment, zero pretilt, normal incidence. All angles are lab angles measured in one common rotation sense."},
{"Text", "The notebook has five parts: (1) light in a twisted slab, (2) what the spectra can and cannot tell, (3) anchoring with one weak plate, (4) why two regions ±θ are used, (5) the uniform cell with two equal plates. Part 6 lists which equation is used where in the code. All outputs are already evaluated; Evaluation → Evaluate Notebook recomputes them."},

{"Section", "0. Definitions"},
{"Text", "R(α) rotates a vector by α. J is the generator of rotations (dR/dα = R·J), and σz is the Pauli matrix that gives opposite phases to the two polarizations along and across the director."},
{"In", "R[α_] := {{Cos[α], -Sin[α]}, {Sin[α], Cos[α]}};
J = {{0, -1}, {1, 0}};
σz = {{1, 0}, {0, -1}};
id = IdentityMatrix[2];
pvec[α_] := {Cos[α], Sin[α]};   (* unit vector along a polarizer at angle α *)
{Simplify[D[R[α], α] == R[α].J], Simplify[R[α].R[-α] == id], σz.J == -J.σz}"},
{"Text", "All three are True: dR/dα = R·J, R(α)R(−α) = 1, and σz anticommutes with J (used in 1.3)."},

{"Section", "1. Light in a uniformly twisted slab"},
{"Subsection", "1.1 One thin layer"},
{"Text", "A thin layer of thickness h with its director at lab angle ψ is a wave plate. In the director frame the two eigenpolarizations get the phases −g h and +g h, with g = π Δn / λ (the common phase is dropped, because it does not change any intensity). In the lab frame its Jones matrix is R(ψ)·diag(e^(−igh), e^(igh))·R(−ψ). To first order in h:"},
{"In", "layer[ψ_, h_] := R[ψ].DiagonalMatrix[{Exp[-I g h], Exp[I g h]}].R[-ψ];
Simplify[Normal[Series[layer[ψ, h], {h, 0, 1}]] == id - I g h R[ψ].σz.R[-ψ]]"},
{"Text", "So E(z + h) = (1 − i g h R(ψ)σz R(−ψ)) E(z): the field obeys the differential equation  dE/dz = −i g R(ψ(z)) σz R(−ψ(z)) E.  This is the same layer as in twist_model.transmission_stepwise."},

{"Subsection", "1.2 Going into the frame that rotates with the director"},
{"Text", "The twist is uniform, ψ(z) = ψBY + Φ z/d with Φ = ψrub − ψBY (this is derived in part 3). Write the field as E(z) = R(ψ(z))·u(z): u is the field in the local director frame. Insert this into the equation of 1.1 and solve for u′:"},
{"In", "ψz = ψBY + Φ z/d;
Ef = R[ψz].{u1[z], u2[z]};
sol = First@Solve[Thread[D[Ef, z] == -I g R[ψz].σz.R[-ψz].Ef], {u1'[z], u2'[z]}];
Simplify[{u1'[z], u2'[z]} /. sol] // MatrixForm"},
{"Text", "This is u′ = (Ω/d)·u with a constant matrix Ω, where Γ = 2 g d = 2π Δn d/λ is the total retardation of the layer:"},
{"In", "Ω = -I (Γ/2) σz - Φ J;
Ω // MatrixForm"},
{"In", "Simplify[({u1'[z], u2'[z]} /. sol) == (Ω/d).{u1[z], u2[z]} /. g -> Γ/(2 d)]"},
{"Text", "Ω does not depend on z: in the rotating frame the twisted medium looks uniform, with the twist appearing as the off-diagonal ±Φ. So the solution is simply u(d) = exp(Ω)·u(0)."},

{"Subsection", "1.3 The exponential exp(Ω)"},
{"Text", "Because σz and J anticommute, the cross terms cancel in Ω², and Ω² is a multiple of the identity:"},
{"In", "Simplify[Ω.Ω] // MatrixForm"},
{"Text", "So Ω² = −X²·1 with X = √(Φ² + Γ²/4). Then Ω^(2n) = (−X²)^n, Ω^(2n+1) = (−X²)^n Ω, and the exponential series splits into a cosine and a sine series:  exp(Ω) = cos X · 1 + (sin X / X)·Ω."},
{"In", "X = Sqrt[Φ^2 + Γ^2/4];
M = Cos[X] id + Sin[X]/X Ω;
TraditionalForm[MatrixForm[M]]"},
{"Text", "This is the closed form in the twist_model.py docstring. Two independent checks: M(s) = cos(sX) + sin(sX)/X·Ω solves dM/ds = Ω·M with M(0) = 1 (so M(1) = exp(Ω)), and Mathematica's own MatrixExp gives the same numbers:"},
{"In", "Ms = Cos[s X] id + Sin[s X]/X Ω;
{Simplify[D[Ms, s] - Ω.Ms] == {{0, 0}, {0, 0}}, (Ms /. s -> 0) == id,
 Chop[MatrixExp[Ω /. {Φ -> 1.3, Γ -> 40.}] - (M /. {Φ -> 1.3, Γ -> 40.})]}"},

{"Subsection", "1.4 Back to the lab frame: the transmission"},
{"Text", "E(0) = R(ψBY)·u(0) and E(d) = R(ψrub)·u(d), so the Jones matrix of the cell is R(ψrub)·M·R(−ψBY). With a polarizer at P and an analyzer at A (transmission axes), the transmitted intensity is T = |â · R(ψrub) M R(−ψBY) p̂|²:"},
{"In", "amp[ψb_, ψr_, Γv_, P_, A_] := pvec[A].R[ψr].(M /. {Φ -> ψr - ψb, Γ -> Γv}).R[-ψb].pvec[P];
T[ψb_, ψr_, Γv_, P_, A_] := Abs[amp[ψb, ψr, Γv, P, A]]^2;"},
{"Text", "The same definition in mathematical notation, first as the matrix product, then written out component by component (this is exactly what twist_model.transmission evaluates; m22 = conj(m11) for real Φ and Γ):"},
{"In", "TraditionalForm[HoldForm[T[Subscript[ψ, \"BY\"], Subscript[ψ, \"rub\"], Γ, P, A] == Abs[OverHat[a] . R[Subscript[ψ, \"rub\"]] . M . R[-Subscript[ψ, \"BY\"]] . OverHat[p]]^2]]"},
{"In", "Column[{
  TraditionalForm[HoldForm[T == Abs[Cos[A - Subscript[ψ, \"rub\"]] (Subscript[m, 11] Cos[P - Subscript[ψ, \"BY\"]] + Subscript[m, 12] Sin[P - Subscript[ψ, \"BY\"]]) + Sin[A - Subscript[ψ, \"rub\"]] (Conjugate[Subscript[m, 11]] Sin[P - Subscript[ψ, \"BY\"]] - Subscript[m, 12] Cos[P - Subscript[ψ, \"BY\"]])]^2]],
  TraditionalForm[HoldForm[Subscript[m, 11] == Cos[X] - I Γ/2 Sin[X]/X]],
  TraditionalForm[HoldForm[Subscript[m, 12] == Φ Sin[X]/X]],
  TraditionalForm[HoldForm[X == Sqrt[Φ^2 + Γ^2/4]]],
  TraditionalForm[HoldForm[Φ == Subscript[ψ, \"rub\"] - Subscript[ψ, \"BY\"]]],
  TraditionalForm[HoldForm[Γ == 2 π Δn d/λ]]}, Spacings -> 1]"},
{"Text", "Check against a brute-force product of 4000 thin layers (1.1), for an E7-like cell: Δn = 0.2, d = 20 µm, λ = 0.6 µm, so Γ ≈ 42 rad, and a twist of 78°. The difference is the discretization error of the layer product:"},
{"In", "stepwise[ψb_, ψr_, Γv_, n_] := Fold[#2.#1 &, id,
   Table[layer[ψb + (ψr - ψb) (i - 1/2)/n, Γv/(2 n)] /. g -> 1, {i, n}]];
Γ0 = N[2 π 0.2 20/0.6];
Max@Abs[stepwise[78. Degree, 0., Γ0, 4000] - R[0.].(M /. {Φ -> -78. Degree, Γ -> Γ0}).R[-78. Degree]]"},
{"Text", "Check that the formula as coded in twist_model.transmission (written out component by component, with conj(m11) for m22) gives the same T, for 30 random angle and retardation values:"},
{"In", "Tcode[ψb_, ψr_, Γv_, P_, A_] := Module[{φ = ψr - ψb, x, sx, m11, m12, pl, pt, al, at, ol, ot},
   x = Sqrt[φ^2 + (Γv/2)^2]; sx = Sin[x]/x;          (* X, sin X / X *)
   m11 = Cos[x] - I (Γv/2) sx; m12 = φ sx;
   pl = Cos[P - ψb]; pt = Sin[P - ψb];               (* polarizer in the entrance director frame *)
   al = Cos[A - ψr]; at = Sin[A - ψr];               (* analyzer in the exit director frame *)
   ol = m11 pl + m12 pt; ot = -m12 pl + Conjugate[m11] pt;
   Abs[al ol + at ot]^2];
SeedRandom[1]; args = Table[RandomReal[{-3, 3}, 5] {1, 1, 15, 1, 1}, {30}];
Max[Abs[(Tcode @@@ args) - (T @@@ args)]]"},
{"Text", "Interactive spectra: move the sliders to change the thickness d and the director angles ψrub and ψBY (twist Φ = ψrub − ψBY). Fixed: E7 dispersion Δn(λ) of Li 2005 (as in the fit), crossed polarizers, and three sample rotations P = 0°, 22.5°, 45° with A = P + 90°. The curves use Tcode, i.e. the formula of the code. If the plot does not appear, click \"Enable Dynamic\" at the top of the notebook."},
{"In", "ΔnE7[lum_] := (1.6933 + 0.0078/lum^2 + 0.0028/lum^4) - (1.4990 + 0.0072/lum^2 + 0.0003/lum^4);   (* Li 2005, λ in µm, as in dispersion.py *)
Tλ[λnm_?NumericQ, ψb_, ψr_, d_, e7_, dn_, P_, crossed_] := Tcode[ψb Degree, ψr Degree,
   2 π If[e7, ΔnE7[λnm/1000.], dn] d/(λnm/1000.), P Degree, (P + If[crossed, 90, 0]) Degree];
Manipulate[
 Plot[{Tλ[λ, ψb, ψr, d, True, 0, 0, True], Tλ[λ, ψb, ψr, d, True, 0, 22.5, True], Tλ[λ, ψb, ψr, d, True, 0, 45, True]},
  {λ, 480, 700}, PlotRange -> {0, 1}, Frame -> True, ImageSize -> 500,
  FrameLabel -> {\"λ (nm)\", \"T (crossed, A = P + 90°)\"},
  PlotLabel -> StringForm[\"twist Φ = ψrub − ψBY = ``°\", ψr - ψb],
  PlotLegends -> {\"P = 0°\", \"P = 22.5°\", \"P = 45°\"}],
 {{d, 10, \"d (µm)\"}, 1, 40, Appearance -> \"Labeled\"},
 {{ψr, 0, \"ψrub (°)\"}, -90, 90, Appearance -> \"Labeled\"},
 {{ψb, 80, \"ψBY (°)\"}, -90, 90, Appearance -> \"Labeled\"},
 SaveDefinitions -> True]"},
{"Text", "Things to try: set ψBY = ψrub (no twist) and see the ordinary wave-plate fringes; increase d and see the crossed spectra at P = 0° flatten (waveguiding: the polarization follows the twist); change the twist by 1–2° and see how little the spectra move, which is why several rotations are fitted together."},

{"Section", "2. What the spectra can and cannot tell"},
{"Subsection", "2.1 The cell is lossless: normalization without a lamp spectrum"},
{"Text", "M is unitary (M†M = 1), because the layer only changes phases:"},
{"In", "Simplify[ComplexExpand[ConjugateTranspose[M].M]] // MatrixForm"},
{"Text", "Hence the light leaving through an analyzer at A and through one at A + 90° adds up to all the light: T(P, A) + T(P, A + 90°) = 1 for every wavelength. Numerically, for 5 random cases:"},
{"In", "Table[With[{a = args[[k]]}, T @@ a + T @@ (a + {0, 0, 0, 0, π/2})], {k, 5}]"},
{"Text", "So with the lamp spectrum L(λ): S⊥ = L·T and S∥ = L·(1 − T), and T = S⊥/(S⊥ + S∥) does not need L. This is the normalization used for measurement folders (crossed + parallel at each ρ)."},

{"Subsection", "2.2 The director and its normal look the same: ψrub only mod 90°"},
{"Text", "Changing the sign of Γ gives the complex conjugate of M (for real angles); the amplitude is only conjugated, so T is even in Γ:"},
{"In", "Simplify[ComplexExpand[Conjugate[M]] == (M /. Γ -> -Γ)]"},
{"Text", "Rotating the whole director field by 90° swaps the fast and slow axes, which is the same as Γ → −Γ. So T is unchanged (numerically, 30 random cases):"},
{"In", "Max[Abs[(T @@@ args) - (T @@@ (args + Table[{π/2, π/2, 0, 0, 0}, {30}]))]]"},
{"Text", "The fit therefore gets ψrub only modulo 90°. This does not affect Φ or W, but averages of ψrub over regions must use period 90°."},

{"Subsection", "2.3 Rotating the sample = rotating the polarizers the other way"},
{"Text", "Rotating the cell by ρ adds ρ to both director angles. This gives the same T as leaving the cell and rotating polarizer and analyzer by −ρ:"},
{"In", "SeedRandom[2]; Max@Table[With[{a = RandomReal[{-3, 3}, 5] {1, 1, 15, 1, 1}, ρ = RandomReal[{-3, 3}]},
   Abs[T[a[[1]] + ρ, a[[2]] + ρ, a[[3]], a[[4]], a[[5]]] - T[a[[1]], a[[2]], a[[3]], a[[4]] - ρ, a[[5]] - ρ]]], {30}]"},
{"Text", "This is why twist_acquire stores P = −s·ρ and A = A_lab − s·ρ (polarizer fixed at 0°, analyzer at 90° crossed or 0° parallel, s = ±1 the stage sense)."},

{"Subsection", "2.4 A mirror image gives the same spectra"},
{"Text", "Changing the sign of all angles (ψBY, ψrub, P, A) leaves T unchanged. So only the relative rotation sense of θ and of P, A matters; if they disagree, the fitted twist just has the wrong sign (the app warns)."},
{"In", "Max[Abs[(T @@@ args) - (T @@@ (args*Table[{-1, -1, 1, -1, -1}, {30}]))]]"},

{"Section", "3. Anchoring: weak BY plate, strong rubbed plate"},
{"Subsection", "3.1 Free energy and the director profile"},
{"Text", "Free energy per unit area: the Frank twist energy of the bulk (planar, no pretilt, so only twist) plus a Rapini–Papoular surface energy ½ W sin²(ψ(0) − e) at the BY plate, where e is the BY easy axis. The rubbed plate is taken as infinitely strong: ψ(d) = ψrub. The Euler–Lagrange equation of the bulk term:"},
{"In", "Needs[\"VariationalMethods`\"];
EulerEquations[K22/2 ψ'[z]^2, ψ[z], z]"},
{"In", "DSolve[{ψ''[z] == 0, ψ[0] == ψ0, ψ[d] == ψrub}, ψ[z], z]"},
{"Text", "The twist is linear in z (uniform twist), as assumed in part 1. Only the angle ψ0 at the BY plate is left free; it is set by the balance between bulk and surface."},

{"Subsection", "3.2 The torque balance"},
{"Text", "Take the rubbing direction as 0 and the BY easy axis at the angle S > 0 (the set twist, S = θ + δ). The director at the BY plate lags behind its easy axis by Δ towards the rubbing: ψ0 = S − Δ. The twist is then |Φ| = S − Δ, and the energy as a function of the lag is:"},
{"In", "prof = ψ0 (1 - z/d);
F = Simplify[Integrate[K22/2 D[prof, z]^2, {z, 0, d}] + W/2 Sin[ψ0 - S]^2 /. ψ0 -> S - Δ];
TraditionalForm[F]"},
{"Text", "The equilibrium lag minimizes F, dF/dΔ = 0:"},
{"In", "TraditionalForm[Simplify[D[F, Δ]]]"},
{"Text", "That is the torque balance at the BY plate: the elastic torque of the twisted bulk, K22 (S − Δ)/d, equals the anchoring torque (W/2) sin 2Δ."},
{"In", "balance = K22 (S - Δ)/d == W/2 Sin[2 Δ];
Simplify[D[F, Δ] + (K22 (S - Δ)/d - W/2 Sin[2 Δ])]"},
{"Text", "(0 means dF/dΔ = 0 is exactly this balance. This is the equation solved by twist_model.lag.) The same equation follows from the boundary condition at z = 0, K22 ψ′(0) = ∂/∂ψ0 [½ W sin²(ψ0 − S)]:"},
{"In", "Simplify[((K22 D[prof, z] /. z -> 0) - W/2 Sin[2 (ψ0 - S)] /. ψ0 -> S - Δ) + (K22 (S - Δ)/d - W/2 Sin[2 Δ])]"},
{"Text", "Stability: the second derivative must be positive."},
{"In", "TraditionalForm[Simplify[D[F, {Δ, 2}]]]"},
{"Text", "For strong anchoring (large W) this is positive at small Δ. Going from W = ∞ (Δ = 0) to finite W, the physical root is the one connected to Δ = 0, i.e. the smallest root in [0, S]; twist_model.lag takes exactly that root. The energy depends on S only through |S| (a mirrored cell has the same energy), so the lag is one function Λ(|S|); the code writes ψBY = ψrub + sign(S)(|S| − Δ) and Φ = −sign(S)(|S| − Δ)."},

{"Subsection", "3.3 Solving for W, and the small-lag limit"},
{"In", "Wsol = First@Solve[balance, W];
TraditionalForm[W == (W /. Wsol)]"},
{"Text", "With S − Δ = |Φ| (the twist the spectra measure): W = 2 K22 |Φ| / (d sin 2Δ). This is twist_model.W_from_twist. Inverting the balance exactly, with the extrapolation length b = K22/W, gives Δ = ½ arcsin(2 b |Φ| / d). For small lags:"},
{"In", "Series[ArcSin[2 b Φabs/d]/2, {b, 0, 3}]"},
{"Text", "So Δ ≈ |Φ| b/d and W ≈ K22 |Φ| / (d Δ): the lag measures b/d. Only b is fixed by the optics; W follows from it with the assumed K22 (6.2 pN for E7)."},

{"Subsection", "3.4 How big is the lag?"},
{"Text", "The lag as computed by the code (smallest root of the balance, set twist 80°, K22 = 6.2 pN), against W for three thicknesses. The dynamic cell needs W ≳ 1e-5 J/m²."},
{"In", "K22v = 6.2*^-12;
lagDeg[Sdeg_?NumericQ, Wv_?NumericQ, dum_?NumericQ] := Module[{k = K22v/(dum 10^-6), s = Sdeg Degree, f, grid, vals, i, x},
   f[x_] := k (s - x) - Wv/2 Sin[2 x];
   grid = Subdivide[0., s, 400]; vals = f /@ grid;
   i = First@FirstPosition[Rest[vals], v_ /; v <= 0, {None}];
   If[i === None, Sdeg,                       (* no sign change: no twist kept, as in the code *)
    (x /. FindRoot[f[x], {x, grid[[i]], grid[[i + 1]]}, Method -> \"Brent\"])/Degree]];
LogLinearPlot[{lagDeg[80, w, 5], lagDeg[80, w, 10], lagDeg[80, w, 20]}, {w, 10^-7, 10^-3},
 Frame -> True, FrameLabel -> {\"W (J/m²)\", \"lag Δ (°)\"}, PlotRange -> {0, 80},
 PlotLegends -> {\"d = 5 µm\", \"d = 10 µm\", \"d = 20 µm\"}, ImageSize -> 450]"},
{"Text", "The same as a table (rows d = 5, 10, 20 µm; columns W = 1e-4, 3e-5, 1e-5, 3e-6, 1e-6 J/m²). It reproduces table §3.1 of the analysis note:"},
{"In", "TableForm[Table[NumberForm[lagDeg[80, w, dd], 3], {dd, {5, 10, 20}}, {w, {1*^-4, 3*^-5, 1*^-5, 3*^-6, 1*^-6}}],
 TableHeadings -> {{\"5 µm\", \"10 µm\", \"20 µm\"}, {\"1e-4\", \"3e-5\", \"1e-5\", \"3e-6\", \"1e-6\"}}]"},
{"Text", "Interactive spectra with the anchoring model: instead of the director angles, set the pattern angle θ (BY easy axis vs rubbing), the pattern offset δ and the anchoring W. The lag Δ and the twist Φ follow from the torque balance of 3.2 (K22 = 6.2 pN, E7 dispersion), exactly as in the joint fit. Lower W and watch the twist drop and the spectra change; compare θ = +80° with θ = −80°."},
{"In", "Manipulate[
 With[{S = Mod[θ + δ + 90, 180] - 90},                    (* set twist, short way *)
  With[{Δl = If[Abs[S] < 10^-6, 0., lagDeg[Abs[S], 10.^logW, d]]},
   With[{ψb = ψr + Sign[S] (Abs[S] - Δl)},                (* director at the BY plate *)
    Plot[{Tλ[λ, ψb, ψr, d, True, 0, 0, crossed], Tλ[λ, ψb, ψr, d, True, 0, 22.5, crossed], Tλ[λ, ψb, ψr, d, True, 0, 45, crossed]},
     {λ, 480, 700}, PlotRange -> {0, 1}, Frame -> True, ImageSize -> 500,
     FrameLabel -> {\"λ (nm)\", If[crossed, \"T (crossed, A = P + 90°)\", \"T (parallel, A = P)\"]},
     PlotLabel -> StringForm[\"lag Δ = ``°,   twist Φ = ``°,   b = K22/W = `` µm\",
       NumberForm[Δl, 3], NumberForm[ψr - ψb, 4], NumberForm[K22v/10.^logW 10^6, 3]],
     PlotLegends -> {\"P = 0°\", \"P = 22.5°\", \"P = 45°\"}]]]],
 {{θ, 80, \"θ pattern (°)\"}, -90, 90, Appearance -> \"Labeled\"},
 {{δ, 0, \"δ offset (°)\"}, -5, 5, Appearance -> \"Labeled\"},
 {{logW, -5, \"log10 W (J/m²)\"}, -7, -3, Appearance -> \"Labeled\"},
 {{d, 10, \"d (µm)\"}, 1, 40, Appearance -> \"Labeled\"},
 {{ψr, 0, \"ψrub (°)\"}, -90, 90, Appearance -> \"Labeled\"},
 {{crossed, True, \"crossed (else parallel)\"}, {True, False}},
 SaveDefinitions -> True]"},

{"Section", "4. Why two regions ±θ: the unknown pattern offset δ"},
{"Subsection", "4.1 One region: δ biases W"},
{"Text", "The whole pattern can be rotated against the rubbing by an unknown assembly offset δ, so the set twist is S = θ + δ, not θ. Example from the analysis note: θ = 80°, δ = +1°, W = 9e-6 J/m², d = 20 µm. Real lag and measured twist:"},
{"In", "lagTrue = lagDeg[81, 9*^-6, 20];
{lagTrue, 81 - lagTrue}"},
{"Text", "If one assumes δ = 0, the apparent lag is 80° − |Φ| and the W from 3.3 comes out 60 % too high:"},
{"In", "With[{φ = 81 - lagTrue, Δa = 80 - (81 - lagTrue)}, 2 K22v φ Degree/(20*^-6 Sin[2 Δa Degree])]"},

{"Subsection", "4.2 Two regions +θ and −θ"},
{"Text", "Region +θ has |S+| = θ + δ, region −θ has |S−| = θ − δ (θ > 0). Each twists by |Φ±| = |S±| − Λ(|S±|), with Λ the lag function of part 3. Average and difference of the two measured twists:"},
{"In", "Φp = (θ + δ) - Λ[θ + δ];
Φm = (θ - δ) - Λ[θ - δ];
{Normal@Series[θ - (Φp + Φm)/2, {δ, 0, 3}], Normal@Series[(Φp - Φm)/2, {δ, 0, 3}]} // TraditionalForm"},
{"Text", "So the lag estimate Δpair = θ − (|Φ+| + |Φ−|)/2 = Λ(θ) + O(δ²) does not depend on δ to first order, and δpair = (|Φ+| − |Φ−|)/2 = δ (1 − Λ′(θ)) + O(δ³). The slope Λ′ follows by differentiating the balance implicitly:"},
{"In", "TraditionalForm[Simplify[Λ'[S] /. First@Solve[D[K22 (S - Λ[S])/d - W/2 Sin[2 Λ[S]], S] == 0, Λ'[S]]]]"},
{"Text", "For strong anchoring Λ′ ≈ (K22/d)/W = b/d ≪ 1, so δpair is a few per cent smaller than δ. This does not affect W. In the example:"},
{"In", "With[{φp = 81 - lagDeg[81, 9*^-6, 20], φm = 79 - lagDeg[79, 9*^-6, 20]},
 With[{Δp = 80 - (φp + φm)/2},
  {\"Δpair\" -> Δp, \"δpair\" -> (φp - φm)/2,
   \"W from pair\" -> 2 K22v (φp + φm)/2 Degree/(20*^-6 Sin[2 Δp Degree])}]]"},
{"Text", "The pair recovers W = 9.0e-6 J/m² (the true value), and δpair = 0.967° for the true 1°. These are the formulas of twist_model.pair_estimate (the joint fit instead fits δ and W directly with the full model)."},

{"Section", "5. Uniform cell: two equal plates"},
{"Text", "A cell without a pattern (two rubbed plates, or a commercial cell) assembled with its easy axes at the angle S. Both plates have the same W and lag by Δ1 and Δ2 towards each other, so the twist is |Φ| = S − Δ1 − Δ2. The energy and its two stationarity conditions:"},
{"In", "F2 = K22 (S - Δ1 - Δ2)^2/(2 d) + W/2 Sin[Δ1]^2 + W/2 Sin[Δ2]^2;
TraditionalForm[{D[F2, Δ1] == 0, D[F2, Δ2] == 0} // Simplify]"},
{"Text", "Both say K22 (S − Δ1 − Δ2)/d = (W/2) sin 2Δ1 = (W/2) sin 2Δ2, so Δ1 = Δ2 = Δ: K22 (S − 2Δ)/d = (W/2) sin 2Δ (twist_model.lag_symmetric). Solved for W, with the measured twist |Φ| = S − 2Δ and the deficit 2Δ = |θ| − |Φ|:"},
{"In", "TraditionalForm[W == (W /. First@Solve[K22 (S - 2 Δ)/d == W/2 Sin[2 Δ], W])]"},
{"Text", "W = 2 K22 |Φ| / (d sin 2Δ) per plate, as in twist_model.symmetric_estimate. Note that here the assembly angle θ is the only reference: an error in it cannot be told apart from a lag."},

{"Section", "6. Summary: equation and where it is used"},
{"Item", "Jones matrix M = cos X + (sin X / X)(−iΓ/2 σz − ΦJ), X = √(Φ² + Γ²/4), Γ = 2πΔn d/λ  (1.3)  →  transmission"},
{"Item", "T = |â · R(ψrub) M R(−ψBY) p̂|²  (1.4)  →  transmission, every fit"},
{"Item", "T(P, A) + T(P, A + 90°) = 1  ⇒  T = S⊥/(S⊥ + S∥)  (2.1)  →  load_measurement, build_spectra (pair mode)"},
{"Item", "ψrub only mod 90°  (2.2)  →  circular mean with period 90° in fit_joint"},
{"Item", "P = −sρ, A = A_lab − sρ  (2.3)  →  twist_acquire.angles"},
{"Item", "K22 (|S| − Δ)/d = (W/2) sin 2Δ, smallest root  (3.2)  →  lag, used in the joint fit"},
{"Item", "W = 2 K22 |Φ| / (d sin 2Δ); Δ ≈ |Φ| b/d, b = K22/W  (3.3)  →  W_from_twist, report of b"},
{"Item", "Δpair = θ − (|Φ+| + |Φ−|)/2, δpair = (|Φ+| − |Φ−|)/2 = δ(1 − Λ′)  (4.2)  →  pair_estimate"},
{"Item", "K22 (|S| − 2Δ)/d = (W/2) sin 2Δ; W = 2 K22 |Φ| / (d sin 2Δ) per plate  (5)  →  lag_symmetric, symmetric_estimate"},
{"Text", "Sources: K22 = 6.2 pN for E7 from Bankova et al. (2024), Sci. Rep. 14, 17713, doi:10.1038/s41598-024-68812-x; extrapolation length b = K/W from de Gennes & Prost (1993), The Physics of Liquid Crystals, doi:10.1093/oso/9780198520245.001.0001. The Jones matrix and the ±θ scheme are our own derivation (checked here). The original Rapini–Papoular paper was not verified."}
};

(* ---- build: evaluate each input in order, store results ---- *)
nIn = 0;
cells = Flatten[Function[item,
     With[{style = item[[1]], txt = fix[item[[2]]]},
      If[style =!= "In", Cell[txt, style],
       nIn++;
       With[{res = ToExpression[txt]},
        If[res === Null, Cell[txt, "Input"],
         {Cell[txt, "Input"], Cell[BoxData[ToBoxes[res]], "Output"]}]]]]] /@ nbSpec];

Export[out, Notebook[cells, StyleDefinitions -> "Default.nb"]];
Print["Wrote ", out, " (", nIn, " input cells)"];
