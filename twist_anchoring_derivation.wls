#!/usr/bin/env wolframscript
(* ::Package:: *)
(* twist_anchoring_derivation.wls

   Derivation and check of every equation used in the twisted-cell anchoring
   fit (lc_thickness/twist_model.py), see the note
   "2026-12-16 Anchoring fit - symbols and procedure" (doc/reports/).

     1. Rotations (conventions)
     2. Jones matrix of a uniformly twisted slab, from the wave equation
     3. Transmission T(λ; P, A), the code formula, symmetries, normalization
     4. Anchoring with one weak plate: Euler–Lagrange, torque balance, W(Φ, Δ)
     5. The ±θ pair: lag and δ estimates, with their bias
     6. Uniform cell: two equal plates
     7. Numbers: worked example and lag table of the analysis note

   Run:   wolframscript -file twist_anchoring_derivation.wls
   Each step prints PASS/FAIL; exit status 1 if any check fails.
*)

(* wolframscript reads the file as Latin-1: re-decode strings as UTF-8 before printing *)
fix[s_String] := FromCharacterCode[ToCharacterCode[s], "UTF-8"];
fix[x_] := x;
out[a___] := Print @@ (fix /@ {a});

$fails = 0;
check[name_String, test_] := Module[{ok = TrueQ[test]},
   If[! ok, $fails++];
   out[If[ok, "  PASS  ", "  FAIL  "], name]];
section[s_] := out["\n=== ", s, " ==="];
show[label_, expr_] := out["        ", label, " = ", InputForm[expr]];
(* symbolic zero test, element-wise *)
zeroQ[x_] := AllTrue[Flatten[{x}],
   (Simplify[TrigExpand[#]] === 0 || FullSimplify[#] === 0) &];
(* numerical equality *)
numEq[a_, b_, tol_ : 10^-9] := Max[Abs[Flatten[{N[a - b]}]]] < tol;
SeedRandom[2026];
rnd[] := RandomReal[{-3, 3}];
id = IdentityMatrix[2];

(* ------------------------------------------------------------------ 1 *)
section["1. Rotations"];
R[a_] := {{Cos[a], -Sin[a]}, {Sin[a], Cos[a]}};
Jg = {{0, -1}, {1, 0}};          (* generator of rotations *)
sz = {{1, 0}, {0, -1}};          (* Pauli σz *)
check["dR/da = R(a).J", zeroQ[D[R[a], a] - R[a].Jg]];
check["R(a).R(-a) = 1", zeroQ[R[a].R[-a] - id]];
check["R(a).J = J.R(a)", zeroQ[R[a].Jg - Jg.R[a]]];
check["σz J = -J σz (anticommute)", zeroQ[sz.Jg + Jg.sz]];

(* ------------------------------------------------------------------ 2 *)
section["2. Jones matrix of the twisted slab"];
out["  Thin uniform layer (thickness h, director at lab angle ψ), common phase dropped:"];
out["  L = R(ψ).diag(e^{-i g h}, e^{+i g h}).R(-ψ),  g = π Δn/λ  (as in transmission_stepwise)"];
layer[psi_, h_] := R[psi].DiagonalMatrix[{Exp[-I g h], Exp[I g h]}].R[-psi];
check["L = 1 - i g h R(ψ).σz.R(-ψ) + O(h²)  ⇒  dE/dz = -i g R(ψ).σz.R(-ψ).E",
  zeroQ[Normal[Series[layer[psi, h], {h, 0, 1}]] - (id - I g h R[psi].sz.R[-psi])]];

out["  Uniform twist ψ(z) = ψ_BY + Φ z/d; rotating frame E = R(ψ(z)).u:"];
psiz = psiBY + Phi z/d;
uvec = {u1[z], u2[z]};
Ef = R[psiz].uvec;
uprime = First@Solve[Thread[D[Ef, z] == -I g R[psiz].sz.R[-psiz].Ef], {u1'[z], u2'[z]}];
A = -I (Gam/2) sz - Phi Jg;
show["A", A];
check["u' = (A/d).u  with  A = -i(Γ/2)σz - Φ J,  Γ = 2 g d = 2π Δn d/λ  (A independent of z)",
  zeroQ[({u1'[z], u2'[z]} /. uprime) - (A.uvec/d /. Gam -> 2 g d)]];

out["  So u(d) = exp(A).u(0), and E_out = R(ψ_rub).exp(A).R(-ψ_BY).E_in."];
X = Sqrt[Phi^2 + Gam^2/4];
check["A.A = -X² · 1,  X = sqrt(Φ² + Γ²/4)", zeroQ[A.A + X^2 id]];
Ms = Cos[s X] id + Sin[s X]/X A;
check["M(s) = cos(sX) + (sin(sX)/X) A solves dM/ds = A.M, M(0) = 1  ⇒  exp(A) = M(1)",
  zeroQ[D[Ms, s] - A.Ms] && zeroQ[(Ms /. s -> 0) - id]];
Mclosed = {{Cos[X] - I (Gam/2) Sin[X]/X, Phi Sin[X]/X},
           {-Phi Sin[X]/X, Cos[X] + I (Gam/2) Sin[X]/X}};
check["M(1) = closed form used in twist_model.py (docstring / analysis note)",
  zeroQ[(Ms /. s -> 1) - Mclosed]];
check["closed form = MatrixExp[A] (20 random real Φ, Γ)",
  And @@ Table[With[{r = {Phi -> rnd[], Gam -> 15 rnd[]}},
     numEq[MatrixExp[A /. r], Mclosed /. r]], {20}]];

Mlab[pb_, pr_, Gm_] := R[pr].(Mclosed /. {Phi -> pr - pb, Gam -> Gm}).R[-pb];
stepwise[pb_, pr_, Gm_, n_] := Module[{h = Gm/(2 n)},
   Fold[#2.#1 &, id,
    Table[With[{a = pb + (pr - pb) (i - 1/2)/n},
      R[a].DiagonalMatrix[{Exp[-I h], Exp[I h]}].R[-a]], {i, n}]]];
(* E7-like: Δn = 0.2, d = 20 µm, λ = 0.6 µm → Γ ≈ 42 rad *)
check["closed form = product of 4000 thin layers (Γ = 41.9, Φ = -78°, -10°, +45°)",
  And @@ Table[numEq[Mlab[pb Degree, 0., N[2 Pi 0.2 20/0.6]],
      stepwise[pb Degree, 0., N[2 Pi 0.2 20/0.6], 4000], 10^-4], {pb, {78., 10., -45.}}]];

(* ------------------------------------------------------------------ 3 *)
section["3. Transmission"];
pv[ang_] := {Cos[ang], Sin[ang]};
Tm[pb_, pr_, Gm_, P_, An_] := Abs[pv[An].Mlab[pb, pr, Gm].pv[P]]^2;
out["  T(λ; P, A) = |â · R(ψ_rub) M R(-ψ_BY) p̂|²"];
check["R(-ψ_BY).p̂ = (cos(P-ψ_BY), sin(P-ψ_BY)),  â.R(ψ_rub) = (cos(A-ψ_rub), sin(A-ψ_rub))",
  zeroQ[R[-pb].pv[P] - pv[P - pb]] && zeroQ[pv[An].R[pr] - pv[An - pr]]];

(* the formula exactly as coded in twist_model.transmission *)
Tcode[pb_, pr_, Gm_, P_, An_] := Module[{ph = pr - pb, XX, sx, m11, m12, pl, pt, al, at, ol, ot},
   XX = Sqrt[ph^2 + (Gm/2)^2]; sx = Sin[XX]/XX;
   m11 = Cos[XX] - I (Gm/2) sx; m12 = ph sx;
   pl = Cos[P - pb]; pt = Sin[P - pb]; al = Cos[An - pr]; at = Sin[An - pr];
   ol = m11 pl + m12 pt; ot = -m12 pl + Conjugate[m11] pt;
   Abs[al ol + at ot]^2];
randArgs[] := {rnd[], rnd[], 15 rnd[], rnd[], rnd[]};
tests = Table[randArgs[], {30}];
check["twist_model.transmission (component form, conj(m11) = m22) = T",
  And @@ (numEq[Tcode @@ #, Tm @@ #] & /@ tests)];
check["M is unitary (lossless)",
  And @@ (numEq[ConjugateTranspose[Mlab @@ #[[1 ;; 3]]].(Mlab @@ #[[1 ;; 3]]), id] & /@ tests)];
check["T(P, A) + T(P, A + 90°) = 1  ⇒  T = S⊥/(S⊥ + S∥) needs no lamp spectrum",
  And @@ (numEq[Tm @@ # + Tm @@ ReplacePart[#, 5 -> #[[5]] + Pi/2], 1] & /@ tests)];
check["M(-Γ) = conj M(Γ) (real Φ, Γ)  ⇒  T even in Γ",
  zeroQ[(Mclosed /. Gam -> -Gam) - ComplexExpand[Conjugate[Mclosed]]] &&
   And @@ (numEq[Tm @@ #, Tm @@ ReplacePart[#, 3 -> -#[[3]]]] & /@ tests)];
check["director field rotated by 90° (n_e ↔ n_o) gives the same T  ⇒  ψ_rub only mod 90°",
  And @@ (numEq[Tm @@ #, Tm[#[[1]] + Pi/2, #[[2]] + Pi/2, #[[3]], #[[4]], #[[5]]]] & /@ tests)];
check["sample rotated by ρ = polarizers rotated by -ρ  ⇒  P = P0 - sρ, A = A_lab - sρ",
  And @@ Table[With[{t = randArgs[], rho = rnd[]},
     numEq[Tm[t[[1]] + rho, t[[2]] + rho, t[[3]], t[[4]], t[[5]]],
      Tm[t[[1]], t[[2]], t[[3]], t[[4]] - rho, t[[5]] - rho]]], {30}]];
check["mirror (all angles → -angles) leaves T unchanged  ⇒  only the relative sense of θ and P, A matters",
  And @@ (numEq[Tm @@ #, Tm @@ (# {-1, -1, 1, -1, -1})] & /@ tests)];

(* ------------------------------------------------------------------ 4 *)
section["4. Anchoring: weak BY plate (Rapini–Papoular), strong rubbed plate"];
Needs["VariationalMethods`"];
el = EulerEquations[K22/2 D[psi[z], z]^2, psi[z], z];
show["Euler–Lagrange (bulk)", el];
check["bulk equation ψ'' = 0 is solved by a linear (uniform) twist",
  And @@ Flatten[{Simplify[el /. psi -> Function[z, c0 + c1 z]]}]];

out["  Rubbing at 0 (ψ(d) = 0, infinitely strong); BY easy axis at S > 0; director at the"];
out["  BY plate ψ0 = S - Δ (lag Δ towards the rubbing), so |Φ| = S - Δ."];
prof[zz_] := psi0 (1 - zz/d);
Ftot = Integrate[K22/2 D[prof[z], z]^2, {z, 0, d}] + W/2 Sin[psi0 - S]^2;
FD = Simplify[Ftot /. psi0 -> S - Dl];
show["F(Δ) per unit area", FD];
check["dF/dΔ = 0  ⇔  K22 (|S| - Δ)/d = (W/2) sin 2Δ   (twist_model.lag)",
  zeroQ[D[FD, Dl] - (-(K22 (S - Dl)/d) + W/2 Sin[2 Dl])]];
(* the same from the natural boundary condition at z = 0:
   δF = -K22 ψ'(0) δψ0 + (W/2) sin 2(ψ0 - S) δψ0 *)
check["same from the boundary condition K22 ψ'(0) = (W/2) sin 2(ψ0 - S) at the BY plate",
  zeroQ[((K22 D[prof[z], z] /. z -> 0) - W/2 Sin[2 (psi0 - S)] /. psi0 -> S - Dl) +
    (K22 (S - Dl)/d - W/2 Sin[2 Dl])]];
show["d²F/dΔ² (> 0 for a stable root)", Simplify[D[FD, {Dl, 2}]]];
out["  Strong anchoring: the root continuous with Δ = 0 at W → ∞ is the smallest one;"];
out["  twist_model.lag takes the smallest root in [0, |S|]."];

Wsol = First@Solve[K22 (S - Dl)/d == W/2 Sin[2 Dl], W];
show["W", W /. Wsol];
check["W = 2 K22 |Φ| / (d sin 2Δ),  |Φ| = |S| - Δ   (twist_model.W_from_twist)",
  zeroQ[(W /. Wsol) - 2 K22 (S - Dl)/(d Sin[2 Dl])]];
out["  Exact inverse: Δ = (1/2) arcsin(2 b |Φ| / d),  b = K22/W (extrapolation length)"];
show["series in b", Normal@Series[ArcSin[2 b Ph/d]/2, {b, 0, 3}]];
out["  ⇒ Δ ≈ |Φ| b/d,  W ≈ K22 |Φ| / (d Δ)  for small Δ (b ≪ d)."];
lin = First@Solve[K22 (S - Dl)/d == W Dl, Dl];
show["linearized lag in terms of the set twist", Simplify[Dl /. lin /. W -> K22/b]];
out["  The lag depends on |S| only (F is even under S → -S, Δ → Δ): one function Λ(|S|)."];
check["F(-S, mirrored director) = F(S)",
  zeroQ[(Integrate[K22/2 D[(-(S - Dl)) (1 - z/d), z]^2, {z, 0, d}] +
      W/2 Sin[(-(S - Dl)) - (-S)]^2) - FD]];
out["  Sign convention in the code: ψ_BY = ψ_rub + sign(S)(|S| - Δ),  Φ = -sign(S)(|S| - Δ)"];

(* ------------------------------------------------------------------ 5 *)
section["5. The ±θ pair (pair_estimate)"];
out["  Regions +θ and -θ (θ > 0), pattern offset δ: |S±| = θ ± δ, |Φ±| = |S±| - Λ(|S±|)."];
Gimp = K22 (S - Lam[S])/d - W/2 Sin[2 Lam[S]];
lam1 = First@Solve[D[Gimp, S] == 0, Lam'[S]];
show["Λ'(S) (implicit differentiation)", Simplify[Lam'[S] /. lam1]];
check["Λ' = (K22/d) / (K22/d + W cos 2Λ)",
  zeroQ[(Lam'[S] /. lam1) - (K22/d)/(K22/d + W Cos[2 Lam[S]])]];
phiP = (th + dl) - Lam[th + dl];
phiM = (th - dl) - Lam[th - dl];
lagPair = th - (phiP + phiM)/2;
deltaPair = (phiP - phiM)/2;
show["Δ_pair = θ - (|Φ+| + |Φ-|)/2", Normal@Series[lagPair, {dl, 0, 2}]];
show["δ_pair = (|Φ+| - |Φ-|)/2", Normal@Series[deltaPair, {dl, 0, 3}]];
check["Δ_pair = Λ(θ) + Λ''(θ) δ²/2 + O(δ⁴): free of δ to first order",
  zeroQ[Normal@Series[lagPair, {dl, 0, 3}] - (Lam[th] + Lam''[th] dl^2/2)]];
check["δ_pair = δ (1 - Λ'(θ)) + O(δ³): slightly below δ (Λ' ≈ b/d)",
  zeroQ[Normal@Series[deltaPair, {dl, 0, 2}] - dl (1 - Lam'[th])]];

(* ------------------------------------------------------------------ 6 *)
section["6. Uniform cell: two equal plates (lag_symmetric, symmetric_estimate)"];
out["  Easy axes at S and 0, lags Δ1, Δ2 (towards each other); twist |Φ| = S - Δ1 - Δ2."];
F2 = K22 (S - D1 - D2)^2/(2 d) + W/2 Sin[D1]^2 + W/2 Sin[D2]^2;
check["∂F/∂Δ1 = ∂F/∂Δ2 = 0  ⇔  K22 (S - Δ1 - Δ2)/d = (W/2) sin 2Δ1 = (W/2) sin 2Δ2",
  zeroQ[D[F2, D1] + (K22 (S - D1 - D2)/d - W/2 Sin[2 D1])] &&
   zeroQ[D[F2, D2] + (K22 (S - D1 - D2)/d - W/2 Sin[2 D2])]];
out["  Symmetric root Δ1 = Δ2 = Δ:"];
check["K22 (|S| - 2Δ)/d = (W/2) sin 2Δ,  deficit 2Δ = |θ| - |Φ|,  W = 2 K22 |Φ| / (d sin 2Δ)",
  zeroQ[(W /. First@Solve[K22 (S - 2 Dl)/d == W/2 Sin[2 Dl], W]) -
     2 K22 (S - 2 Dl)/(d Sin[2 Dl])]];

(* ------------------------------------------------------------------ 7 *)
section["7. Numbers (K22 = 6.2 pN)"];
Kn = 6.2*^-12;
(* smallest root on [0, s], as in twist_model.lag *)
lagN[s_, w_, dum_] := Module[{k = Kn/(dum 10^-6), f, grid, vals, i, x},
   f[x_] := k (s - x) - w/2 Sin[2 x];
   grid = Subdivide[0., s, 400]; vals = f /@ grid;
   i = First@FirstPosition[Rest[vals], v_ /; v <= 0];
   x /. FindRoot[f[x], {x, grid[[i]], grid[[i + 1]]}, Method -> "Brent"]];
deg = N[Degree];
out["  Worked example of the note: θ = 80°, δ = +1°, W = 9e-6 J/m², d = 20 µm"];
L81 = lagN[81 deg, 9*^-6, 20]/deg;
L79 = lagN[79 deg, 9*^-6, 20]/deg;
show["lag Δ (°), |Φ| (°)", {L81, 81 - L81}];
check["Δ ≈ 2.7°, |Φ| ≈ 78.3° (note: 2.69°, 78.31°)", Abs[L81 - 2.69] < 0.02];
W0 = 2 Kn (81 - L81) deg/(20*^-6 Sin[2 (80 - (81 - L81)) deg]);
show["W if δ = 0 is assumed", W0];
check["assuming δ = 0 gives W ≈ 1.4e-5 (+60 %)", Abs[W0/1.4*^-5 - 1] < 0.03];
pP = 81 - L81; pM = 79 - L79;
DP = 80 - (pP + pM)/2; dP = (pP - pM)/2;
WP = 2 Kn (pP + pM)/2 deg/(20*^-6 Sin[2 DP deg]);
show["pair: Δ, δ, W", {DP, dP, WP}];
lp = With[{k = Kn/20*^-6, L0 = lagN[80 deg, 9*^-6, 20]}, k/(k + 9*^-6 Cos[2 L0])];
show["1 - Λ'(80°)", 1 - lp];
check["pair recovers W = 9.0e-6 (within 0.5 %)", Abs[WP/9*^-6 - 1] < 0.005];
check["pair δ = δ (1 - Λ') = 0.967° (note: 0.97°)", Abs[dP - (1 - lp)] < 0.002];

out["  Lag table §3.1 of the note (θ = 80°), rows d = 5, 10, 20 µm; W = 1e-4 … 1e-6:"];
Ws = {1*^-4, 3*^-5, 1*^-5, 3*^-6, 1*^-6};
noteTab = {{0.98, 3.2, 9.0, 26, 60}, {0.49, 1.6, 4.7, 14, 36}, {0.25, 0.82, 2.4, 7.6, 20}};
tab = Table[lagN[80 deg, w, dd]/deg, {dd, {5, 10, 20}}, {w, Ws}];
out["        d \\ W     1e-4     3e-5     1e-5     3e-6     1e-6"];
Do[out["        ", {"5 µm ", "10 µm", "20 µm"}[[r]], "    ",
   StringRiffle[ToString[NumberForm[#, {4, 2}], OutputForm] & /@ tab[[r]], "     "]], {r, 3}];
check["table agrees with the note to its rounding (< 3 %)",
  Max[Abs[tab/noteTab - 1]] < 0.03];

out["\n", If[$fails == 0, "All checks passed.", ToString[$fails] <> " check(s) FAILED."]];
Exit[If[$fails == 0, 0, 1]];
