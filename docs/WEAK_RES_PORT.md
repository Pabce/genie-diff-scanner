# Weak resonance extension

The completed dependency profile is `models/res_weak_helicity.py`: CC, NCp
and NCn helicity amplitudes for all 18 native FKR resonances. Its output ordering
is minus1, plus1, minus3, plus3, 0minus, 0plus. The 558 nonzero polynomial
coefficients are exact spin/isospin algebra extracted from pinned native source;
lambda, nine FKR field values and sin²(theta_W) remain live numerical inputs.
This representation is not interpolation of cross-section predictions.

`scripts/derive_res_weak_helicity.py` uses a restricted arithmetic AST evaluator,
asserts degree <=2 in lambda, degree <=1 in sin²(theta_W), and linearity in FKR
fields. The source hashes and every native local/amplitude assignment appear in
[`helicity-source/correspondence.json`](../audit/full-port-execution-2026-10-31/weak-res/helicity-source/correspondence.json).
The independent C++ reference invokes unchanged native `Compute` methods, without
the extractor or generated coefficients. Its 1890 basis/random input rows
(11340 amplitude values), two WeinbergAngle finite-difference steps, and 432
lambda derivative rows pass. The maximum scaled value residual is 1.06e-15;
maximum scaled Weinberg derivative residual is 9.94e-10. Five focused tests
pass in 1.35 seconds, including polynomial-origin derivatives and JVP/VJP.
Receipts live in `weak-res/helicity-v1/`.

The free cross-section profile `models/res_weak.py` now implements native
`ReinSehgalRESPXSec/NoPauliBlock` CC/NC for all 18 resonances, both nucleons and
all six neutrino signs/flavors. `density` returns d²σ/(dW dQ²) in GeV^-5;
`integral` returns σ in GeV^-2, optionally over a W bin. They are per free
nucleon. Constants, resonance masses/widths and tau tables are separate explicit
inputs. There are ten active XML coordinates for each current, twelve unique
coordinates across CC/NC; every one has native two-step derivative checks.

The implementation preserves these source conventions:

- Weak FKR factors use the hit-nucleon mass and oscillator exponent
  `0.5-index`; accepted EM factors use W and a different exponent.
- Native RS Delta resonances use the radiative `BreitWignerLGamma` line shape,
  while normalization still integrates ordinary `BreitWignerL`.
- `BWNorm` uses native Simpson counts. The pure kernel recomputes all moving
  endpoints, nodes and normalization values, and rejects stale prepared counts.
  Ordinary derivatives require a fixed count cell **and** no Simpson-node
  crossing of a pion branch point. These are separate restrictions.
- RS tau reduction factors are explicit fixed native tables, including Spline's
  zero-neighbor rule and the return to one at/above the last knot. Missing or
  malformed assets are invalid even when the requested energy is below threshold.
- Phase-space, Wcut and width caps are integrated explicitly. The native cap
  chain applies the general-width cap to N=0 resonances too. No normalization
  fit, smoothed cut or frozen parameter-dependent cache is used.

[`rs-qualified-v1/summary.json`](../audit/full-port-execution-2026-10-31/weak-res/rs-qualified-v1/summary.json)
records 432 density points, six total derivative cases and 150 additional
flavor/threshold checks. Maximum relative density/total residuals are 7.21e-15
and 3.19e-10. All twelve XML coordinates pass two native finite-difference steps:
maximum scaled density/total derivative residuals are 1.59e-8 and 1.37e-5.
Total values and derivatives refined from order 48 to 80 by at most 5.26e-14
and 1.42e-13. An initially larger width step crossed a native moving Simpson
node's pion threshold; the failed attempt and exact branch-cell diagnosis are
preserved in that directory. Final width steps stay within the local smooth cell.
This evidence does not assign ordinary derivatives at those branch transitions.

[`total-refinement-v1/summary.json`](../audit/full-port-execution-2026-10-31/weak-res/total-refinement-v1/summary.json)
adds 144 totals across all resonances, four current/nucleon/sign combinations and
Wcut=1.7/2.8 GeV. Standalone order 48→80 refinement is at most 5.65e-12;
unmodified native totals agree within the declared 3e-6 gate, with worst
residual 6.92e-7. Tightening native tolerance does not remove the four worst
P33 residuals: its original integration interval contains an interior density
cut. A separate, source-equivalent native profile clips Wcut to the exact
P33 cap 1.713 GeV and agrees within 2.98e-13. The original and clipped native
results remain distinct in
[`native-tolerance-refinement.json`](../audit/full-port-execution-2026-10-31/weak-res/total-refinement-v1/native-tolerance-refinement.json).
The tighter clipped comparison is not a claim of unmodified-integrator parity.

Twelve focused tests pass, including invalid inputs, open zero-domain
derivatives, tau tables, stale counts, W-bin additivity and JVP/VJP. Eight
clean-environment standalone cases pass eager/JIT/JVP/VJP without native imports,
processes, images, environment or reference-file access; see `weak-res/standalone/`.
An independent review found the native `TSpline3::FindX` interval at an exact
interior tau-table knot is the preceding interval. The correction uses that
interval for the asymmetric zero-neighbor rule, with independent native custom
table values, an exact first-nonzero-knot derivative regression, eight passing
RS tests and an unchanged native tau-total bridge in
[`tau-knot-v1/summary.json`](../audit/full-port-execution-2026-10-31/weak-res/tau-knot-v1/summary.json).
Earlier off-knot values and XML derivatives remain in scope; those historic
receipts are not relabeled with the corrected source hash. BSKLN does not call
the tau-table helper.
A subsequent validity-only change makes a plain Python `RES-Omega=0` input
return NaN consistently instead of raising before the validity mask. The
nonzero division and its XML derivatives are unchanged; the nine-test native
fixture/AD bridge is recorded in
[`omega-zero-v1/summary.json`](../audit/full-port-execution-2026-10-31/weak-res/omega-zero-v1/summary.json).

Native cache identities bind active XML precedence, loaded libraries, immutable
requests and outputs. The total-refinement identity also includes the parent
`ReinSehgalRESXSecWithCacheFast` implementation explicitly; this extends the
source closure of the earlier point/derivative receipts without changing any
native binary, source or input.

This free RS slice does not complete P14. Nuclear folding, SPP routing and the
BSKLN finite-mass lepton prescriptions/alternative form factors remain separate
profiles under development. The sealed helicity adapter and accepted C12 EM
modules are unchanged by this extension.

GENIE source: `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`,
`Physics/Resonance/XSection/RSHelicityAmplModel{CC,NCp,NCn}.cxx`,
`ReinSehgalRESPXSec.cxx`, `BSKLNBaseRESPXSec2014.cxx`,
`Framework/ParticleData/BaryonResUtils.cxx`, `Framework/Utils/BWFunc.cxx`,
`Framework/Numerical/Spline.cxx`. Spin/isospin equations are due to the GENIE
Collaboration and Costas Andreopoulos; the BSKLN source credits its additional
authors in the native header. GENIE/scanner and accepted C12 source stay unchanged.
The scope above is a named free RS profile, not blanket qualification of every resonance configuration.
