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

The cross-section layer `models/res_weak.py` is under construction and is **not
yet qualified** by these amplitude receipts. Its source audit preserves the
following distinctions from the accepted C12 EM implementation:

- Weak FKR prefactors use the hit-nucleon mass and oscillator exponent
  `0.5-index`; the EM prefactor uses W and a different exponent.
- Native RS Delta resonances use the radiative `BreitWignerLGamma` line shape,
  while their normalization still integrates ordinary `BreitWignerL`.
- `BWNorm` uses a native discrete Simpson node count. The planned pure kernel
  keeps normalization endpoints/nodes live inside each count cell and rejects a
  stale count; a count transition has no ordinary two-sided derivative.
- RS tau reduction factors are explicit native tables, including the Spline
  zero-neighbor rule and the model's return to one at/above the last knot.
- KLN/Berger-Sehgal finite charged-lepton contractions and alternate form-factor
  choices are separate profiles requiring their own validation.

GENIE source: `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`,
`Physics/Resonance/XSection/RSHelicityAmplModel{CC,NCp,NCn}.cxx`,
`ReinSehgalRESPXSec.cxx`, `BSKLNBaseRESPXSec2014.cxx`,
`Framework/ParticleData/BaryonResUtils.cxx`, `Framework/Utils/BWFunc.cxx`,
`Framework/Numerical/Spline.cxx`. Spin/isospin equations are due to the GENIE
Collaboration and Costas Andreopoulos; the BSKLN source credits its additional
authors in the native header. GENIE/scanner and accepted C12 source stay unchanged.
This dependency slice does not complete P14 or qualify a weak RES integral.
