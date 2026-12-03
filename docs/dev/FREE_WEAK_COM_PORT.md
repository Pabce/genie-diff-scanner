# Free Llewellyn–Smith COM measure

This follow-up implements the free, stationary, on-shell limit of
`LwlynSmithQELCCPXSec::FullDifferentialXSec`, as used by NewQELXSec. It is a
separate named profile from the historical `XSec(kPSQ2fE)` contraction in
[the first weak slice](FREE_WEAK_PORT.md). Nuclear folding is excluded.

The [compiled adapter](COMPILED_FREE_CCQE.md) now exposes these kernels through
the common checked API, including all 42 XML coordinates and selected
Jacobian/JVP/VJP operators. Its native evidence is reused with explicit source
and cache checks; no additional native campaign was needed.

`models/free_weak_com.py` contains pure JAX/x64 kernels:

- `com_differential`: dσ/(dcos(theta_star) dphi_star), GeV^-2 per free nucleon.
- `full_dq2`: the same COM contraction transformed to dσ/dQ², GeV^-4.
- `com_total`: the integrated COM measure, GeV^-2, with explicit Q² bounds.

The COM angle is that of the outgoing charged lepton relative to the COM boost
direction observed in the lab. A stationary unpolarized target makes the
azimuth dependence constant. No ordinary two-dimensional outgoing-lepton
density is fabricated.

## Source equations and measure

The exact two-body boost retains distinct initial/final nucleon masses and the
charged-lepton mass. The form-factor provider uses the initial nucleon mass;
the full hadronic contraction instead uses the mean of the initial and final
masses. The latter distinction explains the difference from the old native Q²
formula. In the equal-nucleon-mass limit the two contractions agree.

For a free on-shell target, q_tilde=q. Algebraically evaluating the native
Lorentz products gives the implemented contraction without a de Forest binding
correction. The native energy-delta factor reduces exactly to
`p_star * E_lepton_lab * E_nucleon_lab / sqrt(s)`. Q² is affine in the COM
cosine, with absolute slope `2*E*M_initial*p_star/sqrt(s)`. These identities
permit the exact azimuth integral and log-Q² coordinate transformation.
The separate `linear_cosine` quadrature directly integrates the clipped COM
angular interval as an independent numerical check.

The strict native threshold, Q² floor 1e-4 GeV² and both physical transfer
bounds remain explicit. Moving endpoints remain inside AD. Safe inactive
square roots keep open below-threshold domains at zero value and zero energy
derivative. No two-sided derivative is asserted at threshold or competing
support-boundary coincidences. Malformed active inputs remain NaN even when
the physical support is empty.

The active XML set is the same 42-coordinate named profile as the first weak
slice: BBA07 elastic, dipole axial, CabibboAngle and QEL-CC-XSecScale. The native
scale acts before the free-target return. GF, pion/charged-lepton/nucleon masses
and Q² floor remain separately identified constants. Alternative form-factor
providers and nuclear dependencies are not qualified by this profile.

## Native numerical total limitation

The direct native COM point function agrees with the standalone kernel at the
recorded samples. However, `NewQELXSec::Integral` integrates the full rectangle
cos(theta_star) in [-1,1], phi_star in [0,2π] using an adaptive multidimensional
rule. Its fixed absolute tolerance is 1e-16 GeV^-2. At high energy the Q² cut
removes a very narrow forward sliver that the unsplit adaptive rule can miss;
merely tightening its relative tolerance does not reliably detect that sliver.
At small rates the fixed absolute tolerance also limits relative accuracy.

The development oracle therefore records two distinct modes:

1. Unmodified native `Integral()`, including its numerical limitations.
2. Native `FullQELdXSec` integrated over the exact native `Q2Lim()` support,
   split before integration, with absolute tolerance 1e-26 GeV^-2, relative
   tolerances 1e-8/1e-10 and maximum 500,000 evaluations. Native failure status
   is rejected. This is an explicitly declared reference numerical profile.

Mode 2 retains native integrand, phase-space predicate, configured form factors
and coefficients. It changes only the development integrator's partition and
accuracy settings. GENIE source and scanner are unchanged. The standalone total
represents that resolved COM measure; it does not silently reproduce the unsplit
integrator's missed-cut approximation. Unmodified native total output is retained
as diagnostic evidence, not claimed to agree outside its resolved accuracy.

## Evidence and reproduction

The versioned [campaign](../../audit/full-port-execution-2026-10-31/weak-com)
records native source/build/library/PDG/XML identities, registry exports, exact
requests, output hashes, defaults and alternate numerical settings. It rejects
ambient XML/PDG overrides and a stale native helper binary. Fresh processes
isolate every parameter vector; request/output hashes gate cache reuse. The
shared heavy-compute lock serializes substantial native/JAX work.

The main grid has 1,328 native COM angle/quadrature points across six
flavors/signs, energies .05, .5, 3, 5 and 20 GeV, threshold neighborhoods and
both sides of the forward cut. Forty total requests include physical zeros and
mass-dependent thresholds. Independent native quadrature of the same COM
measure is compared with log-Q² integration and a 32/64 refinement check.
All 42 active XML coordinates pass two centered native differences, including
native support-split total differences. Maximum sampled point error is
6.54e-13 relative; maximum total error is 3.80e-13. Scaled derivative errors
relative to max(abs(nominal),1e-18) are at most 1.56e-7 for points and 7.46e-9
for totals, under the fixed 3e-5 gates. Total 32/64 value and derivative
refinements are 1.79e-9 and 9.27e-8, respectively, under 2e-6/2e-5 gates.
Native tolerance refinement is 1.88e-10. The full campaign used 336 new native
vectors in 189.95 seconds, including 145.51 seconds inside native processes;
these are validation timings, not production performance qualification.

Across the expanded low-rate/threshold grid, the unmodified native total has
discrepancies up to 1.34%. Both default and tighter unsplit results remain in
the receipt. No inference of a universal ignored cut is made: the discrepancy
depends on energy, threshold and integrator resolution.

```sh
.venv/bin/python scripts/build_free_weak_com_reference.py
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_free_weak_com.py \
  --pilot --output out/free-com-pilot
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_free_weak_com.py \
  --output out/free-com-qualification
.venv/bin/python -m pytest -q tests/test_free_weak_com.py
```

Attribution: GENIE Collaboration, including Costas Andreopoulos and Steven
Gardiner; pinned source b230cbdd6b35bedcd0725cd0962a9ff57d58d695, chiefly
LwlynSmithQELCCPXSec.cxx, LwlynSmithFF.cxx, QELUtils.cxx and NewQELXSec.cxx.
No native source/data payload is redistributed as a production dependency.

All 20 focused tests pass, including direct native fixtures, independent boost/
delta-Jacobian identities, equal-mass consistency, log/COM-angle integration,
live energy/bin-edge derivatives, JVP/VJP and invalid-input checks. A first test
pass exposed an inactive BBA07 Q²=0 transfer-derivative singularity below tau
threshold in the COM-angle quadrature; evaluating the form factors at a safe
inactive transfer removes that contamination without changing supported values.
The full native cache replay passes with zero fresh native calls after the fix.
