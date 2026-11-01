# Empirical MEC reweighting domain

`models/mec_empirical_reweight.py` implements a deterministic projection of
the pinned native `IntegrateForReweighting=true` branch for stationary,
on-shell hit clusters in weak CC and NC interactions. It integrates the native
unnormalized empirical shape. It is separate from the normal empirical total,
which scales actual selected QE child totals, and from the stochastic
`MECXSec/Fast` numerical algorithm. No fitted normalization is used.

The active XML coordinates are the three empirical shape controls
`EmpiricalMEC-Mq2d`, `EmpiricalMEC-Mass`, `EmpiricalMEC-Width`, and the
integrator consumer's `NSV-Q3Max`. Shape controls and construction parameters
remain live through node positions, panel endpoints, coordinate conversion
and quadrature weights. The seven normal-total rate controls are inactive in
this branch. `IntegrateForReweighting` is a discrete profile selection.
Integration type, tolerance and evaluation cap are numerical settings;
native `split-integral` is read but unused by this implementation of MECXSec.

The native integration domain is a rectangle in outgoing lepton kinetic
energy and cosine. For E below `NSV-Q3Max`, kinetic energy spans [0,E-ml]
and cosine spans [-1,1]. At or above it, the lower kinetic energy is
`sqrt(ml²+(E-NSV-Q3Max)²)-ml` and the lower cosine is
`sqrt(1-(NSV-Q3Max/E)²)`. This is not a sharp q3 cut. The native branch has
a domain jump at equality: the lower cosine changes from -1 to 0. The port
preserves the branch and marks its derivative status undefined there.

The native strictly-above-threshold guard uses the actual recoil-cluster
mass: `max(0,((Mrecoil+ml)²-Mhit²)/(2*Mhit))`. All three masses remain explicit
inputs. This profile uses the hit cluster's PDG mass also for its stationary
four-vector mass; no off-shell state or Fermi-motion approximation is silently
substituted. A malformed parameter remains invalid even below threshold.
An above-threshold reversed native rectangle is outside the supported input
domain. EM currently raises an explicit unsupported error before phase-space
masking; its massive incoming-lepton intersections need separate work.

The numerical integration uses the exact image of this rectangle in W,Q².
The native W,Q²-to-Tl/cosine Jacobian cancels in that change of integration
variables. Physical W and Q² limits, the weak Q² floor, lepton-energy edges,
angular quadratic roots, tangent points and Gaussian panels all move within
AD. Squared-equation roots partition the domain; an unsquared sign check
selects the accepted intervals. Cubic endpoint maps resolve square-root
tangencies. Additional Q² panels follow the live Mq2d scale.

The returned `ShapeResult` is a raw fixed-rule value with domain and derivative
statuses. It does not certify convergence or provide an error estimate, and
it does not label the empirical unnormalized expression a physical cross
section. Callers must compare independently refined values and gradients.
The source `MECXSec/Fast` result is a separate diagnostic with no numerical
uncertainty in its returned scalar.

The new reference adapter preserves the existing empirical shape oracle.
It explicitly configures `IntegrateForReweighting=true`, exports the same
resolved `MECXSec/Fast` configuration used by the adopted integrator, and can evaluate the unchanged native
Tl/cosine integrand. A separate mode applies ROOT deterministic adaptive
integration to that native integrand on the source rectangle. Its explicit
factor 1e12 rescales the integrand and absolute tolerance together with the
returned value/error; it changes no model value. This reference mode records
requested tolerance, evaluation cap, actual evaluations, status and estimated
error. It is not the nominal Fast/MISER procedure.

Initial evidence under `audit/full-port-execution-2026-10-31/mec-general/`:

- `empirical-reweight-pilot-v1` preserves the initial E=3 GeV muon-CC,
  resolved NSV-Q3Max=2 pilot. Rules 16/24 agree by 1.04e-10 relative in value
  and 3.06e-10 in the maximum scaled gradient. The independent native
  Tl/cosine adaptive result agrees. This initial adapter omitted evaluation
  counts; it is retained as diagnostic evidence, not the final qualification.
- `empirical-reweight-tests-v1`: all five focused tests pass, covering the
  native branch jump, non-sharp q3 semantics, transformed-domain nodes,
  invalid-versus-zero behavior, unsupported EM and inactive q3max gradients.
- `empirical-reweight-xml-v2`: the E=3 GeV muon-CC profile with explicit
  NSV-Q3Max=1.2 passes all four active XML columns at two fresh native FD
  steps. Each varied configuration evaluates 15,144 native Tl/cosine nodes.
  The largest scaled derivative discrepancy is 2.87e-10 against the unchanged
  3e-6 gate. Independent native adaptive integrations use 12,903 and 58,429
  of 1,000,000 allowed evaluations. Pure rules 16/24 agree by 1.04e-10 in
  value and 3.02e-10 in maximum scaled gradient.
- `empirical-reweight-adaptive-fd-v1` independently varies NSV-Q3Max in
  the native Tl/cosine adaptive total, using no pure W,Q² nodes or weights.
  At steps 0.0024 and 0.0012 the scaled derivative discrepancies decrease
  from 2.397e-6 to 5.994e-7, both below 3e-6. Two adaptive tolerances and
  nonexhausted evaluation counts are recorded for each fresh configuration.
- `empirical-reweight-domains-v1`: additional electron-CC/full-angle,
  antineutrino-NC/restricted-angle and tau-antineutrino-CC/restricted-angle
  profiles pass value and gradient refinement plus independent native
  adaptive comparisons. Across all four final profiles the largest 16/24
  value refinement is 4.80e-10, scaled gradient refinement 5.61e-9, and tight
  native-versus-pure value discrepancy 4.07e-10. These additional profiles
  are domain/refinement checks; the full XML FD campaign is the muon-CC one.
- `empirical-reweight-standalone`: isolated value/JVP/VJP execution agrees
  with the accepted fixture, without native imports, libraries, callbacks,
  native environment variables or native asset reads.
- `empirical-reweight-source-review.json` records the independent bounded
  source review and its corrected evaluation-count evidence gap.
- `empirical-reweight-seal.json` verifies 36 final native receipts, 368
  current source/runtime/configuration inputs, isolated production sources,
  tests and 120 losslessly archived raw files. The older pilot is retained
  with exact source snapshots and excluded from final native identity claims.

Raw-archive orchestration now acquires the shared compute slot in batches of
at most 30 files or 15 seconds, prints a waiting heartbeat, and hands off after
each batch. Its gzip and atomic manifest operations are unchanged. Ten already
archived files were resumed; no numerical work was repeated for this change.
The bookkeeping source comparison is retained in
`empirical-reweight-archive-orchestration/change.json`.

The remaining full normal-total dependency is explicit. The G21-selected
nuclear Ahrens NC total is not covered by the existing free-state weak
provider. CC and EM select Hybrid/SuSAv2 QE children. None is replaced here
by a free-nucleon total or a fixed scalar advertised as full child closure.

The numerical panel correction is recorded separately in
`empirical-reweight-panel-seal-v2.json`. Strict endpoint placement and a shared
tangent for exact duplicate numerical edges prevent discarded zero-width
panels from losing boundary terms. A preserved `Mq2d=.001` lower-Q²-cut
reproducer had scaled AD/FD discrepancy 2.4991e-2; after the correction it is
about 1e-10 at refined rules. The corresponding four accepted nominal values
and their derivatives are replayed against the original native receipts in
`empirical-reweight-panel-bridge-v4`; the original seal remains historical
source evidence, with exact old sources retained.

A separate reproduced coincidence between an artificial shape cut and an
interior physical angular root is sensitive to floating-point root
conditioning. Values and physical geometry remain unchanged. The gradient
status is now `UNQUALIFIED` when the cut is within 16 machine epsilons times
the quadratic coefficient-conditioning scale of that root. This is a
numerical derivative exclusion, not a claim that the underlying physical
integral is nondifferentiable. Eager/JIT tests cover the recorded case;
`interior-panel-coincidence-v1` retains the failed AD/FD evidence. A robust
numerical rule for that excluded geometry remains work within the full scope.
