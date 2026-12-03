# Empirical MEC shape and selected-QE rate algebra

`models/mec_empirical.py` keeps the pinned `EmpiricalMECPXSec2015` calculations
separate. Its normal native total is not the integral of its differential
expression. This initial port does not provide a complete empirical MEC
normal-total or full-domain reweighting provider.

`shape_wq2` returns the native unnormalized W,Q² shape. `shape_tlcos` adds the
native stationary-state coordinate conversion and Jacobian, preserving the
source's explicit neglect of Fermi motion. Conversion uses the hit four-vector
mass; support and shape use the hit-cluster PDG mass. Both masses remain
explicit inputs. The native minimum W is neutron mass plus the photon test and
small-number offsets, not the additional DIS pion threshold. All supported
currents retain their native massive-lepton phase-space expressions.

The three active shape controls are `EmpiricalMEC-Mq2d`, `EmpiricalMEC-Mass`,
and `EmpiricalMEC-Width`. The Q² denominator is **Mq2d**, not its square, despite
the XML comment comparing it to an axial mass. The supported shape profile requires positive Mq2d and Width. The Gaussian is unnormalized.
Weak shapes have neither an added GF factor nor a neutrino/antineutrino sign
term. These numeric native shapes have no claim to an independently normalized
probability rate; finite signed native shape values are not certified as probabilities. `ShapeResult.value` deliberately is not a shared
cross-section `Prediction.total`.

The EM common control `EM-Q2-min` remains live through the `em_q2_min` argument.
In the resolved G21 direct fixture, `CommonParam.xml` has no Kinematics group;
the native function takes its computed 0.02 fallback. The adapter records a
null registry, effective value, and source disposition. The active XML cut
fixture uses a separate normal-precedence `G18_10a_00_000` configuration, whose
base CommonParam contains a concrete Kinematics registry. No GXMLPATH override,
reference-file mutation, or claim of nominal G21 cut activity is used.

`shape_box_integral` integrates the unnormalized W,Q² expression over a finite
box. The physical limits, Gaussian panel locations, and EM cut remain live.
One rule reports numerical/domain status only; it supplies no error estimate.
Independent rule refinement and fresh native finite differences qualify the
listed fixtures. This function is not the normal native empirical total and
is not yet a full-domain `MECXSec/Fast` reweighting-total replacement.

`rate_factor` and `combine_selected_qe` implement the separate normal-total
algebra. The chosen current consumes APower, its Frac-current-QE scale, and its
PN fraction. The union across CC/NC/EM has seven controls. The supported
physical profile allows nonnegative overall scales and PN fractions in [0,1].
The child inputs remain live JAX values; missing children raise. Callers must
supply already accepted child totals and propagate their convergence and
value/gradient status. Scalar inputs alone do not establish full child closure.

- CC uses the selected neutron QE total for neutrinos and proton QE total for
  antineutrinos. For A >= 12, **both signs** use `(N/6)^(APower-1)`. The pn
  fraction is FracPN_CC; the allowed nn (neutrino) or pp (antineutrino) fraction
  is its complement; the other same-species pair is zero.
- NC and EM use `(Z*QE_proton + N*QE_neutron)/A`, retaining native species
  accounting even if each child already includes a nuclear multiplicity.
  For A >= 12 the factor is `(A/12)^(APower-1)`. pn gets FracPN_current and each
  same-species pair gets half its complement.
- Shape controls are inactive in this normal-total algebra. The normal total
  selects its actual QE children from the global QEL-{CC,NC,EM} algorithms;
  it does not substitute a fitted normalization or a free-nucleon proxy.
- `IntegrateForReweighting` is a discrete switch in native code. It selects an
  adopted `MECXSec/Fast` integration of the shape instead of this QE scaling.
  That full-domain dependency/numerical profile remains unqualified here.

The normal G21 fixture selects `HybridXSecAlgorithm/SuSAv2-QEL` for CC and EM
and `AhrensNCELPXSec/Default` for NC. A full parameterized normal-total port
requires those real child closures, including their nuclear/tensor dependencies.
The initial rate algebra is unit-tested but has not yet received a native
normal-total qualification. Existing P12 fixed-state angular QE proofs do not
supply a nuclear-state-averaged QE total.

Evidence lives under `audit/full-port-execution-2026-10-31/mec-general/`:

- `empirical-shape-v1` and `empirical-registry-debug-v2` preserve the adapter's
  missing-registry dereference failure. It occurred in header serialization
  before physics rows. Exact adapter/build snapshots and the bounded debugger
  timeout disposition are retained; no failed zero was accepted as physics.
- `empirical-shape-v2`: 198 direct shape points (CC/NC/EM, both probe signs,
  electron/muon/tau families, nn/pn/pp clusters, W,Q² and Tl/cosθ coordinates),
  all three shape XML columns at two native FD steps, and a symmetric finite EM
  box with four active controls. 31 fresh configurations passed in 20.7 s.
- `empirical-shape-v3` preserves the first asymmetric-bin mass-control FD
  failure. The derivative is nonzero in that box, removing the symmetric
  fixture's stationary Gaussian-center case.
- `empirical-shape-v4/qualification.json`: the asymmetric finite box passes
  all four live controls. Gaussian mass FD discrepancies decrease from 2.593e-6
  at step 4.3e-5 (preserved diagnostic) to 6.483e-7 at 2.15e-5 and 1.622e-7
  at 1.075e-5, below the unchanged 2e-6 tolerance. Rule 12/16 gradient
  refinement is 1.09e-14 times nominal; native rules 16/20 agree. This follow-up
  made 12 fresh configurations and reused 21 exact native checkpoints in 12.7 s.
- `empirical-standalone/result.json`: isolated CC/NC/EM values and finite-box
  JVP/VJP agree with the accepted receipts; no native modules, libraries,
  callbacks or native-file reads are used.
- `empirical-tests/receipt-002.json`: eight focused tests pass. The earlier
  combined map/empirical test warning exposed a Python-boolean status bug;
  a dedicated positive-result status regression now covers the fix.

All comparisons use the pinned GENIE source/libraries/configuration namespace,
fresh configurations with explicit override readback, x64 JAX, and the shared
compute lock. They are direct algorithm fixtures, not full-tune or event-sample
closure. Production kernels make no native calls and read no native files.

Raw attempt files are archived losslessly with original/archive SHA256 and
round-trip verification in `raw-archive.json`; canonical caches and receipts
remain unchanged. `empirical-seal.json` ties the accepted numerical/source
identities and standalone results together. Failed and superseded profiles
remain separate from this initial shape qualification.
