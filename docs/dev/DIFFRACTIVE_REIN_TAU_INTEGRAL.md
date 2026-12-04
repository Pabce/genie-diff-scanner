# Rein diffraction: bounded tau current-state total

This extension supplies a pure JAX total for the explicit stationary free-H1
ντ CC case at 5 GeV, with the phase and integrator `DFR-t-max` occurrences
bound to the same parameter. It uses the same current-state native density
and positive-pion-energy domain as the [muon profile](DIFFRACTIVE_REIN_INTEGRALS.md).
It does not qualify the history-dependent default `DFRXSec::Integral`.

`genie_diff_scanner.models.diffractive_rein_split_integrals.integral` accepts all three
continuous coordinates (`DFR-Ma`, `DFR-Beta`, `phase::DFR-t-max`), explicit
constants and the portable native pion table. Table values, boundaries,
normalizations and roots remain live inputs. The result is a named scalar
result, with value in GeV^-2 per free proton. Raw fixed-rule numerical error is
NaN; raw gradient status is UNQUALIFIED. The receipts below qualify only the
specified three XML derivatives at the recorded state and parameters.
Missing assets, invalid input, physical zero and unsupported kinematics keep
separate statuses. The positive-energy chart explicitly rejects an effective
cap at or above `4 M mπ`; it cannot represent native negative-pion-energy
reentry at larger caps.

The implementation integrates the sole Q²-dependent dipole factor exactly.
The remaining variables are |t| and pion momentum. It adds live numerical
panel cuts at lepton-ellipse, x/W/Q²-bound and lower-t-bound crossings. Their
quadratic and quartic polynomials are solved by the existing pure implicit
root helper. These roots only split panels: the original current-state
support remains authoritative. Redundant roots and exact duplicate cuts use
the existing common-edge tangent policy. The outer rule additionally splits
at the forward two-body onset for a minimal (lepton+pion) cluster and uses a
squared unit coordinate within each panel. This is an integration coordinate
choice, without an added physical veto or smoothing.

The separate native observer `diffractive_rein_crossings` uses GSL polynomial
roots as numerical cuts and native phase-space limits plus native XSec at
the Q² midpoint, multiplied by the exact dipole contraction. Its adaptive
rule is independent of the fixed JAX Gaussian rule. Every adaptive panel
records error estimate, status, evaluation count and cap. Neither those
estimates nor Gaussian refinement are model uncertainties or rigorous error
bounds.

Evidence is under
`audit/full-port-execution-2026-10-31/diffractive/`:

- `tau-support-panels-v3`: final 48→64 refinement gives relative value change
  5.65e-9 and maximum scaled XML-gradient change 1.60e-6. The original
  unsplit and lower-order failures remain in `tau-refinement-v1` and the
  earlier support-panel directories.
- `tau-native-pilot-v3`: independent adaptive tolerances 1e-8 and 1e-10 both
  finish with status zero below each cap. The fine native value is
  3.928102413857021e-15 GeV^-2, versus fixed-rule64 value
  3.9281024025073814e-15. Relative difference is 2.89e-9. The fine observer
  uses 28,628 adaptive evaluations and 423,728 native density calls.
  Earlier native observers in `tau-native-pilot-v1/v2` hit the tight-rule cap
  and remain failed evidence; their numerical profiles are not promoted.
- `integrals-tau-xml-v1`: fresh full-total finite differences for all three
  XML coordinates, at two steps each. Both t-cap registry occurrences are
  independently overridden/read back for the explicit shared binding.
  All six checks pass; the maximum scaled error is 1.61e-6.
  The source-locked runner keeps per-vector caches and coordinate checkpoints.
- `support-panels-tests-v3`: five tests cover independent polynomial and
  two-body identities, missing assets, invalid empty support, physical-zero
  gradients, unsupported large caps and raw derivative status. The first
  algebra test used a cancellation-prone floating-point expected expression;
  its failure is retained, and the independent expected identity now uses
  60-digit Decimal arithmetic. Production code did not change for that repair.
- `standalone-integrals-tau-v1`: isolated CPU x64 value/JVP/VJP execution with
  explicit JSON table/constants input, no GENIE/ROOT environment, imports,
  library images or attempted reference-file access.

The acceptance gates are unchanged from
`diffractive/integral-qualification-budgets.json`: value refinement and
independent native total relative error below 2e-6; scaled gradient refinement
and native two-step FD error below 2e-5. Gradient scaling is
`max(abs(parameter), 0.1)/abs(total)`. The native FD error estimate is reported
separately and required below 4e-6 on that scale; it is not substituted for
independent comparison or refinement.

The [tau seal](../../audit/full-port-execution-2026-10-31/diffractive/integrals-tau-seal-v1/seal.json) verifies the accepted source, numerical checks, native runtime/configuration identities and lossless archives.

This extends the separately sealed muon profile. Independent phase/integrator
cap bindings, arbitrary energy/target/geometry derivatives, arbitrary tables,
negative-pion-energy charts, finite bins, default native history and the
remaining coherent families remain open. Full P16 and named-tune closure are
not claimed.
