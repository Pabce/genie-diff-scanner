# General named SuSAv2 QE

`qel_susav2_general` implements the explicit `SuSAv2QELPXSec/SuSAv2`
configuration (`Model-Config=1`) with parameterized tensor contraction, target
scaling and optional Q-value translation. The original C12 implementation is
unchanged. This page records bounded evidence; a full named tune is not qualified.

The scalar point measure is d²σ/dTl/dcos(theta_l), GeV^-3 per nucleus and selected
hit species. `Prediction` has a leading component axis. Positive electron p/n
and all six signed neutrino CC flavors have explicit profiles. The native
non-SuSA electron-zero routes, NC process and other charged leptons are separate
unfinished contracts, not silently substituted electron predictions.

The reference is the C12 tensor. The live shift is Eb(target)−Eb(C12); an
optional selected target/default QvalueShifter adds `(Q(C12)+shift)*relative`.
The native unshifted guard transfer applies the Q² cut. The contraction uses
the physical incoming momentum, including electron mass. Non-C12 scaling is
kF(C12)/kF(target), with proton entries for both lookup keys, followed by native
active species multiplicity. Weak ν/antiν use N/Z; EM p/n use Z/2 and N/2.
These are QE conventions, distinct from the MEC kF² and removal shifts.

Inputs retain all selected active XML identities: rate scale, CKM-Vud or the
explicit global EM Q² cut, target/reference removal energies, target/reference
Fermi-table coefficients and optional selected QvalueShifter. The Ar40 lookup
actually selects the Ca40 proton kF record; its parameter name preserves that
source identity. Shared C12 removal identities cancel algebraically rather than
being detached. Other removal entries are selected by the native target map.

The [point pilot](../../audit/full-port-execution-2026-10-31/qel-susav2-general/point-pilot-v2/summary.json)
contains 88 nominal/optional-shifter values on C12 and Ar40, electron p/n and
six signed neutrino flavors. Maximum relative discrepancy is 4.83e-15.
The [point derivative campaign](../../audit/full-port-execution-2026-10-31/qel-susav2-general/xml-points-v1/summary.json)
contains ten selected coordinates across eight positive C12/Ar40 electron-species
and signed-muon points. Nine non-cut coordinates pass two native steps. The
legacy EM cut column is superseded by the [actual-consumer proof](../../audit/full-port-execution-2026-10-31/qel-susav2-general/cut-point-proof-v2/summary.json),
which explicitly inserts the otherwise absent Kinematics registry, checks each
perturbed readback and confirms both locally zero point partials. The old
observer changed an unrelated override; the failed cut-closure evidence is
retained. Together these distinct receipts cover the ten stated coordinates,
without treating the optional registry as a nominal tune input.

`qel_susav2_integrals.integral` is a deterministic finite guard-(q0,q3) rectangle
projection, GeV^-2 per nucleus. Its live outer/table/support panels and inverse
physical-tensor knot map retain all boundary motion. Exact duplicate numerical
edges share a common tangent; physical coincidence and general geometry
partials remain unqualified. This is separate from native `MECXSec::Integral`.

The [bin value pilot](../../audit/full-port-execution-2026-10-31/qel-susav2-general/split-integral-pilot-v1/summary.json)
checks two Ar40 E=1 GeV optional-shifter bins: νμ CC n with
q0=[.12,.18], q3=[.45,.57] GeV and e− p with q0=[.015,.055],
q3=[.14,.29] GeV. The second intersects the live EM Q² cut. Native nested
adaptive integration reads original native tensor knots and calls the actual
native density; it uses an explicit global call cap and error-budget rejection.
Requested native tolerances 1e-7 and 1e-9 give identical values. Maximum native
relative discrepancy is 7.41e-13; pure Gauss4→8 value refinement is 2.01e-15.
The [bin derivative campaign](../../audit/full-port-execution-2026-10-31/qel-susav2-general/split-integral-xml-v3/summary.json)
passes all nine selected coordinates at two native steps (18 vector checks),
with maximum scaled discrepancy 1.096e-6 against the unchanged 3e-5 gate.
Pure Gauss4→8 gradient refinement is 1.64e-13. Its EM cut is an actual
consumer variation under a separately identified optional Kinematics registry.
Four isolated point/bin JIT/JVP/VJP checks and eight focused tests pass; the
execution proofs and native derivative evidence are recorded separately.
G21_11a lacks the Kinematics common set and native GetQ2MinEM otherwise uses
its .02 fallback. Explicit insertion of that optional set is not nominal tune
XML qualification. Both original observer failures are preserved.

Raw value status distinguishes malformed input, missing assets and numeric
failure from physical zero. Finite signed densities are retained. Raw derivative
status remains `UNQUALIFIED`; numerical errors are NaN until a separate estimate
exists. Saved finite-rule receipts certify only their explicit domains.

Original assets are explicit inputs. The weak C12 QE tensor is complete. The
existing `g21_verified_zero_tail` policy handles the two exact, hash-locked EM
species files with their audited missing final zero row; original files are not
changed. No arbitrary malformed/truncated tensor is accepted under this policy.

Failures and repairs remain inspectable:

- The [proton lookup bridge](../../audit/full-port-execution-2026-10-31/qel-susav2-general/proton-lookup-repair-v1/result.json)
  fixes the host resolver when supplied a neutron-tagged target, with all88
  accepted fixtures unchanged.
- A [fresh Default construction](../../audit/full-port-execution-2026-10-31/qel-susav2-general/default-construction-v1/result.json)
  fails on missing `Model-Config` under normal G21 XML precedence. It is a
  configuration failure, not a valid zero cross section.
- The original unsplit ROOT2D electron run returns zero/status0 at999991 of
  1000000 evaluations with nonzero estimated error4.94e-7; its failed
  [v2 receipt](../../audit/full-port-execution-2026-10-31/qel-susav2-general/integral-pilot-v2/em-cut-native-1e-07.json)
  is retained. It is not accepted physics. The earlier weak coarse-tolerance
  refinement failure is also preserved.
- A separately versioned checked point observer rejects unknown Fermi-table
  names before native fallback. The original observer remains available for
  exact historical request replay; all its accepted fixtures requested SuSA.

Other targets/table selectors, CRPA/HF/PW/hybrid configurations, native total
integration, broader point/bin/geometry domains and complete tune composition
remain separate work. The new CRPA/HF/hybrid module is currently raw and does
not broaden this named config1 evidence.

The [integrity seal](../../audit/full-port-execution-2026-10-31/qel-susav2-general/seal-v1/seal.json)
verifies 90 native vectors / 614 rows, all loaded-image and active XML identities,
exported-payload links, two-step derivative arithmetic, native status/error/cap
checks, refinement and isolated input/source provenance. It retains superseded
cut diagnostics among the verified records without promoting those columns.
Maximum accepted point derivative discrepancy is 4.02e-10.
The [independent result review](../../audit/full-port-execution-2026-10-31/review-qel-susav2-results/result.json)
recomputes every accepted derivative metric and verifies the native/standalone
provenance without new scientific runs.
