# Inverse beta decay profiles

The pure JAX/x64 module `models/ibd.py` adds Strumia–Vissani free-nucleon IBD,
the KLV oxygen total-only contract and pinned IBD map selection. GENIE and ROOT
are development references only. This closes these recorded profiles, not all
P17 or a complete tune. Existing C12 code and its 36 XML controls are unchanged.

## Free Strumia–Vissani

The direct `StrumiaVissaniIBDPXSec/Default` profile supports electron
antineutrinos on protons and electron neutrinos on neutrons. The six active XML
coordinates are `CabibboAngle`, `QEL-FA0`, `QEL-Ma`, `QEL-Mv`,
`AnomMagnMoment-P` and `AnomMagnMoment-N`. The form-factor, matrix-element,
radiative and neutron final-state Coulomb factors all remain live. The native
rounded numerical coefficients and mean-nucleon-mass conventions are preserved.

Compile-time GF, alpha and particle masses are explicit low-level inputs, not
misclassified XML controls. The native formula constants and KPhaseSpace PDG
masses are separate inputs even though they coincide in the pinned reference.
Inherited registry GF/alpha names are not read by this model; fresh overrides
confirm unchanged predictions. `EpsilonMag` controls native assertion thresholds
and the integrator controls numerical accuracy; neither is a fit column.

Native `XSec` checks the beam-energy threshold and upper cutoff
`(m_p+m_n)/4`, but does **not** test Q² against the physical interval.
`strumia_vissani_native_dq2` exposes that raw contract. The separately named
`supported_dq2` and `integral` apply native KPhaseSpace's massive limits and
1e-10 GeV² floor. The total agrees with the native QELXSec provider. Assertions
outside their numeric domain become invalid values, not fabricated zeros.
The exothermic neutrino-neutron threshold is zero, but the native denominator
assertion excludes sufficiently tiny positive energies. No arbitrary low-energy
continuation is asserted.

The physical outgoing-lepton spectrum is an analytic delta measure in total
lepton energy and cosine. The energy density includes the exact `2*m_initial`
Jacobian. Finite energy bins push forward to live Q² bounds. No ordinary 2D
density or artificial angular smearing is introduced. General energy-and-angle
rectangles and flux composition belong to subsequent shared projection work.

The [native receipt](../../audit/full-port-execution-2026-10-31/ibd/qualification-v2/summary.json)
checks 76 point values and 22 native totals across both channels and energies
1e-5, .001, .0018, .00181, .002, .005, .02, .08, .2, .46 and .48 GeV. Points
include four interior Q² fractions where support exists, threshold zeros and
the upper-cutoff zero. Maximum relative point/total differences are
6.41e-15/6.99e-15. All six coordinates pass two-step fresh-process native finite
differences, including total derivatives; the maximum derivative difference
scaled by the nominal value is 2.44e-7. Independent 64/128-node value and
derivative refinement differences are about 1.1e-14 and 9.7e-15.

A coarse 2e-4 relative finite-difference step failed the unchanged derivative
gate in a low-rate high-Q² corner. The retained step study shows convergence
with 5e-5 and 1.25e-5 steps. No physics, native value, or acceptance threshold was
altered. This is local coefficient-neighborhood qualification; new parameter/
energy domains require fresh refinement. Exact thresholds, cutoff ties and
competing bin-boundary equalities have no asserted two-sided derivative.

## KLV oxygen and native map

`oxygen_total` consumes explicit native table knots and totals and reproduces
ROOT TSpline3's default nonuniform not-a-knot rule using pure JAX. The source
tabulations are fixed model assets, not an emulator fitted to scanner outputs.
The production module contains no table payload and performs no native reads.
The [local tables and provenance](../../audit/full-port-execution-2026-10-31/ibd/oxygen-v2/tables.json)
were exported at the exact native source knots. KLV has no active XML physics
parameters. O16 neutrino and antineutrino totals are supported over the native
15–100 and 11.4–100 MeV ranges respectively, with explicit endpoint cuts.

[Native checks](../../audit/full-port-execution-2026-10-31/ibd/oxygen-v2/summary.json)
cover all 41 knots, 129 sampled interpolation/support points and 39 interior
energy derivatives. Maximum scaled value difference is 5.3e-15. Native `XSec`
returns the placeholder constant one; it is explicitly not a physical density.
Only the total-only contract is implemented. The reusable `numerics/cubic.py`
keeps knots/values live and applies neither a positivity clamp nor a
zero-neighbor interpolation shortcut.

`select_native_ibd_model` preserves an upstream dispatch inconsistency:
`LoadConfig` inserts Z keys when `IsotopesUseSameModel=true`, but `SelectModel`
always searches by full nuclear PDG. Such refinements therefore remain inactive.
The [30-case map receipt](../../audit/full-port-execution-2026-10-31/ibd/map-v2/summary.json)
checks default, explicit-PDG and isotope modes through the native protected
selector exposed by an ordinary derived C++ access shim. The explicit-PDG O16
profile selects KLV; isotope mode falls back to Strumia–Vissani, which rejects
O16. That rejection is an unsupported selected model/target, not an accepted
physical zero. GENIE source is unchanged.

## Evidence and reproduction

Native configurations run in fresh processes with source/library/config/PDG
identities, loaded-image hashes, explicit XML precedence, periodic progress and
atomic verified checkpoints. Failed attempts remain archived. Production code
uses only explicit inputs and JAX. Targeted tests cover values, total/bin
operators, thresholds, malformed inputs, JVP/VJP and moving-energy derivatives.
The [final integration run](../../audit/full-port-execution-2026-10-31/ibd/integration-v2/stages.json)
passes 27 targeted tests and six isolated standalone fixture cases with native
imports, libraries, subprocesses and reference-tree reads forbidden.
[Independent review](../../audit/full-port-execution-2026-10-31/review-ibd/REVIEW.md)
verified the formulas and repaired negative-lepton-energy handling, integer
spline inputs, separate phase-space projection masses and reference-cache
configuration checks. V1 receipts retain their incomplete master/global XML
identity; V2 includes those files and active namespace membership. Even an empty
`GENIE_REWEIGHT` environment value is rejected because native code tests presence.

The [standalone manifest](../../config/free-ibd-strumia-vissani.json) records the six
XML values and the separate formula/phase-space constants without native imports.

```sh
.venv/bin/python scripts/build_ibd_reference.py
.venv/bin/python scripts/build_ibd_map_reference.py
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_ibd.py --output NEW_SV_DIR
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_ibd_oxygen.py --output NEW_OXYGEN_DIR
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_ibd_map.py --output NEW_MAP_DIR
.venv/bin/python -m pytest -q tests/test_ibd.py tests/test_cubic.py
```

Native authorship is credited to the GENIE Collaboration and Corey Reed;
the source cites Strumia/Vissani, Phys. Lett. B564 (2003), and
Kolbe/Langanke/Vogel, Phys. Rev. D66 (2002). This is local independent numerical
implementation and source-identified reference output. No publication or
redistribution permission is asserted.

## Checked source-domain extensions

The [versioned common interface](COMPILED_LEPTONIC_IBD.md) adds SV
energy/cosine rectangles, KLV total-only compilation and immutable native-map
routing. Explicit corrected isotope lookup is available as a distinct
policy. The literal default preserves native compatibility. The all-target
observer checks the loaded PDG target catalogue, and the source rule accounts
for every canonical key the native loader can visit. The native repeated
configuration diagnostic also retains its stale-refinement behavior.
