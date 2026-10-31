# QPM and Aivazis DIS cross sections

The direct QPM and Aivazis densities pass the bounded native value, XML
derivative and standalone checks below. The structure dependency is documented
in [GENERAL_DIS_PORT.md](GENERAL_DIS_PORT.md). This qualification does not cover
complete projections, nuclear folds or a full tune.

`models.dis_general.qpm_dxy` and `models.charm_dis.aivazis_dxy` implement the
native `QPMDISPXSec` and `AivazisCharmPXSecLO` differential measures in GeV^-2 per
unit Bjorken x per unit y. Energy is in the struck-nucleon rest frame. The
explicit model parameters and external GRV98 asset remain in pure JAX; no
native callback is part of production evaluation. The source equations are
credited to Costas Andreopoulos and the GENIE Collaboration at pinned commit
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.

The QPM parameter tree contains `xsec`, `structure`, `pdf`, `charm` and
`charm_pdf` consumer dictionaries. Charm has its own `charm` and `pdf` tree.
Consumer occurrences with the same key are not automatically shared. The
native default resolves a GRV98 charm PDF, and local numeric overrides isolate
the separate consumers in the derivative fixtures. If both native consumers
select the same BYPDF factory configuration, a resolved manifest must preserve
that alias; changing it cannot be represented as an independent native override.

The source's unusual behaviors are retained explicitly. QPM loads the NC scale
but applies the EM scale to its NC branch. Its assume-free return precedes all
top-level scale factors and charm subtraction. The structure nuclear factor is
already disabled by that flag. Aivazis uses a growing `(1+Q²/MW²)²` factor;
this port does not substitute a propagator formula from a different model.
Direct charm is inclusive weak production, with a zero NC branch; it has no EM
profile. QPM applies its final nonnegative clamp for all three currents after
scaling and any charm subtraction; an independent negative-scale check verifies
that EM and NC retain this clamp. Quark/sea masks and the removal of antineutrino valence contributions
remain separate from species multiplicity.

There are two distinct nucleon masses in the pinned implementation. `mass`
means `HitNucP4.M()`, including an off-shell state. It controls phase-space
checks, the stored Q²/W coordinates and the QPM structure-function input.
`nucleon_mass` is the PDG mass returned by `Target::HitNucMass()`; it controls
the QPM front factor/mass terms/recomputed propagator Q² and Aivazis' internal
Q² and slow-rescaling variable. The default proton/neutron values were verified
against an existing native PDG export with matching runtime and PDG identities:
[pdg-mass-context.json](../audit/full-port-execution-2026-10-31/dis-general/pdg-mass-context.json).
The expanded off-shell fixture found this distinction; its initial failed
comparison is preserved. It is not a reason to substitute one mass everywhere.

`models.inelastic_phase_space` preserves native strict energy thresholds,
W bounds and fixed-W Q² bounds, including the massive EM convention and the
resolved EM Q² floor. A physical zero is separate from malformed numeric input.
Inactive PDF/structure branches use finite traced inputs so batched AD does not
receive NaNs from an expression the native routine would have skipped.

Ordinary XML derivatives are qualified only at the sampled smooth points.
At an exact pre-scale or final `max(0,...)` tie, raw array AD can choose a
symmetric half-slope; that is not a unique physical derivative. The existing
structure-only smoothness guard does not certify these full cross-section
clamps. A complete cross-section domain/status adapter remains required work.

## Accepted differential evidence

The [density seal](../audit/full-port-execution-2026-10-31/dis-general/xsec-seal.json)
locks the implementation, native fixtures and independent review. Its scope is
sampled direct densities and smooth XML derivatives, with the following checks:

- [XML qualification](../audit/full-port-execution-2026-10-31/dis-general/xsec-xml-v3/summary.json):
  38 charm points with three GRV98 or seven BYPDF coordinates, and 56 QPM points
  with 27 represented consumer coordinates. Every coordinate has native finite
  differences at two steps; the largest scaled discrepancy is 4.37e-8. Six
  discrete profiles additionally check 216 points each, including the early
  assume-free return and the no-nuclear-correction flag.
- [Domain matrix](../audit/full-port-execution-2026-10-31/dis-general/xsec-domains-v2/summary.json):
  674 charm and 1,010 QPM points cover flavors, currents, eight target choices,
  quark/sea selections, flags, boundary zeros and off-shell mass. Maximum relative
  discrepancies are 8.45e-16 and 8.35e-15, respectively. Exact structural grouping
  reduces pure compilation; every native row remains independently compared.
- [Reversed consumer floors](../audit/full-port-execution-2026-10-31/dis-general/xsec-child-cutoff-v1/summary.json)
  exercise the active BYPDF floor when the SF floor is lower. The
  [shared-PDF profile](../audit/full-port-execution-2026-10-31/dis-general/xsec-shared-pdf-v1/summary.json)
  verifies all four aliased controls when both consumers resolve the same native
  factory instance. Their two-step scaled discrepancies are at most 2.02e-10.
- [Independent review](../audit/full-port-execution-2026-10-31/review-dis-general/REVIEW.md)
  verifies native equations, support and off-shell mass separation, and records
  the repaired final-clamp finding. It explicitly excludes total integration.
- [Standalone execution](../audit/full-port-execution-2026-10-31/dis-general/xsec-standalone-v1/result.json)
  checks 20 isolated eager/JIT cases, XML JVP/VJP and the explicit external PDF
  asset, with no native imports, calls, loaded images or reference-tree reads.
  [Focused tests](../audit/full-port-execution-2026-10-31/dis-general/xsec-tests-v1/summary.json)
  verify the final implementation separately.

The first XML run is retained as a diagnostic because processing source changed
while it ran; v3 reuses the immutable native vectors and verifies the final
processing hashes. The first expanded domain run is retained with its genuine
off-shell mismatch. Neither failed/diagnostic run is promoted.

The [CPU benchmark](../audit/full-port-execution-2026-10-31/dis-general/xsec-performance-v1/summary.json)
measures the same bounded density batches: 38 charm points take approximately
50 microseconds for warm values and 46 microseconds for a three-column Jacobian;
56 QPM points take 75 and 198 microseconds for values and a 27-column Jacobian.
QPM cold value/Jacobian compilation and execution take about 1.04/2.19 seconds.
Preparation, JVP and VJP timings are stored separately. These are elementary
kernel measurements, not inclusive-observable or fit throughput.

`models.dis_integrals` is a new, unqualified projection prototype. It integrates
in Q² then x and carries the xy Jacobian explicitly. PDF-cell boundaries,
Bodek–Yang inverses, slow-charm thresholds and PDF floors remain live under AD.
It must pass independent native quadrature, moving-boundary derivatives and
value/gradient refinement before use. Its deterministic projection is separate
from GENIE's configured total integrator (the pinned default is adaptive).
KNO/AGKY suppression, HEDIS and full nuclear folding remain separate required work.

The native DISXSec total contract needs separate verification. In its fresh
integration path it forces `kINoNuclearCorrection` and `kISkipProcessChk` on the
copied interaction. The former changes the nuclear structure correction; the
latter also reaches nested charm calls. Source inspection indicates that an EM
charm call can bypass Aivazis' weak-process validation in this path, although the
direct EM call is rejected. This must be checked as a separately identified
native-total behavior, not silently applied to the reviewed direct density.
