# General DIS dependency port

The new `models.dis_structure` layer implements QPMDISStrucFunc and BYStrucFunc
with explicit GRV98LO or BYPDF dependencies. It returns dimensionless F1–F6 for
CC/NC neutrinos and antineutrinos and EM charged leptons. The original C12 DIS
implementation is unchanged. General cross sections, charm subtraction, AGKY
joins, nuclear folds, HEDIS and full tune composition remain in progress.

The owning native sources are QPMDISStrucFuncBase, BYStrucFunc, BYPDF, GRV98LO,
Algorithm::GetParam, NuclearUtils and KineUtils at pinned GENIE `b230cbdd`.
They are credited to the GENIE Collaboration, Costas Andreopoulos and the NeuGEN
contributors identified in those files. The exact external PDF data and ROOT
interpolation topology use the existing strict [GRV98 asset contract](RES_DIS.md).
No PDF values are bundled by this port.

The parameter tree keeps `structure` and `pdf` consumers separate. The common
structure controls are CKM-Vcd/Vcs/Vud/Vus, Charm-Mass, PDF-Q2min,
LowQ2CutoffF1F2 and WeinbergAngle. BY adds its eight A/B, sea and valence controls.
BYPDF adds BY-X0/X1/X2 and its own PDF-Q2min. These coordinates are not all active
in every channel: CKM/charm enter CC, WeinbergAngle enters NC, and nested PDF
floors can make the lower floor inactive in a given profile.

Native `GetParam` descends through subalgorithms when a consumer has no local
key. In the default graph, both floors inherit the GRV98 registry's PDF-Q2min.
The native adapter exports the whole selected chain; the validator resolves it
using the source precedence. XML can also add local overrides to the consuming
algorithms. The derivative campaign explicitly sets both consumer floors, so a
single-consumer perturbation cannot silently change the other. A nominal tune
manifest must preserve the actual source sharing; it must not infer independent
default coordinates merely from the two consumer occurrences.

Discrete controls retain native IncludeR, IncludeNuclMod, Use2016Corrections,
Charm-Prod-Off and selected PDF algorithm behavior. Unsupported PDF backends
raise an explicit error. The port preserves separate quark/sea masks, neutron
u/d exchange after K factors, charm slow rescaling, native nuclear-factor A
branches, and the distinct legacy/2016 structure relations. NC antineutrino
signs already enter F3 in this layer. GRV98's sixth returned table component is
the gluon: charm is exactly zero for this backend and is never filled with the
gluon value. The charmed light-quark density still changes through slow rescaling.

All ordinary and slow-rescaled lookup coordinates, correction factors and
normalizations remain inside ordinary AD. The fixed GRV98 PDF floor has a real
jump at Q²=0.8: it evaluates 0.80001 at or below the floor. Default-floor
two-sided derivatives are therefore not claimed. `dis_structure_domain` exposes
a conservative guard for all XML coordinates at clipping, charm-threshold and
PDF interpolation-cell boundaries. It does not establish a finite safe step or
a rigorous derivative error bound; validation perturbations must remain in the
same smooth cell. Selected inactive directions can be defined where this
conservative all-coordinate guard rejects a full Jacobian.

The [initial native pilot](../../audit/full-port-execution-2026-10-31/dis-general/structure-pilot-v2/summary.json)
passes 24 points per model across EM/CC/NC, both signs and target branches with
maximum scaled value error below 9e-16. Its first attempt preserved an incomplete
registry export: PDF-Q2min was absent locally and had to be resolved from the
selected base PDF. That diagnostic is not promoted.

The [XML/configuration campaign](../../audit/full-port-execution-2026-10-31/dis-general/structure-xml-v2/summary.json)
passes 137 fresh native configurations, replayed from verified native receipts
after the independent review repair. It checks all 20 BY/BYPDF consumer
coordinates, both cutoff orderings, and all eight QPM coordinates at two finite-
difference steps. Maximum scaled derivative error is 1.57e-9 against a 3e-5 gate.
Fourteen configurations check individual/combined switches and cross-selected
PDF providers. Native and standalone perturbed values are checked at every step;
resolved parameter readback verifies the intended consumer override.

The [expanded domain campaign](../../audit/full-port-execution-2026-10-31/dis-general/structure-domains-v2/summary.json)
passes 734 native points per model across all charged-lepton and neutrino flavors,
target branches, quark/sea selections, nuclear flags, PDF clamps and off-shell hit
masses. Maximum scaled residuals are 9.18e-13 for BY and 2.27e-12 for QPM.
Eleven focused tests pass. Twelve [isolated cases](../../audit/full-port-execution-2026-10-31/dis-general/standalone-v2/result.json)
pass eager/JIT values and JVP/VJP checks with no native imports, processes,
images or reference reads. The complete clean process takes 7.8 seconds; this is
an execution check, not a production throughput claim.

[Independent review](../../audit/full-port-execution-2026-10-31/review-dis-structure/REVIEW.md)
found an inactive-charm PDF evaluation that could turn valid values into NaNs.
The repaired branch avoids that evaluation and supplies neutral traced inputs
for batched AD. An independent actual-asset singular-unused-PDF case passes five
fresh native configurations, both AD modes and two finite-difference steps.
Its maximum scaled derivative residual is 1.85e-7. All ordinary XML and domain
fixtures were then replayed with the repaired source; the original evidence is
retained. No review findings remain within this F1–F6 dependency scope.

These are structure-function fixtures, not DIS cross-section or integral
qualification. The full P15 package remains open.

Source audit findings for the next cross-section layer must be preserved:
QPMDISPXSec loads DIS-NC-XSecScale but applies DIS-EM-XSecScale on its NC branch;
its assume-free return occurs before species scaling and charm subtraction.
The selected AivazisCharmPXSecLO uses its source's `(1+Q²/MW²)²` factor. These
behaviors require direct native checks; the port must not silently replace them
with preferred formulas or treat loaded-but-unused controls as active.
