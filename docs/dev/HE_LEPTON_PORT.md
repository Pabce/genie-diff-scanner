# High-energy lepton radiative densities

The pure `high_energy_lepton` module implements the ordinary native GLRES and
HENuEl densities in n1,n2, using the separately validated Born helpers. The
eleven channels follow the native interaction generator: four anti-electron
neutrino Glashow final states, three charged-current neutrino channels and
four muon/tau neutrino or antineutrino neutral-current channels. Values are
GeV⁻² per unit n1 per unit n2. Target electron multiplicity and the native
assume-free-electron bit are preserved.

The [bounded density seal](../../audit/full-port-execution-2026-10-31/he-lepton/density-seal-v1/seal.json)
covers 1,188 nominal points with free-proton-ion, C12 and assume-free-electron
profiles at four energies. Maximum native discrepancy is 3.13×10⁻¹⁵, with
identical zero masks. At 396 C12 points, all energy, n1, n2 and applicable
GLRES Wmin partials pass 74 two-step native finite-difference checks; maximum
scaled discrepancy is 5.55×10⁻¹⁰. Four focused tests and three isolated
eager/JIT/JVP/VJP groups cover all eleven channels without native physics
runtime access. The seal verifies 1,223 files and 112 retained native vectors.

An [independent review](../../audit/full-port-execution-2026-10-31/review-he-lepton-density-results/result.json)
reconstructed all saved native and pure stencils and checked runtime/XML
identities. The original bare-PDG2212 target mismatch is preserved as failed
evidence; the accepted target is the native free-proton ion1000010010.

The domain is the regular open radiative square, with native positive-zeta
radiation and configured phase-space cuts. Fixed native Born constants and
PDG widths are explicit inputs, not newly claimed XML controls. General endpoint
derivatives, zero radiator exponent and support-opening ties are not qualified. The
sampled Wmin point partials are zero away from the cut; this does not validate
moving support at the density level. The inner n2 projection is qualified
separately below; outer integrals, photon channels and complete tunes remain
unfinished. Raw gradients retain
UNQUALIFIED status, and raw numerical error is unknown.

The [inner projection seal](../../audit/full-port-execution-2026-10-31/he-lepton/projection-seal-v1/seal.json)
covers 110 fixed-n1 C12 integrals across all eleven channels, with units of
GeV⁻² per unit n1. Live phase-space, Wmin, pole and CCV amplitude-zero panels
are retained. Order64→128 refinement is below5.42×10⁻⁹ for values and2.85×10⁻⁸
for scaled gradients. Three independently refined native adaptive tolerances
agree within4.74×10⁻¹². All52 two-step energy, n1 and applicable Wmin derivative
checks pass, with maximum scaled discrepancy3.98×10⁻⁸.

Three focused geometry tests and three isolated eager/JIT/JVP/VJP groups pass.
The [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-he-lepton-projection/qualified-results-v1/result.json)
verifies176 native vectors and78,017 rows. The seal verifies2,318 files, including
failed earlier rules. An additional132 native values validate the positive-zeta
n2=1 extension needed when transformed nodes round to that endpoint; this
provides no endpoint-derivative or n2=0 qualification. The initial unsplit
amplitude-root and coarse adaptive-tau failures remain preserved. Full outer
integration and fresh native total calculations require separate evidence.

## Reviewed deterministic full-chart integrals

All 11 recorded GLRES/HENuEl channels now have a separate
[outer-integral seal](../../audit/full-port-execution-2026-10-31/he-lepton/outer-seal-v1/seal.json)
and [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-he-lepton-outer-qualification/results-v2/result.json).
These are C12 full dn1 dn2 deterministic projections at E=6.32e6 GeV for
GLRES and E=1e4 GeV for HENuEl, with fixed Born/PDG constants. They qualify
15 coordinate occurrences (11 log-energy and four Wmin) with 30 two-step
native finite differences, maximum scaled error 5.985e-7. All 11 raw JVP/VJP
arrays pass in three isolated groups. The seal binds 1,174 identities and
145 selected native vectors (146 cached vectors), with 102 loaded images.

Outer 8→16 and inner 128→256 value/full-gradient refinements are checked,
alongside independent nested adaptive native integrations. The original native
cap failure and the coarse .001 log-energy stencil failure are preserved.
The separately reviewed .00025/.0000625 continuation passes unchanged gates;
nominal scientific checkpoints were reused with exact identities. These checks
do not make quadrature error estimates rigorous, prove broad-energy convergence,
or qualify the literal stochastic native Integral. Locally zero Wmin derivatives
remain local statements; complete high-energy tunes remain open.
