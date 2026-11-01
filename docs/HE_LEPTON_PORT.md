# High-energy lepton radiative densities

The pure `high_energy_lepton` module implements the ordinary native GLRES and
HENuEl densities in n1,n2, using the separately validated Born helpers. The
eleven channels follow the native interaction generator: four anti-electron
neutrino Glashow final states, three charged-current neutrino channels and
four muon/tau neutrino or antineutrino neutral-current channels. Values are
GeV⁻² per unit n1 per unit n2. Target electron multiplicity and the native
assume-free-electron bit are preserved.

The [bounded density seal](../audit/full-port-execution-2026-10-31/he-lepton/density-seal-v1/seal.json)
covers 1,188 nominal points with free-proton-ion, C12 and assume-free-electron
profiles at four energies. Maximum native discrepancy is 3.13×10⁻¹⁵, with
identical zero masks. At 396 C12 points, all energy, n1, n2 and applicable
GLRES Wmin partials pass 74 two-step native finite-difference checks; maximum
scaled discrepancy is 5.55×10⁻¹⁰. Four focused tests and three isolated
eager/JIT/JVP/VJP groups cover all eleven channels without native physics
runtime access. The seal verifies 1,223 files and 112 retained native vectors.

An [independent review](../audit/full-port-execution-2026-10-31/review-he-lepton-density-results/result.json)
reconstructed all saved native and pure stencils and checked runtime/XML
identities. The original bare-PDG2212 target mismatch is preserved as failed
evidence; the accepted target is the native free-proton ion1000010010.

The domain is the regular open radiative square, with native positive-zeta
radiation and configured phase-space cuts. Fixed native Born constants and
PDG widths are explicit inputs, not newly claimed XML controls. Endpoints,
zero radiator exponent and support-opening ties are not qualified. The
sampled Wmin point partials are zero away from the cut; this does not validate
moving support. Inner n2 projections, angular integrals, photon channels and
complete tunes remain separate unfinished work. Raw gradients retain
UNQUALIFIED status, and raw numerical error is unknown.
