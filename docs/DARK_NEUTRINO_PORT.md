# Bertuzzo dark-neutrino coherent density

The pure `dark_neutrino` kernel implements the native Bertuzzo density in
outgoing dark-neutrino energy, in GeV⁻³ per nucleus. It preserves the Engel
form factor, signed neutrino-flavor mixing, native recoil arithmetic and
kinematic validity. Target mass, PDG dark-neutrino mass, model XML mass and
integrator mass are explicit distinct consumers.

The [bounded density seal](../audit/full-port-execution-2026-10-31/dark-neutrino/density-seal-v1/seal.json)
covers324 native values: six signed flavors, C12/Ar40/Pb208, energies1/4/20GeV
and Q²=.01/.1/.5GeV², in two explicitly declared four-element mixing profiles.
Maximum native discrepancy is2.26×10⁻¹⁵. All eight common XML coordinates pass
32 two-step checks at48 positive C12 states; maximum scaled native derivative
discrepancy is1.81×10⁻¹⁰. Three tests and two isolated eager/JIT/JVP/VJP proofs
pass. The seal verifies927 files and70 native vectors containing1,914 rows.
An [independent review](../audit/full-port-execution-2026-10-31/review-dark-neutrino/qualified-results-v1/result.json)
reconstructs the saved stencils and checks native readbacks and runtime identities.

The unitarity profile derives the fourth mixing from the first three; its stored
fourth input is locally inert. The independent profile uses all four inputs.
The pinned native loader nevertheless reads the fourth stored element even when
unitarity is enabled. Its base CommonDark XML supplies only three elements, so
that exact configuration is not claimed to be deterministic or qualified. The
reference declares four elements explicitly. It also records the native-source
PDG extension required by this installed optional-build profile; the installed
GENIE source and configuration remain untouched.

The qualified XML perturbations change the common mass inputs shared by the PDG,
model and integrator consumers. Independent consumer overrides, finite integrals,
full totals and complete dark tunes remain separate work. Engel Q²=0 and light
nuclei outside its native square-root domain are unsupported. Negative native
responses remain unqualified diagnostics. Raw gradients require the recorded
domain evidence and do not themselves carry a numerical error certificate.

## Ordinary checked-density integrals

The [integral seal](../audit/full-port-execution-2026-10-31/dark-neutrino/integral-seal-v1/seal.json) qualifies 32 C12/Ar40 integrals at E=1/4 GeV for both muon-neutrino signs and both explicit four-element mixing profiles. Each profile includes the full native outgoing-energy range, with its Q²≤1 GeV² cap, and the finite Q²=[.02,.2] GeV² bin. The shifted-log-Q² rule retains the exact dEout=dQ²/(2M) measure and all live limits. Units are GeV⁻² per nucleus.

All eight common XML controls, log energy and both finite endpoints pass 44 native finite-difference checks. The largest scaled discrepancy is 3.316e-6, below the unchanged 3e-5 gate. Independent native outgoing-energy adaptive integration agrees within4.86e-11; 16→32 value and all-coordinate gradient refinement pass. Both isolated11-coordinate forward/reverse proofs pass. The original coarse lower-endpoint stencil failure is preserved; smaller steps reduce the discrepancy to6.94e-8. The original cancelled-relative dot check is also retained. Its replacement uses the independently saved Jacobian's absolute term sum, with unchanged2e-10 tolerance, and an additional componentwise reverse-product comparison; this method and the saved results have separate [independent review](../audit/full-port-execution-2026-10-31/review-dark-neutrino-integrals/qualified-results-v1/result.json).

This profile integrates the ordinary kinematically checked density with shared model, PDG and integrator masses. Native `COHDNuXSec::Integral` instead copies the interaction, skips both checks, and has a distinct default numerical tolerance contract. That actual total, independent mass-consumer variation, arbitrary geometries and complete tunes are not promoted by this seal.
