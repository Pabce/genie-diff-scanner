# Bertuzzo dark-neutrino coherent density

The pure `dark_neutrino` kernel implements the native Bertuzzo density in
outgoing dark-neutrino energy, in GeV⁻³ per nucleus. It preserves the Engel
form factor, signed neutrino-flavor mixing, native recoil arithmetic and
kinematic validity. Target mass, PDG dark-neutrino mass, model XML mass and
integrator mass are explicit distinct consumers.

The [bounded density seal](../../audit/full-port-execution-2026-10-31/dark-neutrino/density-seal-v1/seal.json)
covers324 native values: six signed flavors, C12/Ar40/Pb208, energies1/4/20GeV
and Q²=.01/.1/.5GeV², in two explicitly declared four-element mixing profiles.
Maximum native discrepancy is2.26×10⁻¹⁵. All eight common XML coordinates pass
32 two-step checks at48 positive C12 states; maximum scaled native derivative
discrepancy is1.81×10⁻¹⁰. Three tests and two isolated eager/JIT/JVP/VJP proofs
pass. The seal verifies927 files and70 native vectors containing1,914 rows.
An [independent review](../../audit/full-port-execution-2026-10-31/review-dark-neutrino/qualified-results-v1/result.json)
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

The [integral seal](../../audit/full-port-execution-2026-10-31/dark-neutrino/integral-seal-v1/seal.json) qualifies 32 C12/Ar40 integrals at E=1/4 GeV for both muon-neutrino signs and both explicit four-element mixing profiles. Each profile includes the full native outgoing-energy range, with its Q²≤1 GeV² cap, and the finite Q²=[.02,.2] GeV² bin. The shifted-log-Q² rule retains the exact dEout=dQ²/(2M) measure and all live limits. Units are GeV⁻² per nucleus.

All eight common XML controls, log energy and both finite endpoints pass 44 native finite-difference checks. The largest scaled discrepancy is 3.316e-6, below the unchanged 3e-5 gate. Independent native outgoing-energy adaptive integration agrees within4.86e-11; 16→32 value and all-coordinate gradient refinement pass. Both isolated11-coordinate forward/reverse proofs pass. The original coarse lower-endpoint stencil failure is preserved; smaller steps reduce the discrepancy to6.94e-8. The original cancelled-relative dot check is also retained. Its replacement uses the independently saved Jacobian's absolute term sum, with unchanged2e-10 tolerance, and an additional componentwise reverse-product comparison; this method and the saved results have separate [independent review](../../audit/full-port-execution-2026-10-31/review-dark-neutrino-integrals/qualified-results-v1/result.json).

This profile integrates the ordinary kinematically checked density with shared model, PDG and integrator masses. Native `COHDNuXSec::Integral` instead copies the interaction, skips both checks, and has a distinct default numerical tolerance contract. That actual total, independent mass-consumer variation, arbitrary geometries and complete tunes are not promoted by this seal.

## Literal native Default totals

The separate [literal-total seal](../../audit/full-port-execution-2026-10-31/dark-neutrino/total-seal-v1/seal.json)
qualifies the recorded native `COHDNuXSec/Default` procedure for 32 C12/Ar40
states at E=1/4 GeV and both muon-neutrino signs. It retains the skipped process
and kinematics checks, transformed integration range, and native QAG settings:
relative tolerance 1e-5, absolute tolerance `DBL_MAX`, and maximum 200 evaluations.
Every recorded nominal and perturbed case takes 93 evaluations. The pure result
is in GeV⁻² per nucleus; the observer records the native 10⁻³⁸ cm² conversion.

Four profiles separate unitarity-constrained and independent four-element
mixings from shared and independently varied model, PDG-threshold and integrator
masses. All 9/11 coordinates per profile, including log energy, pass 80 two-step
five-point native checks; maximum scaled discrepancy is 1.444e-6 against the
unchanged 3e-5 gate. Nominal values agree within 6.59e-16. Four focused tests and
four isolated eager/JIT/JVP/VJP proofs pass, with raw operator arrays retained.
The [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-dark-neutrino/total-qualified-results-v1/result.json)
reconstructs all stencils and operator products and checks 324 native vectors,
2,592 rows, 103 loaded images, source identities and active XML precedence.

This is equivalence to the recorded numerical procedure, not integral
convergence. Against the separately refined ordinary-density calculation,
the two common profiles differ by about 0.30949% and 0.024816%. The original
native-error-estimator equivalence check failed its 2e-11 gate (maximum
1.124e-10); its diagnostic and failure remain preserved and unqualified. A
reviewed status-only guard leaves all 32 values and complete Jacobians bitwise
unchanged and recognizes the local saturation branch; it does not certify all
branch topologies. The explicit four-element mixing and PDG-extension conditions
still apply. Broader domains and complete dark tunes remain open.
