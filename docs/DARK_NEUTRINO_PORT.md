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
