# High-energy Born weak helpers

`models/high_energy_born.py` implements the six native weak Born amplitude
expressions, the s/t/u invariants and the outgoing-neutrino phase bounds. The
complex-mass prescription retains positive imaginary W/Z widths and the native
interference and antineutrino expression ordering. The amplitude expressions
remain unclipped; the owning high-energy lepton models apply their own support
and positivity rules.

These helpers use explicit constants and PDG widths. The source-identified
native fixture has GF=1.16639e-5GeV^-2, MW=80.385GeV, MZ=91.1876GeV,
ΓW=2.07002GeV and ΓZ=2.48009GeV. They are not the low-energy lepton model's
XML weak parameters, nor the separate HEDIS XML masses. Callers must validate
inputs and supply their intended runtime identities.

The bounded qualification covers36 states over four energies, three angular
points and electron/muon/tau outgoing masses. Its324 invariant/amplitude scalar
values agree with direct native calls within2.848e-15. Energy, cosine, incoming
mass and outgoing mass each pass two five-point native finite differences,
with maximum scaled error1.840e-8 under the unchanged2e-6 gate. The original
coarser resonance-energy stencil failed4.698e-6 and remains preserved. The
successful continuation reused its nominal native output and saved AD.

Three focused tests and an isolated36-state eager/JIT/JVP/VJP proof pass.
Independent source review is under `review-high-energy-born`; the independent
saved-result review under `review-he-born-results` reconstructs all native
stencils and checks37 retained payloads/1,332 rows. Pure perturbed stencil
arrays were not saved, so their subsidiary error metric was not independently
recomputed. Native comparisons and saved AD were fully checked.

The seal is `he-lepton/born-seal-v1/seal.json` under the full-port audit. It
verifies620 source, runtime, configuration and evidence files. This helper
certificate does not qualify GLRES/HENuEl radiative densities, photon Born
amplitudes, totals, external-lepton projections or a complete tune. The raw
radiative consumers are separate ongoing work.
