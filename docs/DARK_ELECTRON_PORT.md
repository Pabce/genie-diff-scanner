# Bounded native dark-electron density

`models.dark_electron` implements the raw DMElectron density for fermion and
scalar velocity modes, with all six XML charges/coupling explicit. The native
coordinate is outgoing dark-particle energy divided by incoming energy.

The [density seal](../audit/full-port-execution-2026-10-31/dark-electron/density-seal-v1/seal.json)
qualifies 768 recorded signed values across positive hydrogen-ion, C12 and Ar40
targets, both probe signs, free-electron bits, and nominal/chiral charge profiles.
The 324 negative native responses remain signed diagnostics with `UNQUALIFIED`
status. They are not accepted physical rates.

For the two chiral velocity profiles, all six XML controls pass two native
finite-difference steps at 24 positive C12 states each. The largest scaled
residual is 1.001e-8. Inactive charge branches remain explicit. Four focused
tests and two isolated eager/JIT/JVP/VJP proofs pass. The
[independent review](../audit/full-port-execution-2026-10-31/review-dark-electron/density-results/result.json)
checks 56 native vectors, 1,984 rows, exact input/configuration readbacks and
103 loaded-image identities.

The reference uses the separately built optional BDM library and an explicitly
recorded ROOT antiparticle registration. Dark/mediator PDG masses are fixed at
0.1/0.3 GeV in this seal. It does not qualify mass or energy derivatives,
finite intervals, native total-provider behavior, or a complete tune. The raw
finite-y routine remains under separate numerical qualification and reports
unknown error and unqualified gradients.

The native total provider copies its interaction and does not preserve the
free-electron bit in this reference. Its integration limits and numerical policy
are separate from the raw density contract; total equivalence is not inferred.

The [finite/native-YLim integral seal](../audit/full-port-execution-2026-10-31/dark-electron/integral-seal-v1/seal.json)
now covers32 C12 integrals in the two declared chiral velocity modes, with both
signed probes at energies.2/1/10/100GeV. All six XML coordinates, energy and
both finite-bin endpoints pass36 two-step native derivative checks; maximum
scaled discrepancy is2.21×10⁻¹⁰. Order16→32 refinement is below1.60×10⁻¹⁵ for
values and6.29×10⁻¹⁵ for all nine derivatives. Two isolated forward/reverse
proofs pass. Independent adaptive integration and the checked-observer bridge
are recorded separately;64 bridge rows are bit-identical.

The [independent review](../audit/full-port-execution-2026-10-31/review-dark-electron-integrals/qualified-results-v1/result.json)
verifies152 native vectors and2,432 rows; the seal verifies1,341 files. PDG masses
remain fixed at.1/.3GeV. These are projections of the native density over finite
or native YLim domains. The native `Integral` provider's Interaction-copy and
numerical settings, mass derivatives and complete dark tunes remain separate.
