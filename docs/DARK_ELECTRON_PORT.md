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
