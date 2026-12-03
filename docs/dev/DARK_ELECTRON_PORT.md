# Bounded native dark-electron density

`models.dark_electron` implements the raw DMElectron density for fermion and
scalar velocity modes, with all six XML charges/coupling explicit. The native
coordinate is outgoing dark-particle energy divided by incoming energy.

The [density seal](../../audit/full-port-execution-2026-10-31/dark-electron/density-seal-v1/seal.json)
qualifies 768 recorded signed values across positive hydrogen-ion, C12 and Ar40
targets, both probe signs, free-electron bits, and nominal/chiral charge profiles.
The 324 negative native responses remain signed diagnostics with `UNQUALIFIED`
status. They are not accepted physical rates.

For the two chiral velocity profiles, all six XML controls pass two native
finite-difference steps at 24 positive C12 states each. The largest scaled
residual is 1.001e-8. Inactive charge branches remain explicit. Four focused
tests and two isolated eager/JIT/JVP/VJP proofs pass. The
[independent review](../../audit/full-port-execution-2026-10-31/review-dark-electron/density-results/result.json)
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

The [finite/native-YLim integral seal](../../audit/full-port-execution-2026-10-31/dark-electron/integral-seal-v1/seal.json)
now covers32 C12 integrals in the two declared chiral velocity modes, with both
signed probes at energies.2/1/10/100GeV. All six XML coordinates, energy and
both finite-bin endpoints pass36 two-step native derivative checks; maximum
scaled discrepancy is2.21×10⁻¹⁰. Order16→32 refinement is below1.60×10⁻¹⁵ for
values and6.29×10⁻¹⁵ for all nine derivatives. Two isolated forward/reverse
proofs pass. Independent adaptive integration and the checked-observer bridge
are recorded separately;64 bridge rows are bit-identical.

The [independent review](../../audit/full-port-execution-2026-10-31/review-dark-electron-integrals/qualified-results-v1/result.json)
verifies152 native vectors and2,432 rows; the seal verifies1,341 files. PDG masses
remain fixed at.1/.3GeV. These are projections of the native density over finite
or native YLim domains. The native `Integral` provider's Interaction-copy and
numerical settings, mass derivatives and complete dark tunes remain separate.

## Actual fresh native totals

The [fresh-total seal](../../audit/full-port-execution-2026-10-31/dark-electron/total-seal-v1/seal.json) adds the actual `DMElectronPXSec::Integral`/`DMElectronXSec` path at 32 positive C12 totals in the two recorded chiral velocity profiles. All six XML coordinates and log energy pass 28 two-step native checks; maximum scaled derivative discrepancy is 1.105e-10 and native value discrepancy is 1.77e-15. The 16→32 rule refinement and both isolated seven-coordinate proofs pass. [Independent saved-result review](../../audit/full-port-execution-2026-10-31/review-dark-electron-totals-results/result.json) verifies all 114 native vectors, 1,824 rows and the exact prior-integral value/Jacobian bridge. It verifies the isolated proof receipts and stored metrics; it does not claim a new AD replay.

The native integrator copies the Interaction and drops the incoming assume-free-electron bit. Both input-bit choices therefore retain target Z and give bit-identical totals in this profile. The separate `dark_electron_totals` wrapper preserves that behavior, while the density and ordinary finite-bin APIs keep their own bit semantics. The native numerical settings remain the resolved Default settings; prior independently refined YLim integrals establish the bounded numerical comparison. Fixed PDG masses are .1/.3 GeV. Near-mass limits, PDG-mass derivatives, alternative numerical algorithms, cache histories and complete dark tunes remain unqualified. A reviewed bounded scheduler resumed exact saved work; the original logs, all 331 pre-resume artifacts and recovery receipts are preserved.
