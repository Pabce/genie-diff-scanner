# Ordinary coherent-photon density

The pure [`photon_coherent`](../../src/genie_diff_scanner/models/photon_coherent.py) kernel
implements the recorded `PhotonCOHPXSec/Default` density in its native
`n1,n2,n3` chart, in GeV⁻² per nucleus. It preserves the native logarithmic
kinematic map, Born transverse/longitudinal amplitudes, Woods–Saxon form factor,
and Z² factor. The target mass is the native sum of proton and neutron masses,
not the ion's PDG mass. The assume-free-nucleon flag changes no factor here;
there is no additional species count or nuclear-motion fold.

There are no continuous owning XML controls. The numerical integrator selector
does not enter this density. Native masses, widths and constants are explicit
low-level inputs, but their variation is outside the present XML-phase seal.
The photon polynomials retain their pinned GENIE operation trees and source
attribution. Production execution uses only JAX and declared numerical inputs.

The [density seal](../../audit/full-port-execution-2026-10-31/photon-coherent/density-seal-v1/seal.json)
covers 216 native values: C12, Ar40 and Pb208; six signed neutrino flavors;
E=10⁴/10⁵ GeV; three recorded charts and both free-flag settings. Maximum
relative density discrepancy is 1.960e-12. The two native Born helpers at
the recorded native invariants agree within 2.860e-15, with matching zero masks.

Four energy/chart coordinates—log energy and additive n1/n2/n3 shifts—pass
eight two-step five-point checks on nine positive-neutrino E=10⁵ GeV states.
Maximum scaled discrepancy is 3.092e-9 against the unchanged 3e-5 gate.
Five focused tests and a nine-state isolated eager/JIT/JVP/VJP proof pass;
raw forward and four-component reverse products are retained and independently
checked against the saved complete Jacobian. Three recorded negative-discriminant
energies additionally give exact zero values and 3×3 forward/reverse Jacobians
under batching. That diagnostic is not a universal batching-domain certificate.

The [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-photon-coherent/qualified-results-v1/result.json)
reconstructs all 72 scalar derivative comparisons, the isolated products,
33 native vectors/504 rows and 102 loaded-image identities. The seal binds
572 files, including active XML membership and precedence. A reviewer-only
target-mass bit-identity check differed by one ULP for Ar40; the preserved
diagnostic uses a two-epsilon arithmetic check without changing scientific
gates. A later sealer bookkeeping failure referred to an absent optional report
filename; it is also retained and did not require repeating any calculation.

General raw derivatives remain unqualified outside these recorded checks.
The native cancellation order is retained, so bounded agreement does not
establish universal high-energy precision. Runtime-constant variations,
arbitrary endpoints, finite integrals, total integrators and full tunes remain
open. The separate PhotonRES process and its external tables are not covered.
