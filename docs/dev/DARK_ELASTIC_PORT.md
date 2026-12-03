# Ahrens dark-matter elastic density

The pure `dark_elastic` kernel follows the free stationary-nucleon branch of
`AhrensDMELPXSec`, with all twenty owning XML reads, including inactive DMEL-Mp.
PDG dark and mediator masses are separate explicit inputs. Values are GeV⁻⁴
per dQ² per free hit nucleon; nuclear suppression and motion are separate work.

The [bounded density seal](../../audit/full-port-execution-2026-10-31/dark-elastic/density-seal-v1/seal.json)
covers 320 ordinary native values with proton/neutron hits, dark particles and
antiparticles, four nominal/chiral configurations in velocity modes 0 and 2,
and fixed PDG masses 0.1/0.3 GeV. It includes points outside native Q² support.
The maximum native value discrepancy is 1.62×10⁻¹⁵, with identical zero masks.

All twenty XML controls pass 80 two-step derivative checks on sixteen chiral
interior states. Maximum scaled discrepancy is 4.00×10⁻⁸ against the fixed
2×10⁻⁶ gate. Five focused tests and two isolated eager/JIT/JVP/VJP proofs pass;
the latter save raw operator arrays and compare every VJP component against
the saved Jacobian.

The [independent review](../../audit/full-port-execution-2026-10-31/review-dark-elastic-results/result.json)
verified 164 native vectors, 1,600 rows, 103 loaded images and 249 XML files,
including the optional native build identity. The seal contains 952 hashes.
The negative-Q² input guard retains the original source in an explicit bridge;
all accepted values and the two full 8×20 Jacobians remain bit-for-bit identical.

Nuclear suppression/provider composition, nuclear motion, PDG-mass derivatives,
finite integrals, native totals and full dark tunes remain unfinished.
