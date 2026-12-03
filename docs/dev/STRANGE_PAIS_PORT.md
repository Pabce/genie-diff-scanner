# Pais strange quasielastic density

The pure `strange_pais` and `qel_strange_form_factors` kernels follow the native
Pais/DeltaS expression with the BBA07 elastic and dipole axial providers.
They preserve its threshold-only kinematic predicate and selected hit-species
count, without adding an angular or Q² veto absent from the native density.
Values are GeV⁻⁴ per dQ²; stationary nuclear species are not a nuclear average.

The [bounded density seal](../../audit/full-port-execution-2026-10-31/strange-pais/density-seal-v1/seal.json)
covers 1,305 recorded states: three hyperons, six signed neutrino flavors,
CC/NC process branches, C12/Ar40/Pb208 targets, and explicit process/count
veto cases. Maximum native value discrepancy is 1.26×10⁻¹⁴; form-factor
components agree within 8.50×10⁻¹⁵.

All 43 common XML controls pass 86 two-step native derivative checks on twelve
C12 interior states. Maximum scaled discrepancy is 7.96×10⁻⁹ against the
unchanged 2×10⁻⁶ gate. Four focused tests and three isolated execution groups
pass. These isolated proofs check JVPs against saved Jacobians and the JVP/VJP
dot identity; they retain scalar contractions, rather than raw operator arrays
or a separate comparison of every VJP component.

The [independent review](../../audit/full-port-execution-2026-10-31/review-strange-pais/qualified-results-v1/result.json)
verified 174 native vectors and 4,674 rows, including a checked-observer bridge
that reproduces all 1,305 original row fields exactly. The 1,324-file seal also
includes the separately identified bounded scheduling continuation: it reused
the exact nominal values and full Jacobian and preserved the original campaign.

Other form-factor selectors, independent energy/mass derivatives, nuclear
motion, finite integrals, native totals and full tune composition remain open.
