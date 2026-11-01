# Smith–Moniz nuclear total: bounded C12 qualification

The regular C12 total at E=8 GeV, SuSA Fermi table, removal energy 0.02 GeV,
and both muon-neutrino signs now has native value evidence and qualification
of all 46 represented partial derivatives. This is a narrow recorded profile.
The raw `nuclear_smith_moniz_total.integral` API continues to return
`UNQUALIFIED` gradient status and unavailable numerical errors; it does not
perform a runtime convergence check for arbitrary calls.

The kernel integrates the public two-dimensional Smith–Moniz density in
`dQ² dnu`, using the native 96-point momentum projection. The child supplies
species count and XML normalization once. The outer log-Q² Jacobian, native
transfer bounds, occupancy/angular joins, zero-momentum cusp and outer locations
where those joins meet the transfer endpoints remain live. The scalar domain
requires positive regular endothermic nuclear inputs, A>=4, positive kF and
lepton mass, and positive effective bound-nucleon invariant. Exact tangencies,
constraint coincidences, native fallback/optimizer behavior and light/free
branches remain outside the ordinary derivative contract. Invalid children
remain invalid and signed/unqualified children remain unsuccessful.

The independent observer uses the linked public two-dimensional `XSec`, actual
native Q²/transfer utilities and an independently constructed unsplit outer
Newton–Gauss rule. It exports every node, weight and density, actual masses,
residual mass, binding, Fermi table, species count and registries. Mode zero is
only a diagnostic of the literal owning native adaptive `Integral`; the
qualified evidence uses mode one. No equivalence to the default adaptive
integrator or its threshold minimizer is claimed.

`audit/full-port-execution-2026-10-31/nuclear-smith-moniz-total/seal-v1/seal.json`
binds 36 native vectors, 68 integral rows and 10,460,288 native density nodes,
102 runtime images and all 498 configuration XML members. Nominal independent
native 512→1024 value refinement is 3.233e-8 and 4.224e-8 for the two signs;
agreement with the pure 24/32/96 values is 5.241e-9 and 1.622e-9. Nominal native-node
agreement is at most 1.283e-10 under the original 3e-10 point gate.

The final `derivatives-v4` evidence refines every represented partial with
pure rules 16/24/96→24/32/96: maximum scaled gradient change is 8.947e-9 and
value change is 2.341e-10. All four nuclear/energy controls—both selected kF
cells, removal energy and incident energy—have direct independent integrated
native finite differences at two steps. Four additional direct controls span
normalization, vector shape, axial mass and nonlinear magnetic normalization:
`QEL-CC-XSecScale`, `BBA07-Gep-p4`, `QEL-Ma` and `AnomMagnMoment-P`. Their
16 two-step comparisons use native outer order 2048 and pass the unchanged
3e-6 gate, with maximum scaled discrepancy 1.040e-6.

The remaining form-factor/model evidence is compositional. Independent review
`review-nuclear-smith-moniz-total-ff-composition/result.json` establishes that
all 42 such controls are absent from geometric bounds, joins, weights and
physical occupation masks. It links the already qualified elementary and
momentum-projected controls to this exact source. This statement is conditional
on the finite, accepted regular neighborhood with positive scale and axial
mass, nonzero MuP and positive BBA denominator coefficients. Numerical validity
and final sign checks are not globally parameter independent. All 42 integrated
partials nevertheless undergo the explicit paired-rule refinement above;
direct full-integral finite differences and transported evidence remain
separate claims.

Both signs pass isolated eager/JIT and full 46-coordinate JVP/VJP proofs,
including saved adjoint arrays and native-value fixtures, with no native
images/modules or reference-repository reads. The three total structural tests
remain tied to the current total source in `endpoint-partitions-v1/tests.json`.
The later exact-primal occupation-JVP repair has its own independent source and
cached point/finite-bin derivative bridge; it changes no native occupation
value.

Failed numerical profiles remain preserved. The original unsplit pilots failed
value refinement, motivating additional mathematical partitions and independent
native order refinement. The initial native-1024 moving-kF derivative differs
by 4.811e-6 and fails the unchanged 3e-6 gate. The successful native-2048
continuation reuses immutable pure Jacobians and recorded native diagnostic
outputs with explicit source/identity bridges. The 1024→2048 derivative change
of 5.418e-6 is retained as reference sensitivity, not an additional derivative
convergence certificate. No gates were relaxed.

The final derivative native outputs remain locally available. To avoid duplicate
large raw blobs in version control, `derivatives-v4/native-output-parts.json`
records a lossless archive split into transportable parts. Its restoration
command reconstructs the exact archive and raw paths; the manifest and seal
verify every original byte. No calculation must be repeated to restore these
receipts. Wider targets, energies, support topologies, totals involving other
nuclear models and a checked runtime convergence wrapper remain separate work.

The [independent saved-result review](../audit/full-port-execution-2026-10-31/review-smith-moniz-total/results-v1/result.json)
checks all 36 native vectors/68 integrals, all 46 refined partials, the 16 direct
finite differences and both complete isolated VJP arrays. It re-sums four
nominal node arrays and verifies hashes covering all 10,460,288 native node
records and archive parts; it does not reparse every derivative-node JSON row.
The conditional 42-control composition proof and the native-reference sensitivity
limits remain explicit and unchanged.
