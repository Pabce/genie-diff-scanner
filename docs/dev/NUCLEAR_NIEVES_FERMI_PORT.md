# Nieves provider and Fermi-table dependency

`nuclear_nieves_fermi` implements the input selection used by native
`CNCTCLimUcalc`. The bounded helper profile below is qualified; this helper alone
does not promote a cross section, nuclear-state law, binding rule or integral.

The discrete selector is the actual result of
`IntegralNuclearModel::ModelType(Target())` for an empty target. It must not be
inferred from a target-specific `NuclearModelMap` child. On the local branch,
the initial/final species' Fermi momenta come from the density. On the other
branch they come from the selected native Fermi table's exact-PDG/closest-Z
lookup. Both branches retain local `A*rho(r)`, central `A*rho(0)` and the
symmetric RPA Fermi momentum derived from the local total density.

The ordered pair reaches `relLindhardIm` before its native antineutrino swap.
The helper exposes the resulting polarization coefficients, imaginary response
and two moments without applying the owning tensor's positive-imaginary veto
or RPA-disabled reset. Continuous table cells and radius remain live; table
keys and provider selection are discrete. An inactive table is not inspected
on the local branch. Malformed selected inputs return an invalid dependency.

This distinction matters for activity claims. With native
`PrintDebugData=false`, the tensor uses the actual on-shell hit momentum, not
the two Lindhard moments. In an accepted cell with negative imaginary response,
the RPA coefficients use the density-derived symmetric Fermi momentum. The
ordered table pair therefore changes the imaginary-response branch and veto
boundaries rather than supplying a smooth multiplicative normalization.
Those moving boundaries must remain live in a future integrated consumer.

The separate development observer selects actual `LocalFGM/Default` or
`FGMBodekRitchie/Default` providers and checks the stored branch and native table
pointer. It restricts names to `Default`/`SuSA` before pool lookup, exports table
cells and public `FindClosestKF` values, and calls the linked native
`CNCTCLimUcalc`. Table overrides affect only its isolated process; GENIE source,
XML, libraries and object layout remain unchanged.

Three structural tests and an independent source review pass. The initial
native value pilot passed 288 points across four provider/table profiles,
C12/N14/Ar40/Pb208, both CC species/sign orderings and three radii/transfers.
Maximum scaled native difference is 4.795e-13 under the fixed 3e-10 gate.
Both pure and native local-branch outputs are bit-identical under Default/SuSA
table selection. Receipts are under
`audit/full-port-execution-2026-10-31/nuclear-nieves-fermi`.

The selected-cell campaign now passes all six C12/Ar40/Pb208 table cells and
radius in each Default/SuSA profile, at 18 states per profile. All 28 two-step
native finite-difference comparisons pass the unchanged 3e-6 gate; the largest
scaled difference is 1.558e-8. The forward comparison is 1.003e-12 under the
3e-10 gate. This evidence is in
[xml-v1/summary.json](../../audit/full-port-execution-2026-10-31/nuclear-nieves-fermi/xml-v1/summary.json).
Six isolated execution proofs pass for all 36 selected states and seven
coordinates per profile, including eager/JIT values and saved-Jacobian
JVP/VJP comparisons without native libraries or reference-file access.
The [package seal](../../audit/full-port-execution-2026-10-31/nuclear-nieves-fermi/seal-v1/seal.json)
verifies 62 native vectors, 1,332 rows, 102 loaded-image identities, the XML
namespace and 945 file identities. The isolated proofs took 37.54 seconds in
total. These are dependency values and selected-cell/radius derivatives only.
Additional branch domains and downstream cross sections remain separate
acceptance work. Existing sealed local-density and Coulomb profiles are unchanged.
