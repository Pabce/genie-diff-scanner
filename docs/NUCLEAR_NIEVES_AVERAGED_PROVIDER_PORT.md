# Defined bound-nucleus Nieves averaged-tensor composition

This developing fixed-state module enables the native `PrintDebugData=true`
tensor law while retaining the ordinary provider's kinematics, binding,
Coulomb correction, Qvalue shift, Pauli veto, normalization and species count.
It carries `t0` and `r00` from the same ordered Lindhard pair into the separate
averaged tensor helper. RPA-off resets the polarization coefficients but retains
these moments, as the native source does.

The free/OnShell debug branch has uninitialized moments in the pinned native
source. This API rejects it before evaluation. Its initial scope requires a
bound nucleus with A >= 4 and both species. The explicit potential is an input;
this module does not assess potential quadrature convergence or integrate an
initial nuclear state. Raw gradients remain unqualified and errors unavailable.

The new observer enables the selector in a separate linked native process,
initializes diagnostic-only logging fields, and rejects undefined states.
It preserves the ordinary observer's native public-density reconstruction,
actual provider/table/FF readbacks and separate potential projections. Exact
source replacements are recorded in
[source-v1](../audit/full-port-execution-2026-10-31/nuclear-nieves-averaged-provider/source-v1/source-bridge.json).
No native source, layout or ABI is changed.

Two structural tests pass, including the rejected undefined branch and an
exactly zero below-threshold derivative with active invalid-input propagation.
The independent
[source review](../audit/full-port-execution-2026-10-31/review-nuclear-nieves-averaged-provider/source.json)
finds no mismatch in the moment carry or inherited composition. The isolated
native observer builds successfully. The completed 72-state value pilot passes after
the averaged-tensor helper prerequisite. The pilot covers six
neutrino signs/flavors on C12, Ar40 and Pb208 at E=8 GeV, four BR Default/SuSA
RPA/Coulomb profiles, and `UseNuclearModel` binding. Its native default potential
is supplied explicitly. The maximum relative native discrepancy is 2.369e-13 under the unchanged
3e-11 gate. Actual provider/table/FF selectors, ordered Fermi momenta, bound-state
inputs and native public-density reconstruction are checked for every profile.
`pilot-v1/closure.json` binds all four native vectors, 72 saved pure comparisons
and runtime/source identities. This qualifies only the recorded values;
derivatives, initial-state averages, integrals and wider profiles remain
unqualified.

A separate selected-control continuation is being prepared for four matched
C12/Ar40 signed-muon states with BR Default, RPA and Pauli enabled, Coulomb
disabled, default relative shift .03 and exact-C12 shift .08. Its 49 proposed
coordinates are the 42 form-factor/model controls, four selected table cells,
both selected shifts and radius. The two C12 rows are physical veto zeros;
they remain explicit and are not used to imply an active response derivative.
The global Pauli provider is independently exported and asserted as LocalFGM,
even though Nieves' ordered Lindhard provider is BR. Radius therefore moves
the local final-species Pauli input separately from the table cells.

The new observer changes provenance checks only. It preserves the earlier
observer's numerical body through the exact five-replacement bridge in
`xml-source-v1`. Two processor failures are retained before any accepted
derivative result: the first incorrectly expected an exported diagnostic
potential to vanish when the Coulomb selector was off; the second used a
NumPy boolean mask where an integer species index was required. The corrected
processor checks the actual disabled selector and finite diagnostic, then
validates the selected table cell by integer index. It reuses the unchanged
four-row native nominal output under its original request and image identities.
The named `evaluate` function is AST-identical across all three processors.
This continuation and its planned isolated operators do not yet expand the
qualified derivative scope.
