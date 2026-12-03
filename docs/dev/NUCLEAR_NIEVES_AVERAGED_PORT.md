# Nieves optional averaged tensor dependency

This module implements the defined bound-nucleus branch of
`NievesQELCCPXSec` with `PrintDebugData=true`. The selector changes the tensor:
the ordinary on-shell momentum and its products become the first and second
Lindhard moments. It is not only a logging switch.

The standalone helper takes explicit `t0`, `r00`, form factors and polarization.
It retains the six native tensor entries, metric signs, antisymmetric term,
and signed finite results. The owning caller must apply the native `imU >
kASmallNum` veto and resolve provider ordering, support and RPA reset. This is
not a cross section or a state average. The bounded native value pilot below
passes, and the selected helper derivatives now have native and isolated
operator evidence. Physical density composition remains separate.

The independent source review found no moment, contraction or observer mismatch
in this restricted branch. Three structural checks pass: the zero-variance
stationary limit, the affine moment dependence with JVP/VJP, and malformed
versus finite signed moments. The separate native observer builds successfully;
its four-profile, 64-point native value pilot passes with maximum scaled
difference 7.106e-13 under the unchanged 3e-10 gate. The fixtures cover
LocalFGM/Default with RPA off/on and BR/Default or BR/SuSA with RPA on,
C12/Ar40, both species/sign orderings and four explicit synthetic transfers.
The [value receipt](../../audit/full-port-execution-2026-10-31/nuclear-nieves-averaged/pilot-v1/summary.json)
does not promote a physical cross section. The completed 45-coordinate
campaign checks 40 FF controls, four selected C12/Ar40 table cells and
radius at two native finite-difference steps on 16 synthetic states. The
maximum scaled FD discrepancy is 1.202e-8 and the maximum XML-state value
difference is 7.028e-13. CabibboAngle and the CC cross-section scale are
inactive for this tensor helper, and are not invented as active controls.

Four isolated groups cover all 16 states and all 45 coordinates with saved
values, JVPs and complete VJP arrays, in 23.46 seconds total. Their explicit
inputs contain the required data; no native code, libraries or reference
accesses are used. The [integrity seal](../../audit/full-port-execution-2026-10-31/nuclear-nieves-averaged/seal-v1/seal.json)
verifies 185 native vectors, 2,960 rows, 103 runtime-image identities, all 90
FD checks and the four isolated operator groups. These are tensor-helper
qualifications, not a physical response or nuclear-state expectation.

The native observer calls linked `CNCTCLimUcalc` and `LmunuAnumu` for bound
nuclei with `assume_free=false`. It records actual LocalFGM/BR selectors,
Default/SuSA table entries, RPA state, FF registries and returned moments. Its
private-header access changes no GENIE source or object layout. The debug
output filename and two diagnostic-only scalars are initialized explicitly in
that isolated process, avoiding unrelated uninitialized logging fields.

The free/OnShell debug branch reads uninitialized `t0/r00` in the pinned native
source and remains unsupported. The source-backed disposition is in
[debug-tensor-disposition-v1](../../audit/full-port-execution-2026-10-31/nuclear-nieves/debug-tensor-disposition-v1/disposition.json).
Ordinary `PrintDebugData=false` kernels and their existing receipts are unchanged.
